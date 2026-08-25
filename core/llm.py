"""
LLM Provider — Ollama primary, Groq cloud fallback
Handles model routing, retries, JSON extraction, and streaming.
"""

import json
import os
import re
import asyncio
from typing import AsyncGenerator, Optional
from tenacity import retry, stop_after_attempt, wait_exponential

import httpx
from config.settings import LLM


class LLMProvider:
    def __init__(self):
        self.primary_cfg = LLM["primary"]
        self.fast_cfg = LLM["fast"]
        self.fallback_cfg = LLM["cloud_fallback"]
        self.routing = LLM["routing"]
        self._groq_key = os.getenv("GROQ_API_KEY", "")

    def _select_model(self, task_complexity: str = "complex") -> dict:
        if task_complexity == "simple":
            return self.fast_cfg
        return self.primary_cfg

    async def complete(
        self,
        messages: list[dict],
        task_complexity: str = "complex",
        stream: bool = False,
    ) -> str:
        cfg = self._select_model(task_complexity)

        try:
            if stream:
                return await self._stream_ollama(messages, cfg)
            return await self._call_ollama(messages, cfg)
        except Exception as e:
            if self.routing["fallback_on_failure"] and self._groq_key:
                return await self._call_groq(messages)
            raise RuntimeError(f"LLM call failed: {e}") from e

    async def stream_complete(
        self,
        messages: list[dict],
        task_complexity: str = "complex",
    ) -> AsyncGenerator[str, None]:
        cfg = self._select_model(task_complexity)
        try:
            async for chunk in self._stream_ollama_gen(messages, cfg):
                yield chunk
        except Exception as e:
            if self.routing["fallback_on_failure"] and self._groq_key:
                async for chunk in self._stream_groq_gen(messages):
                    yield chunk
            else:
                raise RuntimeError(f"Stream failed: {e}") from e

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
    async def _call_ollama(self, messages: list[dict], cfg: dict) -> str:
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload = {
                "model": cfg["model"],
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": cfg["temperature"],
                    "num_ctx": cfg["context_window"],
                },
                "format": "json",
            }
            r = await client.post(
                f"{cfg['base_url']}/api/chat",
                json=payload,
            )
            r.raise_for_status()
            data = r.json()
            return data["message"]["content"]

    async def _stream_ollama(self, messages: list[dict], cfg: dict) -> str:
        full = ""
        async for chunk in self._stream_ollama_gen(messages, cfg):
            full += chunk
        return full

    async def _stream_ollama_gen(
        self, messages: list[dict], cfg: dict
    ) -> AsyncGenerator[str, None]:
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": cfg["temperature"],
                "num_ctx": cfg["context_window"],
            },
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{cfg['base_url']}/api/chat",
                json=payload,
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
    async def _call_groq(self, messages: list[dict]) -> str:
        cfg = self.fallback_cfg
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{cfg['base_url']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._groq_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg["model"],
                    "messages": messages,
                    "temperature": cfg["temperature"],
                    "response_format": {"type": "json_object"},
                },
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    async def _stream_groq_gen(
        self, messages: list[dict]
    ) -> AsyncGenerator[str, None]:
        cfg = self.fallback_cfg
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                f"{cfg['base_url']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._groq_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg["model"],
                    "messages": messages,
                    "temperature": cfg["temperature"],
                    "stream": True,
                },
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            yield delta
                    except (json.JSONDecodeError, KeyError):
                        continue

    @staticmethod
    def extract_json(raw: str) -> dict:
        """Robustly extract JSON from LLM output."""
        raw = raw.strip()

        # Try direct parse first
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code blocks
        block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if block:
            try:
                return json.loads(block.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding first { ... } span
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass

        # Last resort: return a minimal valid response
        return {
            "intent_type": "answer",
            "confidence": 0.5,
            "autonomy_level": "execute",
            "response": raw,
            "tool_calls": [],
            "memory_save": [],
        }

    async def check_health(self) -> dict:
        """Check which providers are available."""
        status = {"ollama_primary": False, "ollama_fast": False, "groq": False}

        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                r = await client.get(
                    f"{self.primary_cfg['base_url']}/api/tags"
                )
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    status["ollama_primary"] = self.primary_cfg["model"] in str(models)
                    status["ollama_fast"] = self.fast_cfg["model"] in str(models)
                    status["available_models"] = models
            except Exception:
                pass

        if self._groq_key:
            status["groq"] = True

        return status
