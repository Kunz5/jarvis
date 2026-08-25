"""
JARVIS LLM Provider — Production Grade
Retry logic, timeout handling, fallback chain, LLM failsafe.

If LLM fails completely → system continues via intent router (deterministic).
The LLM is optional. The system is not.
"""

import asyncio
import json
import os
from typing import AsyncGenerator, Optional

import httpx
from config.settings import LLM
from core.json_parser import parse_llm_json
from core.logger import get_logger, EventLogger

log = get_logger("llm")

MAX_RETRIES = 3
RETRY_DELAYS = [1.0, 2.0, 4.0]
OLLAMA_TIMEOUT = 120.0
GROQ_TIMEOUT = 30.0


class LLMResult:
    def __init__(self, content: str, model: str, success: bool, attempts: int, error: str = ""):
        self.content = content
        self.model = model
        self.success = success
        self.attempts = attempts
        self.error = error
        self._parsed: Optional[dict] = None

    def parse(self) -> dict:
        if self._parsed is None:
            self._parsed = parse_llm_json(self.content)
        return self._parsed


class LLMProvider:
    def __init__(self):
        self.primary_cfg = LLM["primary"]
        self.fast_cfg = LLM["fast"]
        self.fallback_cfg = LLM["cloud_fallback"]
        self.routing = LLM["routing"]
        self._groq_key = os.getenv("GROQ_API_KEY", "")
        self._ollama_available: Optional[bool] = None

    def _select_config(self, task_complexity: str) -> dict:
        return self.fast_cfg if task_complexity == "simple" else self.primary_cfg

    async def complete(self, messages: list[dict], task_complexity: str = "complex") -> LLMResult:
        cfg = self._select_config(task_complexity)

        result = await self._try_ollama(messages, cfg)
        if result.success:
            return result

        if cfg != self.fast_cfg:
            result2 = await self._try_ollama(messages, self.fast_cfg)
            if result2.success:
                return result2

        if self._groq_key and self.routing.get("fallback_on_failure"):
            result3 = await self._try_groq(messages)
            if result3.success:
                return result3

        log.error("All LLM providers failed")
        return LLMResult(content="", model="none", success=False, attempts=MAX_RETRIES, error=result.error)

    async def _try_ollama(self, messages: list[dict], cfg: dict) -> LLMResult:
        for attempt in range(MAX_RETRIES):
            try:
                content = await asyncio.wait_for(self._call_ollama(messages, cfg), timeout=OLLAMA_TIMEOUT)
                EventLogger.llm_call(cfg["model"], attempt + 1, True)
                return LLMResult(content=content, model=cfg["model"], success=True, attempts=attempt + 1)
            except asyncio.TimeoutError:
                err = f"timeout after {OLLAMA_TIMEOUT}s"
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"Ollama {err} (attempt {attempt+1}/{MAX_RETRIES})")
            except Exception as e:
                err = str(e)
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"Ollama error (attempt {attempt+1}/{MAX_RETRIES}): {err}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAYS[attempt])
        return LLMResult(content="", model=cfg["model"], success=False, attempts=MAX_RETRIES, error="Max retries exceeded")

    async def _try_groq(self, messages: list[dict]) -> LLMResult:
        cfg = self.fallback_cfg
        for attempt in range(2):
            try:
                content = await asyncio.wait_for(self._call_groq(messages, cfg), timeout=GROQ_TIMEOUT)
                EventLogger.llm_call(cfg["model"], attempt + 1, True)
                return LLMResult(content=content, model=cfg["model"], success=True, attempts=attempt + 1)
            except Exception as e:
                EventLogger.llm_call(cfg["model"], attempt + 1, False, str(e))
                log.warning(f"Groq error (attempt {attempt+1}): {e}")
            if attempt < 1:
                await asyncio.sleep(1.0)
        return LLMResult(content="", model=cfg["model"], success=False, attempts=2, error="Groq failed")

    async def _call_ollama(self, messages: list[dict], cfg: dict) -> str:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            r = await client.post(
                f"{cfg['base_url']}/api/chat",
                json={
                    "model": cfg["model"],
                    "messages": messages,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": cfg["temperature"], "num_ctx": cfg["context_window"]},
                },
            )
            r.raise_for_status()
            return r.json()["message"]["content"]

    async def _call_groq(self, messages: list[dict], cfg: dict) -> str:
        async with httpx.AsyncClient(timeout=GROQ_TIMEOUT) as client:
            r = await client.post(
                f"{cfg['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {self._groq_key}", "Content-Type": "application/json"},
                json={"model": cfg["model"], "messages": messages, "temperature": cfg["temperature"],
                      "response_format": {"type": "json_object"}},
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    async def stream_complete(self, messages: list[dict], task_complexity: str = "complex") -> AsyncGenerator[str, None]:
        cfg = self._select_config(task_complexity)
        try:
            async for chunk in self._stream_ollama(messages, cfg):
                yield chunk
        except Exception as e:
            log.warning(f"Streaming failed: {e}")
            result = await self.complete(messages, task_complexity)
            yield result.parse().get("response", "")

    async def _stream_ollama(self, messages: list[dict], cfg: dict) -> AsyncGenerator[str, None]:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            async with client.stream("POST", f"{cfg['base_url']}/api/chat",
                json={"model": cfg["model"], "messages": messages, "stream": True,
                      "options": {"temperature": cfg["temperature"]}}) as r:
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

    async def check_health(self) -> dict:
        status = {"ollama_primary": False, "ollama_fast": False, "groq": bool(self._groq_key), "available_models": []}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.primary_cfg['base_url']}/api/tags")
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    status["available_models"] = models
                    ms = str(models)
                    status["ollama_primary"] = self.primary_cfg["model"].split(":")[0] in ms
                    status["ollama_fast"] = self.fast_cfg["model"].split(":")[0] in ms
                    self._ollama_available = status["ollama_primary"] or status["ollama_fast"]
        except Exception:
            self._ollama_available = False
        return status

    # Keep backward compat with Phase 1 code that calls extract_json
    @staticmethod
    def extract_json(raw: str) -> dict:
        return parse_llm_json(raw)
