"""
JARVIS LLM Provider — v3.1 (Groq Primary)

Provider chain:
  1. Groq primary (llama-3.3-70b-versatile) — fast, free, frontier quality
  2. Groq fast   (llama-3.1-8b-instant)     — for simple tasks, even faster
  3. Ollama local fallback                   — offline / when Groq unavailable

If all providers fail → system continues via intent router (deterministic).
The LLM is optional. The system is not.
"""

import asyncio
import json
import os
from typing import AsyncGenerator, Optional
from dotenv import load_dotenv
load_dotenv()

import httpx
from config.settings import LLM
from core.json_parser import parse_llm_json
from core.logger import get_logger, EventLogger

log = get_logger("llm")

MAX_RETRIES = 3
RETRY_DELAYS = [0.5, 1.0, 2.0]   # shorter for Groq — it's fast
GROQ_TIMEOUT = 30.0
OLLAMA_TIMEOUT = 120.0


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
        self.primary_cfg    = LLM["primary"]        # Groq 70B
        self.fast_cfg       = LLM["fast"]            # Groq 8B
        self.fallback_cfg   = LLM["local_fallback"]  # Ollama
        self.routing        = LLM["routing"]
        self._groq_key      = os.getenv("GROQ_API_KEY", "")
        self._groq_key = os.getenv("GROQ_API_KEY", "")
        self._groq_healthy: Optional[bool] = None

    def _select_config(self, task_complexity: str) -> dict:
        """Simple tasks → Groq fast model. Everything else → Groq 70B."""
        return self.fast_cfg if task_complexity == "simple" else self.primary_cfg

    async def complete(
        self, messages: list[dict], task_complexity: str = "complex"
    ) -> LLMResult:
        """
        Try Groq first. Fall back to local Ollama only if Groq fails.
        """
        cfg = self._select_config(task_complexity)

        # ── Step 1: Try selected Groq model ──────────────────────────────
        if self._groq_key:
            result = await self._try_groq(messages, cfg)
            if result.success:
                self._groq_healthy = True
                return result

            # If the selected model failed but it's the fast one, try the full model
            if cfg == self.fast_cfg and cfg != self.primary_cfg:
                result2 = await self._try_groq(messages, self.primary_cfg)
                if result2.success:
                    return result2

        # ── Step 2: Ollama local fallback ─────────────────────────────────
        if self.routing.get("fallback_on_failure"):
            log.warning("Groq unavailable — falling back to local Ollama")
            self._groq_healthy = False
            result3 = await self._try_ollama(messages, self.fallback_cfg)
            if result3.success:
                return result3

        log.error("All LLM providers failed")
        empty_error = result.error if self._groq_key else "No GROQ_API_KEY set"
        return LLMResult(
            content="", model="none", success=False,
            attempts=MAX_RETRIES, error=empty_error,
        )

    # ── Groq caller ───────────────────────────────────────────────────────

    async def _try_groq(self, messages: list[dict], cfg: dict) -> LLMResult:
        for attempt in range(MAX_RETRIES):
            try:
                content = await asyncio.wait_for(
                    self._call_groq(messages, cfg), timeout=GROQ_TIMEOUT
                )
                EventLogger.llm_call(cfg["model"], attempt + 1, True)
                return LLMResult(
                    content=content, model=cfg["model"],
                    success=True, attempts=attempt + 1,
                )
            except asyncio.TimeoutError:
                err = f"Groq timeout after {GROQ_TIMEOUT}s"
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"{err} (attempt {attempt+1}/{MAX_RETRIES})")
            except httpx.HTTPStatusError as e:
                err = f"Groq HTTP {e.response.status_code}"
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                # 429 = rate limited — back off longer, then retry
                if e.response.status_code == 429:
                    log.warning(f"Groq rate limit hit — backing off")
                    await asyncio.sleep(3.0)
                    continue
                # 401 = bad key — no point retrying
                if e.response.status_code == 401:
                    log.error("Groq API key invalid (401). Check your GROQ_API_KEY in .env")
                    return LLMResult(content="", model=cfg["model"], success=False,
                                     attempts=attempt + 1, error="Invalid API key")
                log.warning(f"{err} (attempt {attempt+1}/{MAX_RETRIES})")
            except Exception as e:
                err = str(e)
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"Groq error (attempt {attempt+1}/{MAX_RETRIES}): {err}")

            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAYS[attempt])

        return LLMResult(
            content="", model=cfg["model"], success=False,
            attempts=MAX_RETRIES, error="Groq max retries exceeded",
        )

    async def _call_groq(self, messages: list[dict], cfg: dict) -> str:
        async with httpx.AsyncClient(timeout=GROQ_TIMEOUT) as client:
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

    # ── Ollama caller (fallback) ───────────────────────────────────────────

    async def _try_ollama(self, messages: list[dict], cfg: dict) -> LLMResult:
        for attempt in range(2):   # only 2 attempts for fallback
            try:
                content = await asyncio.wait_for(
                    self._call_ollama(messages, cfg), timeout=OLLAMA_TIMEOUT
                )
                EventLogger.llm_call(cfg["model"], attempt + 1, True)
                return LLMResult(
                    content=content, model=cfg["model"],
                    success=True, attempts=attempt + 1,
                )
            except asyncio.TimeoutError:
                err = f"Ollama timeout after {OLLAMA_TIMEOUT}s"
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"{err} (attempt {attempt+1}/2)")
            except Exception as e:
                err = str(e)
                EventLogger.llm_call(cfg["model"], attempt + 1, False, err)
                log.warning(f"Ollama error (attempt {attempt+1}/2): {err}")
            if attempt < 1:
                await asyncio.sleep(1.0)

        return LLMResult(
            content="", model=cfg["model"], success=False,
            attempts=2, error="Ollama fallback failed",
        )

    async def _call_ollama(self, messages: list[dict], cfg: dict) -> str:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            r = await client.post(
                f"{cfg['base_url']}/api/chat",
                json={
                    "model": cfg["model"],
                    "messages": messages,
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": cfg["temperature"],
                        "num_ctx": cfg["context_window"],
                    },
                },
            )
            r.raise_for_status()
            return r.json()["message"]["content"]

    # ── Streaming (Groq primary) ──────────────────────────────────────────

    async def stream_complete(
        self, messages: list[dict], task_complexity: str = "complex"
    ) -> AsyncGenerator[str, None]:
        cfg = self._select_config(task_complexity)
        if self._groq_key:
            try:
                async for chunk in self._stream_groq(messages, cfg):
                    yield chunk
                return
            except Exception as e:
                log.warning(f"Groq streaming failed: {e}")

        # Fallback: non-streaming complete
        result = await self.complete(messages, task_complexity)
        yield result.parse().get("response", "")

    async def _stream_groq(
        self, messages: list[dict], cfg: dict
    ) -> AsyncGenerator[str, None]:
        async with httpx.AsyncClient(timeout=GROQ_TIMEOUT) as client:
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

    # ── Health check ──────────────────────────────────────────────────────

    async def check_health(self) -> dict:
        status = {
            "groq_primary":  False,
            "groq_fast":     False,
            "ollama_fallback": False,
            "active_brain":  "none",
        }

        # Check Groq
        if self._groq_key:
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    r = await client.get(
                        "https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {self._groq_key}"},
                    )
                    if r.status_code == 200:
                        models = [m["id"] for m in r.json().get("data", [])]
                        status["groq_primary"] = self.primary_cfg["model"] in models
                        status["groq_fast"]    = self.fast_cfg["model"] in models
                        status["active_brain"] = "groq"
                        self._groq_healthy = True
            except Exception as e:
                log.warning(f"Groq health check failed: {e}")

        # Check Ollama
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.fallback_cfg['base_url']}/api/tags")
                if r.status_code == 200:
                    available = [m["name"] for m in r.json().get("models", [])]
                    fallback_model = self.fallback_cfg["model"].split(":")[0]
                    status["ollama_fallback"] = any(fallback_model in m for m in available)
                    if status["active_brain"] == "none":
                        status["active_brain"] = "ollama"
        except Exception:
            pass

        # Surface groq key presence for CLI display
        status["groq_key_set"] = bool(self._groq_key)
        return status

    # Backward compat
    @staticmethod
    def extract_json(raw: str) -> dict:
        return parse_llm_json(raw)
