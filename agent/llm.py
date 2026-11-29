"""Provider-agnostic LLM layer: Gemini Flash and Groq via environment variables, with an injectable HTTP transport.

Env:  GEMINI_API_KEY (or GOOGLE_API_KEY), GROQ_API_KEY, AGENT_PROVIDER_ORDER (default "gemini,groq"), AGENT_LLM=off to disable,
      AGENT_GEMINI_MODEL (default gemini-flash-latest), AGENT_GROQ_MODEL (default llama-3.3-70b-versatile), AGENT_LLM_TIMEOUT (s).
Model names change over time; override them by env rather than editing code.
With no keys configured the router has no providers and the copilot runs fully offline on templates.
The LLM never sees raw data: it receives the evidence records and may only re-word them (see copilot grounding gate).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are a careful retail analytics assistant. Write ONLY from the EVIDENCE JSON provided. "
    "Rules: (1) every number you write must appear in the evidence exactly as given (same value, same units) and each sentence "
    "containing a number must end with its evidence id in square brackets, e.g. [E2]; (2) never compute new numbers, never round "
    "differently, never add facts, causes or recommendations that are not in the evidence; (3) if an evidence record has flags "
    "DQ_DEGRADED, LOW_CONFIDENCE or NO_DATA, say plainly that the data is partial or unreliable; (4) at most 120 words, plain prose "
    "or short bullets, no tables.")
PROMPT_VERSION = "v1"


class LLMError(RuntimeError):
    pass


def default_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:                      # noqa: S310 (fixed https endpoints)
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}") from None
    except Exception as e:
        raise LLMError(type(e).__name__) from None


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float


class GeminiProvider:
    name = "gemini"

    def __init__(self, key: str, model: str, post=default_post, timeout: float = 20.0) -> None:
        self.key, self.model, self.post, self.timeout = key, model, post, timeout

    def complete(self, system: str, user: str, max_tokens: int = 400) -> LLMResult:
        t = time.perf_counter()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens}}
        r = self.post(url, {"x-goog-api-key": self.key}, body, self.timeout)
        try:
            text = "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError):
            raise LLMError("malformed gemini response") from None
        u = r.get("usageMetadata", {})
        return LLMResult(text.strip(), self.name, self.model, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0)),
                         1000 * (time.perf_counter() - t))


class GroqProvider:
    name = "groq"

    def __init__(self, key: str, model: str, post=default_post, timeout: float = 20.0) -> None:
        self.key, self.model, self.post, self.timeout = key, model, post, timeout

    def complete(self, system: str, user: str, max_tokens: int = 400) -> LLMResult:
        t = time.perf_counter()
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = self.post("https://api.groq.com/openai/v1/chat/completions", {"Authorization": f"Bearer {self.key}"}, body, self.timeout)
        try:
            text = r["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("malformed groq response") from None
        u = r.get("usage", {})
        return LLMResult(text.strip(), self.name, self.model, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                         1000 * (time.perf_counter() - t))


class LLMRouter:
    """Tries providers in order; any error moves to the next; raises LLMError when all fail (caller falls back to templates)."""

    def __init__(self, providers: list | None = None) -> None:
        self.providers = providers or []
        self.errors: list[str] = []

    @property
    def enabled(self) -> bool:
        return bool(self.providers)

    @classmethod
    def from_env(cls, env=None, post=default_post) -> "LLMRouter":
        env = os.environ if env is None else env
        if str(env.get("AGENT_LLM", "")).lower() in ("off", "0", "false", "none"):
            return cls([])
        timeout = float(env.get("AGENT_LLM_TIMEOUT", 20))
        made = {}
        gk = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
        if gk:
            made["gemini"] = GeminiProvider(gk, env.get("AGENT_GEMINI_MODEL", "gemini-flash-latest"), post, timeout)
        if env.get("GROQ_API_KEY"):
            made["groq"] = GroqProvider(env["GROQ_API_KEY"], env.get("AGENT_GROQ_MODEL", "llama-3.3-70b-versatile"), post, timeout)
        order = [x.strip() for x in env.get("AGENT_PROVIDER_ORDER", "gemini,groq").split(",") if x.strip()]
        return cls([made[o] for o in order if o in made])

    def complete(self, system: str, user: str, max_tokens: int = 400) -> LLMResult:
        self.errors = []
        for p in self.providers:
            try:
                r = p.complete(system, user, max_tokens)
                if r.text:
                    return r
                self.errors.append(f"{p.name}: empty response")
            except LLMError as e:
                self.errors.append(f"{p.name}: {e}")
            except Exception as e:                                                   # never let a provider crash the copilot
                self.errors.append(f"{p.name}: {type(e).__name__}")
        raise LLMError("; ".join(self.errors) or "no provider configured")
