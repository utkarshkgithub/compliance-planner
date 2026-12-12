from dataclasses import dataclass
import json
import logging
import re
import time

import httpx

from compliance_planner.llm.config import ModelConfig

log = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


class LLMError(Exception):
    """Base class for model call failures."""


class LLMTimeout(LLMError):
    pass


class LLMRateLimited(LLMError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after  # seconds, from the provider's Retry-After header


class LLMProviderError(LLMError):
    """5xx or connection failure: the provider is unhealthy."""


class LLMRequestError(LLMError):
    """4xx other than 429: our request or credentials are wrong."""


class LLMResponseError(LLMError):
    """The provider answered 200 but the body is not what we expect."""


_QUOTA_MARKERS = ("insufficient_quota", "spend limit", "payment method", "billing", "credits")


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    cost_usd: float
    latency_ms: int


_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
# A key whose closing quote is missing ({"id: 2): only in key position, after { or a comma.
_UNCLOSED_KEY_RE = re.compile(r'([{,]\s*)"([A-Za-z_]\w*): ')


def extract_json_object(raw_text: str) -> dict | list:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence = _FENCE_RE.search(cleaned)
    candidate = fence.group(1) if fence else cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise
        body = candidate[start : end + 1]
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            # Small slips (a trailing comma, a key missing its closing quote) are repaired here:
            # cheaper than a new call, and a model at temperature 0 would repeat the same reply.
            return json.loads(_UNCLOSED_KEY_RE.sub(r'\1"\2": ', _TRAILING_COMMA_RE.sub(r"\1", body)))


def _is_quota_refusal(resp: httpx.Response) -> bool:
    """A 429 that waiting cannot fix (out of credit), as opposed to a rate limit.

    The error code decides when the provider sends one: a rate-limit reply may still mention
    billing (Groq links its upgrade page in every rate-limit message). Only without a code is
    the message text searched.
    """
    try:
        error = resp.json().get("error")
    except ValueError:
        error = None
    if isinstance(error, dict):
        code = f"{error.get('code') or ''} {error.get('type') or ''}".lower()
        if "rate_limit" in code or "rate limit" in code:
            return False
        if "insufficient_quota" in code or "billing" in code:
            return True
        message = str(error.get("message") or "").lower()
        if "rate limit" in message:
            return False
    return any(marker in resp.text.lower() for marker in _QUOTA_MARKERS)


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None  # HTTP-date form: fall back to our own backoff


class LLMClient:
    """One shared async HTTP client for both OpenAI-compatible and Anthropic Messages APIs."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(transport=transport, follow_redirects=False)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def complete(
        self,
        cfg: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if cfg.api == "openai":
            url, headers, payload = self._openai_request(cfg, system_prompt, user_prompt, max_tokens)
        elif cfg.api == "anthropic":
            url, headers, payload = self._anthropic_request(cfg, system_prompt, user_prompt, max_tokens)
        else:
            raise LLMRequestError(f"Unsupported api type: {cfg.api}")
        headers.update(cfg.extra_headers())

        started = time.perf_counter()
        try:
            resp = await self._http.post(url, headers=headers, json=payload, timeout=cfg.timeout_s)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"{cfg.id}: timed out after {cfg.timeout_s}s") from exc
        except httpx.TransportError as exc:
            raise LLMProviderError(f"{cfg.id}: connection failed: {exc}") from exc
        latency_ms = int((time.perf_counter() - started) * 1000)

        if resp.status_code == 429:
            # Some providers also use 429 for "out of credit / spend limit reached". Waiting will not
            # fix that, so it is a rejection (no retry; the gateway falls back to the next model).
            if _is_quota_refusal(resp):
                log.warning("%s: quota/billing refusal: %s", cfg.id, resp.text[:300])
                raise LLMRequestError(f"{cfg.id}: provider refused for quota or billing")
            raise LLMRateLimited(f"{cfg.id}: rate limited by provider", _retry_after(resp))
        if resp.status_code >= 400:
            log.warning("%s: provider returned %d: %s", cfg.id, resp.status_code, resp.text[:300])
        if resp.status_code >= 500:
            raise LLMProviderError(f"{cfg.id}: provider error {resp.status_code}")
        if resp.status_code >= 300:
            raise LLMRequestError(f"{cfg.id}: request rejected {resp.status_code}")

        try:
            data = resp.json()
            if cfg.api == "openai":
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                in_tok, out_tok = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            else:
                text = "\n".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
                usage = data.get("usage") or {}
                in_tok, out_tok = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"{cfg.id}: unexpected response body: {resp.text[:300]}") from exc

        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=cfg.id,
            cost_usd=cfg.cost_usd(in_tok, out_tok),
            latency_ms=latency_ms,
        )

    @staticmethod
    def _openai_request(
        cfg: ModelConfig, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> tuple[str, dict[str, str], dict]:
        headers = {"Content-Type": "application/json"}
        if key := cfg.api_key():
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            **cfg.extra_body,
            **cfg.sampling(),
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            cfg.max_tokens_param: max_tokens,
        }
        return f"{cfg.base_url}/chat/completions", headers, payload

    @staticmethod
    def _anthropic_request(
        cfg: ModelConfig, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> tuple[str, dict[str, str], dict]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": cfg.api_key(),
            "anthropic-version": "2023-06-01",
        }
        payload = {
            **cfg.extra_body,
            **cfg.sampling(),
            "model": cfg.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens,
        }
        return f"{cfg.base_url}/messages", headers, payload
