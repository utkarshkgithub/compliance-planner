from dataclasses import dataclass
import json
import re
import httpx

from compliance_planner.llm.config import ModelConfig

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str


def extract_json_object(raw_text: str) -> dict | list:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence = _FENCE_RE.search(cleaned)
    candidate = fence.group(1) if fence else cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start_obj = candidate.find("{")
        end_obj = candidate.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(candidate[start_obj : end_obj + 1])
        raise


class LLMClient:
    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def complete(
        self,
        model_cfg: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        key = model_cfg.api_key()
        if model_cfg.api == "openai":
            return self._call_openai(model_cfg, key, system_prompt, user_prompt, max_tokens, temperature)
        if model_cfg.api == "anthropic":
            return self._call_anthropic(model_cfg, key, system_prompt, user_prompt, max_tokens, temperature)
        raise ValueError(f"Unsupported LLM api type: {model_cfg.api}")

    def _call_openai(
        self,
        cfg: ModelConfig,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        url = f"{cfg.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        with httpx.Client(timeout=cfg.timeout_s, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model_id=cfg.id,
        )

    def _call_anthropic(
        self,
        cfg: ModelConfig,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        url = f"{cfg.base_url}/messages" if cfg.base_url.endswith("/v1") else f"{cfg.base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": cfg.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        with httpx.Client(timeout=cfg.timeout_s, transport=self._transport) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        usage = data.get("usage", {})
        return LLMResponse(
            text="\n".join(blocks),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            model_id=cfg.id,
        )
