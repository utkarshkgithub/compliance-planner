import math
from dataclasses import dataclass, field
import os
import pathlib

import yaml


@dataclass(frozen=True)
class ModelConfig:
    id: str
    api: str  # "openai" | "anthropic"
    base_url: str  # includes the version prefix, e.g. https://api.openai.com/v1
    api_key_env: str
    model: str
    price_input_per_m: float
    price_output_per_m: float
    requests_per_minute: int
    tokens_per_minute: int
    timeout_s: float = 120.0
    # Optional extra headers whose values come from env vars, e.g. {"X-Gateway-Key": "GATEWAY_KEY"}.
    headers_env: dict[str, str] = field(default_factory=dict)
    # Optional sampling settings; None means "not sent", so the provider/model default applies.
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None  # OpenAI-compatible only; makes sampled runs repeatable where supported
    # Optional provider-specific request fields, sent as-is (e.g. {"chat_template_kwargs":
    # {"enable_thinking": false}} to stop a reasoning model spending the output budget on thinking).
    extra_body: dict = field(default_factory=dict)
    max_tokens_param: str = "max_tokens"

    def sampling(self) -> dict[str, float | int]:
        params = {"temperature": self.temperature, "top_p": self.top_p}
        if self.api == "openai":
            params["seed"] = self.seed
        return {k: v for k, v in params.items() if v is not None}

    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""

    def extra_headers(self) -> dict[str, str]:
        return {name: os.environ[env] for name, env in self.headers_env.items() if os.getenv(env)}

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input_per_m + output_tokens * self.price_output_per_m) / 1_000_000


def load_models_config(path: str | pathlib.Path) -> list[ModelConfig]:
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"models config not found at {p}; check MODELS_CONFIG")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in models config {p}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list) or not raw["models"]:
        raise ValueError(f"models config {p} must define a non-empty 'models' list")

    models: list[ModelConfig] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw["models"]):
        if not isinstance(entry, dict):
            raise ValueError(f"models config {p}: entry {idx} must be a mapping")
        for req in ("id", "api", "base_url", "model"):
            if not entry.get(req):
                raise ValueError(f"models config {p}: entry {idx} ({entry.get('id', '?')}) missing required field {req!r}")
        mid = str(entry["id"])
        if mid in seen_ids:
            raise ValueError(f"models config {p}: duplicate model id {mid!r}")
        seen_ids.add(mid)
        api = str(entry["api"]).lower()
        if api not in {"openai", "anthropic"}:
            raise ValueError(f"model {mid!r}: api must be 'openai' or 'anthropic', got {api!r}")
        prices = entry.get("price_per_million_tokens")
        if not isinstance(prices, dict) or "input" not in prices or "output" not in prices:
            raise ValueError(f"model {mid!r}: price_per_million_tokens needs input and output (use 0 for a free model)")
        limits = entry.get("limits")
        if not isinstance(limits, dict) or "requests_per_minute" not in limits or "tokens_per_minute" not in limits:
            raise ValueError(f"model {mid!r}: limits needs requests_per_minute and tokens_per_minute")
        sampling = entry.get("sampling") or {}
        cfg = ModelConfig(
            id=mid,
            api=api,
            base_url=str(entry["base_url"]).rstrip("/"),
            api_key_env=str(entry.get("api_key_env") or ""),
            model=str(entry["model"]),
            price_input_per_m=float(prices["input"]),
            price_output_per_m=float(prices["output"]),
            requests_per_minute=int(limits["requests_per_minute"]),
            tokens_per_minute=int(limits["tokens_per_minute"]),
            timeout_s=float(entry.get("timeout_s", 120.0)),
            headers_env={str(k): str(v) for k, v in (entry.get("headers_env") or {}).items()},
            temperature=_opt(sampling.get("temperature"), float),
            top_p=_opt(sampling.get("top_p"), float),
            seed=_opt(sampling.get("seed"), int),
            extra_body=dict(entry.get("extra_body") or {}),
            max_tokens_param=str(entry.get("max_tokens_param") or "max_tokens"),
        )
        if not all(math.isfinite(v) for v in (cfg.price_input_per_m, cfg.price_output_per_m, cfg.timeout_s)):
            raise ValueError(f"model {mid!r}: prices and timeout_s must be finite numbers")
        if cfg.price_input_per_m < 0 or cfg.price_output_per_m < 0:
            raise ValueError(f"model {mid!r}: prices must be >= 0")
        if cfg.requests_per_minute <= 0 or cfg.tokens_per_minute <= 0:
            raise ValueError(f"model {mid!r}: rate limits must be > 0")
        if cfg.timeout_s <= 0:
            raise ValueError(f"model {mid!r}: timeout_s must be > 0")
        models.append(cfg)
    return models


def _opt(value: object, cast: type) -> float | int | None:
    return None if value is None else cast(value)
