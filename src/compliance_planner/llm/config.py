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

    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""

    def extra_headers(self) -> dict[str, str]:
        return {name: os.environ[env] for name, env in self.headers_env.items() if os.getenv(env)}

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input_per_m + output_tokens * self.price_output_per_m) / 1_000_000


def load_models_config(path: str | pathlib.Path) -> list[ModelConfig]:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    models: list[ModelConfig] = []
    for entry in raw.get("models", []):
        api = str(entry["api"]).lower()
        if api not in {"openai", "anthropic"}:
            raise ValueError(f"model {entry['id']!r}: api must be 'openai' or 'anthropic', got {api!r}")
        prices = entry.get("price_per_million_tokens", {})
        limits = entry.get("limits", {})
        models.append(
            ModelConfig(
                id=str(entry["id"]),
                api=api,
                base_url=str(entry["base_url"]).rstrip("/"),
                api_key_env=str(entry.get("api_key_env", "")),
                model=str(entry["model"]),
                price_input_per_m=float(prices.get("input", 0.0)),
                price_output_per_m=float(prices.get("output", 0.0)),
                requests_per_minute=int(limits.get("requests_per_minute", 60)),
                tokens_per_minute=int(limits.get("tokens_per_minute", 100000)),
                timeout_s=float(entry.get("timeout_s", 120.0)),
                headers_env={str(k): str(v) for k, v in (entry.get("headers_env") or {}).items()},
            )
        )
    return models
