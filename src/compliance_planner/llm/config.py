from dataclasses import dataclass
import os
import pathlib
import yaml


@dataclass(frozen=True)
class ModelConfig:
    id: str
    api: str
    base_url: str
    api_key_env: str
    model: str
    price_input_per_m: float
    price_output_per_m: float
    requests_per_minute: int
    tokens_per_minute: int
    timeout_s: float = 60.0

    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "")


def load_models_config(path: str | pathlib.Path) -> list[ModelConfig]:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    models: list[ModelConfig] = []
    for entry in raw.get("models", []):
        prices = entry.get("price_per_million_tokens", {})
        limits = entry.get("limits", {})
        models.append(
            ModelConfig(
                id=str(entry["id"]),
                api=str(entry["api"]).lower(),
                base_url=str(entry["base_url"]).rstrip("/"),
                api_key_env=str(entry.get("api_key_env", "")),
                model=str(entry["model"]),
                price_input_per_m=float(prices.get("input", 0.0)),
                price_output_per_m=float(prices.get("output", 0.0)),
                requests_per_minute=int(limits.get("requests_per_minute", 60)),
                tokens_per_minute=int(limits.get("tokens_per_minute", 100000)),
                timeout_s=float(entry.get("timeout_s", 60.0)),
            )
        )
    return models
