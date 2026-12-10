from dataclasses import dataclass
import os
import pathlib


def _load_dotenv(path: pathlib.Path = pathlib.Path(".env")) -> None:
    """Minimal .env loader; real environment variables take precedence."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    documents_dir: pathlib.Path
    manifest_path: pathlib.Path
    index_dir: pathlib.Path
    models_config_path: pathlib.Path
    model_id: str | None  # which configured model to use; default: first in models.yaml
    selected_config_path: pathlib.Path  # per-step models + fallbacks written by `optimize` (optional)
    embedding_model: str
    fastembed_cache_path: str
    default_max_cost_usd: float  # used when a request gives no max_cost_usd
    per_request_cap_usd: float  # hard ceiling; a request may ask for less, never more
    total_budget_usd: float  # process-wide spend limit across all requests
    max_retries: int  # retries per model after the first attempt, before falling back
    retry_max_delay_s: float  # cap on one backoff wait (Retry-After is honoured up to this)
    rate_limit_max_wait_s: float  # longer queue at a model's rate limit -> use the next model in the chain
    request_timeout_s: float  # a request that cannot get a model slot within this fails with 429
    cache_max_entries: int  # response cache size; 0 disables the cache
    cache_ttl_s: float


def load_settings() -> Settings:
    _load_dotenv()
    docs = pathlib.Path(os.getenv("DOCUMENTS_DIR", "documents"))
    return Settings(
        documents_dir=docs,
        manifest_path=pathlib.Path(os.getenv("MANIFEST_PATH", str(docs / "manifest.yaml"))),
        index_dir=pathlib.Path(os.getenv("INDEX_DIR", "data/index")),
        models_config_path=pathlib.Path(os.getenv("MODELS_CONFIG", "config/models.yaml")),
        model_id=os.getenv("MODEL_ID") or None,
        selected_config_path=pathlib.Path(os.getenv("SELECTED_CONFIG", "config/selected.yaml")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        fastembed_cache_path=os.getenv("FASTEMBED_CACHE_PATH", "data/fastembed"),
        default_max_cost_usd=float(os.getenv("DEFAULT_MAX_COST_USD", "0.05")),
        per_request_cap_usd=float(os.getenv("PER_REQUEST_CAP_USD", "0.10")),
        total_budget_usd=float(os.getenv("TOTAL_BUDGET_USD", "inf")),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        retry_max_delay_s=float(os.getenv("RETRY_MAX_DELAY_S", "30")),
        rate_limit_max_wait_s=float(os.getenv("RATE_LIMIT_MAX_WAIT_S", "5")),
        request_timeout_s=float(os.getenv("REQUEST_TIMEOUT_S", "300")),
        cache_max_entries=int(os.getenv("CACHE_MAX_ENTRIES", "512")),
        cache_ttl_s=float(os.getenv("CACHE_TTL_S", "86400")),
    )
