from dataclasses import dataclass
import datetime as dt
import math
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


def _env_float(name: str, default: str, *, min_val: float = 0.0, positive: bool = False, allow_inf: bool = False) -> float:
    raw = os.getenv(name, default)
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if math.isnan(val) or (not allow_inf and math.isinf(val)):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    if positive and val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    if not positive and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _env_cap(name: str) -> float | None:
    """A cost cap in USD, or None when unset, empty or `auto`: then it is sized from the models' prices."""
    if (os.getenv(name) or "").strip().lower() in ("", "auto"):
        return None
    return _env_float(name, "0")


def _env_int(name: str, default: str, *, min_val: int = 0) -> int:
    raw = os.getenv(name, default)
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _env_date(name: str) -> str | None:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        return dt.date.fromisoformat(raw).isoformat()
    except ValueError as exc:
        raise ValueError(f"{name} must be YYYY-MM-DD, got {raw!r}") from exc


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
    default_max_cost_usd: float | None  # used when a request gives no max_cost_usd; None: from the models' prices
    per_request_cap_usd: float | None  # hard ceiling; a request may ask for less, never more; None: the default
    total_budget_usd: float  # process-wide spend limit across all requests
    max_retries: int  # retries per model after the first attempt, before falling back
    retry_max_delay_s: float  # cap on one backoff wait (Retry-After is honoured up to this)
    rate_limit_max_wait_s: float  # longer queue at a model's rate limit -> use the next model in the chain
    request_timeout_s: float  # a request that cannot get a model slot within this fails with 429
    cache_max_entries: int  # response cache size; 0 disables the cache
    cache_ttl_s: float
    as_of_date: str | None = None  # optional ISO date override (YYYY-MM-DD) for document precedence
    history_db_path: pathlib.Path = pathlib.Path("data/history.db")  # answers saved from the web UI
    frontend_dir: pathlib.Path = pathlib.Path("frontend/dist")  # built web UI; served at / when present
    max_sources: int = 40  # upper bound on passages given to the draft model; the text budget usually decides
    rerank_model: str = "jina-reranker-v3.5"  # "" turns the rerank step off
    rerank_base_url: str = "https://api.jina.ai/v1"
    rerank_api_key_env: str = "JINA_API_KEY"  # the step is skipped while this variable is unset
    rerank_pool_k: int = 20
    rerank_timeout_s: float = 10.0
    rerank_price_per_million: float = 0.05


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
        default_max_cost_usd=_env_cap("DEFAULT_MAX_COST_USD"),
        per_request_cap_usd=_env_cap("PER_REQUEST_CAP_USD"),
        total_budget_usd=_env_float("TOTAL_BUDGET_USD", "inf", allow_inf=True),
        max_retries=_env_int("MAX_RETRIES", "2"),
        retry_max_delay_s=_env_float("RETRY_MAX_DELAY_S", "30"),
        rate_limit_max_wait_s=_env_float("RATE_LIMIT_MAX_WAIT_S", "5"),
        request_timeout_s=_env_float("REQUEST_TIMEOUT_S", "300", positive=True),
        cache_max_entries=_env_int("CACHE_MAX_ENTRIES", "512"),
        cache_ttl_s=_env_float("CACHE_TTL_S", "86400"),
        as_of_date=_env_date("AS_OF_DATE"),
        history_db_path=pathlib.Path(os.getenv("HISTORY_DB", "data/history.db")),
        frontend_dir=pathlib.Path(os.getenv("FRONTEND_DIR", "frontend/dist")),
        max_sources=_env_int("MAX_SOURCES", "40"),
        rerank_model=os.getenv("RERANK_MODEL", "jina-reranker-v3.5"),
        rerank_base_url=os.getenv("RERANK_BASE_URL", "https://api.jina.ai/v1"),
        rerank_api_key_env=os.getenv("RERANK_API_KEY_ENV", "JINA_API_KEY"),
        rerank_pool_k=_env_int("RERANK_POOL_K", "20"),
        rerank_timeout_s=_env_float("RERANK_TIMEOUT_S", "10", positive=True),
        rerank_price_per_million=_env_float("RERANK_PRICE_PER_MILLION", "0.05"),
    )
