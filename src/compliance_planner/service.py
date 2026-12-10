"""Wires settings -> manifest, index, models, gateway -> Planner. Used by the CLI and the API."""

from compliance_planner.cache import ResponseCache
from compliance_planner.config import Settings
from compliance_planner.index import Index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config
from compliance_planner.llm.budget import CostMeter
from compliance_planner.llm.gateway import Gateway, RetryPolicy
from compliance_planner.pipeline import Planner, chains_for_steps, load_selected
from compliance_planner.precedence import load_manifest


def build_gateway(settings: Settings, llm: LLMClient, meter: CostMeter | None = None) -> Gateway:
    models = load_models_config(settings.models_config_path)
    chains = chains_for_steps(models, settings.model_id, load_selected(settings.selected_config_path))
    meter = meter or CostMeter(total_budget_usd=settings.total_budget_usd)
    return Gateway({m.id: m for m in models}, chains, llm, meter, retry_policy(settings))


def retry_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        max_retries=settings.max_retries,
        max_delay_s=settings.retry_max_delay_s,
        rate_limit_max_wait_s=settings.rate_limit_max_wait_s,
    )


def build_planner(settings: Settings, llm: LLMClient, use_cache: bool = True, gateway: Gateway | None = None) -> Planner:
    manifest = load_manifest(settings.manifest_path, as_of_date=settings.as_of_date)
    embedder = ClauseEmbedder(settings.embedding_model, cache_dir=settings.fastembed_cache_path)
    if not (settings.index_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no index at {settings.index_dir}; run `python -m compliance_planner.cli ingest`")
    index = Index.load(settings.index_dir, embedder, manifest)
    cache = ResponseCache(settings.cache_max_entries, settings.cache_ttl_s) if use_cache else None
    return Planner(
        index, manifest, gateway or build_gateway(settings, llm), cache=cache, request_timeout_s=settings.request_timeout_s
    )


def effective_cap(settings: Settings, requested: float | None) -> float:
    """A request may lower its cost cap, never raise it above PER_REQUEST_CAP_USD."""
    asked = settings.default_max_cost_usd if requested is None else requested
    return min(asked, settings.per_request_cap_usd)
