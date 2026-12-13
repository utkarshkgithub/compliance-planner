"""Wires settings -> manifest, index, models, gateway -> Planner. Used by the CLI and the API."""

import logging
import pathlib
from collections.abc import Callable

from compliance_planner.cache import ResponseCache
from compliance_planner.config import Settings
from compliance_planner.index import Index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config
from compliance_planner.llm.budget import CostMeter
from compliance_planner.llm.gateway import Gateway, RetryPolicy
from compliance_planner.llm.config import ModelConfig
from compliance_planner.pipeline import Planner, UnknownSelectedModels, chains_for_steps, load_selected
from compliance_planner.precedence import load_manifest
from compliance_planner.rerank import RerankConfig, Reranker

log = logging.getLogger(__name__)


def build_gateway(settings: Settings, llm: LLMClient, meter: CostMeter | None = None) -> Gateway:
    models = load_models_config(settings.models_config_path)
    chains = resolve_chains(models, settings.model_id, settings.selected_config_path)
    meter = meter or CostMeter(total_budget_usd=settings.total_budget_usd)
    return Gateway({m.id: m for m in models}, chains, llm, meter, retry_policy(settings))


def resolve_chains(models: list[ModelConfig], model_id: str | None, selected_path: pathlib.Path) -> dict[str, list[str]]:
    """Per-step chains from selected.yaml; if it names models this models.yaml lacks (someone swapped in
    their own model set and has not re-run optimize yet), warn and use the configured models instead."""
    try:
        return chains_for_steps(models, model_id, load_selected(selected_path))
    except UnknownSelectedModels as exc:
        log.warning("ignoring %s: %s; using the models in models.yaml until `optimize` is re-run", selected_path, exc)
        return chains_for_steps(models, model_id, None)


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
    reranker = build_reranker(settings)
    log.info("rerank step: %s", f"{reranker.cfg.model}, top {settings.max_sources}" if reranker.active else "off (no key set)")
    return Planner(
        index,
        manifest,
        gateway or build_gateway(settings, llm),
        cache=cache,
        request_timeout_s=settings.request_timeout_s,
        reranker=reranker,
        max_sources=settings.max_sources,
        answer_checks=True,
    )


def build_reranker(settings: Settings) -> Reranker:
    return Reranker(
        RerankConfig(
            model=settings.rerank_model,
            base_url=settings.rerank_base_url,
            api_key_env=settings.rerank_api_key_env,
            pool_k=settings.rerank_pool_k,
            timeout_s=settings.rerank_timeout_s,
            price_per_million_tokens=settings.rerank_price_per_million,
        )
    )


def effective_cap(settings: Settings, requested: float | None, auto_usd: Callable[[], float]) -> float:
    """A request may lower its cost cap, never raise it above the ceiling. Unset, DEFAULT_MAX_COST_USD is
    `auto_usd()` (the most one answer can cost with the configured models) and PER_REQUEST_CAP_USD is the default."""
    default = settings.default_max_cost_usd if settings.default_max_cost_usd is not None else auto_usd()
    ceiling = settings.per_request_cap_usd if settings.per_request_cap_usd is not None else default
    return min(default if requested is None else requested, ceiling)


def log_cost_caps(settings: Settings, planner: Planner) -> None:
    """Say at startup what a request may spend, and warn when a cap set in .env is too low for the models."""
    cap = effective_cap(settings, None, planner.answer_cost_bound)
    source = "set" if settings.default_max_cost_usd is not None else "auto: the most one answer can cost with the configured models"
    log.info("cost cap per request: $%.4f (%s)", cap, source)
    need = planner.checked_answer_usd()
    if cap < need:
        log.warning(
            "the cost cap ($%.4f) is below what one answer can cost with the configured models (up to $%.4f): "
            "requests will fail with 402 budget_exceeded. Raise DEFAULT_MAX_COST_USD and PER_REQUEST_CAP_USD, "
            "or unset them to size the cap from the models' prices.",
            cap, need,
        )
