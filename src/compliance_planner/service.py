"""Wires settings -> manifest, index, models, LLM client -> Planner. Used by the CLI and the API."""

from compliance_planner.cache import ResponseCache
from compliance_planner.config import Settings
from compliance_planner.index import Index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config
from compliance_planner.pipeline import Planner, models_for_steps
from compliance_planner.precedence import load_manifest


def build_planner(settings: Settings, llm: LLMClient, use_cache: bool = True) -> Planner:
    manifest = load_manifest(settings.manifest_path)
    embedder = ClauseEmbedder(settings.embedding_model, cache_dir=settings.fastembed_cache_path)
    if not (settings.index_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no index at {settings.index_dir}; run `python -m compliance_planner.cli ingest`")
    index = Index.load(settings.index_dir, embedder, manifest)
    models = models_for_steps(load_models_config(settings.models_config_path), settings.model_id)
    cache = ResponseCache(settings.cache_max_entries, settings.cache_ttl_s) if use_cache else None
    return Planner(index, manifest, llm, models, cache=cache)
