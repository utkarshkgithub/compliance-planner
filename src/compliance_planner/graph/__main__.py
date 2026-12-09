import argparse
from dataclasses import asdict

from compliance_planner.config import load_settings
from compliance_planner.graph import GraphRepository, IngestionPipeline, Neo4jClient, SemanticEdgeEnricher
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default=str(settings.documents_dir))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--enrich", action="store_true")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--no-embed", action="store_true")
    args = parser.parse_args()

    embedder = None if args.no_embed else ClauseEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_path,
    )

    with Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password) as client:
        client.verify_connectivity()
        repo = GraphRepository(client, embedder=embedder)
        enricher = None
        if args.enrich:
            models = load_models_config(settings.models_config_path)
            if not models:
                raise ValueError(f"No models configured in {settings.models_config_path}")
            chosen = next((m for m in models if m.id == args.model_id), models[0]) if args.model_id else models[0]
            enricher = SemanticEdgeEnricher(repo, LLMClient(), chosen)
        stats = IngestionPipeline(repo, enricher=enricher, embedder=embedder).run(
            args.docs,
            force=args.force,
            enrich=args.enrich,
        )

    for key, value in sorted(asdict(stats).items()):
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
