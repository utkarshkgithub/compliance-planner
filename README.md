# Compliance Planner

SEBI/NSE algorithmic trading compliance planner.

## Quick Setup (`uv`)

1. Install dependencies (Python 3.13 managed via `uv`):
   ```bash
   uv sync
   ```

2. Configure environment and models:
   ```bash
   cp .env.example .env
   ```

3. Start Neo4j and the API with Docker Compose:
   ```bash
   docker compose up -d
   ```
   Neo4j Browser is available at `http://localhost:7474` and the API at `http://localhost:8000/health`.

4. Ingest documents into Neo4j (dynamic metadata, authority graph, `BAAI/bge-base-en-v1.5` vector embeddings, and optional `--enrich` semantic clause-override extraction):
   ```bash
   uv run python -m compliance_planner.graph --docs ./documents
   uv run python -m compliance_planner.graph --docs ./documents --enrich
   ```

5. Run tests:
   ```bash
   uv run pytest -v
   ```
