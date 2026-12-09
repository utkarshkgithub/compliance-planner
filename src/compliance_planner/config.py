from dataclasses import dataclass
import os
import pathlib


def _load_dotenv(path: pathlib.Path = pathlib.Path(".env")) -> None:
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
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    models_config_path: pathlib.Path
    embedding_model: str
    fastembed_cache_path: str | None


def load_settings() -> Settings:
    _load_dotenv()
    return Settings(
        documents_dir=pathlib.Path(os.getenv("DOCUMENTS_DIR", "documents")),
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "compliance_dev"),
        models_config_path=pathlib.Path(os.getenv("MODELS_CONFIG", "config/models.yaml")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        fastembed_cache_path=os.getenv("FASTEMBED_CACHE_PATH") or None,
    )
