class ClauseEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import TextEmbedding  # lazy: only needed when embedding

        self.model_name = model_name
        kwargs: dict[str, object] = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)

    @property
    def dimensions(self) -> int:
        return int(self._model.embedding_size)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.passage_embed(texts, batch_size=batch_size)]

    def embed_query(self, query: str) -> list[float]:
        vec = next(self._model.query_embed(query))
        return vec.tolist()
