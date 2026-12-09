"""In-memory dense retriever using a local ONNX embedding model (fastembed)."""
import numpy as np
from fastembed import TextEmbedding

from .documents import Chunk

# BGE models are trained with this instruction prefix for short queries.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, chunks: list[Chunk], model_name: str):
        self.chunks = chunks
        self.model = TextEmbedding(model_name=model_name)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.matrix = self._embed([c.embedding_text() for c in chunks])

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        q = self._embed([self.query_prefix + query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]
