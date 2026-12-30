"""Load the models once and search Qdrant."""

from functools import lru_cache

from qdrant_client import QdrantClient

from rag_legislativo.answering.answer_service import Retriever
from rag_legislativo.search.filters import SearchFilters
from rag_legislativo.search.question import format_law_numbers
from rag_legislativo.search.store import ChunkStore, SearchMode


@lru_cache
def load_retriever(model_name: str, qdrant_url: str) -> Retriever:
    # PyTorch takes seconds to load, so it is imported only when a search happens
    from rag_legislativo.embeddings.colbert import ColbertEmbedder
    from rag_legislativo.embeddings.dense import DenseEmbedder

    embedder = DenseEmbedder(model_name)
    colbert = ColbertEmbedder(embedder.model, model_name)
    store = ChunkStore(QdrantClient(url=qdrant_url))

    def retrieve(query: str, filters: SearchFilters) -> list[dict]:
        query = format_law_numbers(query)
        [vector] = embedder.embed([query])
        [tokens] = colbert.embed([query])
        points = store.search(
            query,
            vector.tolist(),
            tokens.tolist(),
            filters.to_qdrant(),
            SearchMode.RERANK,
            limit=5,
            per_proposition=2,
        )
        return [point.payload for point in points]

    return retrieve
