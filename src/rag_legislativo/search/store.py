from collections.abc import Callable, Sequence
from enum import StrEnum
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from rag_legislativo.search.sparse import bm25_document

ALIAS = "proposition_chunks"
COLLECTION_NAME = f"{ALIAS}_v3"

CANDIDATES = 100
RERANK_CANDIDATES = 50
POINTS_PER_REQUEST = 2
RRF_K = 60

SparseEncoder = Callable[[str], models.Document | models.SparseVector]

# Qdrant needs an index in each field used as a filter
INDEXED_FIELDS = {
    "proposition_id": models.PayloadSchemaType.INTEGER,
    "house": models.PayloadSchemaType.KEYWORD,
    "type": models.PayloadSchemaType.KEYWORD,
    "number": models.PayloadSchemaType.INTEGER,
    "year": models.PayloadSchemaType.INTEGER,
    "presented_on": models.PayloadSchemaType.DATETIME,
    "proposer_ids": models.PayloadSchemaType.INTEGER,
    "signer_ids": models.PayloadSchemaType.INTEGER,
    "proposer_parties": models.PayloadSchemaType.KEYWORD,
    "proposer_states": models.PayloadSchemaType.KEYWORD,
    "section": models.PayloadSchemaType.KEYWORD,
    "is_broadcast_license": models.PayloadSchemaType.BOOL,
    "position": models.PayloadSchemaType.INTEGER,
}


class SearchMode(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    RERANK = "rerank"


def match(field: str, value: int | str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


class ChunkStore:
    """Read and write the chunks in Qdrant."""

    def __init__(
        self, client: QdrantClient, encode_sparse: SparseEncoder = bm25_document
    ):
        self.client = client
        self.encode_sparse = encode_sparse

    def prepare(self, dimension: int) -> None:
        """Create the collection and its indexes, if they do not exist yet."""
        if self.client.collection_exists(COLLECTION_NAME):
            return
        self.client.create_collection(
            COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                ),
                # One vector per token: big, so it stays on disk, in half precision and
                # without an index (m=0), because it only reorders the finalists
                "colbert": models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                    datatype=models.Datatype.FLOAT16,
                    on_disk=True,
                ),
            },
            # IDF: rare words, like a law number, are worth more than common ones
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field, schema in INDEXED_FIELDS.items():
            self.client.create_payload_index(COLLECTION_NAME, field, schema)

    def activate(self) -> None:
        """Point the alias, used by the search, to the current collection."""
        actions: list[models.AliasOperations] = []
        if any(
            alias.alias_name == ALIAS for alias in self.client.get_aliases().aliases
        ):
            actions.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=ALIAS)
                )
            )
        actions.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=COLLECTION_NAME, alias_name=ALIAS
                )
            )
        )
        self.client.update_collection_aliases(actions)

    def replace(
        self,
        proposition_id: int,
        payloads: Sequence[dict],
        texts: Sequence[str],
        dense: Sequence[Sequence[float]],
        colbert: Sequence[Sequence[Sequence[float]]],
    ) -> None:
        """Write the chunks of a proposition and remove the ones left from an older version."""
        # The same proposition and position always get the same id, so writing again overwrites
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{proposition_id}:{payload['position']}")),
                vector={
                    "dense": vector,
                    "sparse": self.encode_sparse(text),
                    "colbert": matrix,
                },
                payload=payload,
            )
            for payload, text, vector, matrix in zip(
                payloads, texts, dense, colbert, strict=True
            )
        ]
        # Small requests: the ColBERT vectors of a long text would pass the size limit
        for start in range(0, len(points), POINTS_PER_REQUEST):
            self.client.upsert(
                COLLECTION_NAME, points[start : start + POINTS_PER_REQUEST], wait=True
            )
        self.client.delete(
            COLLECTION_NAME,
            models.Filter(
                must=[
                    match("proposition_id", proposition_id),
                    models.FieldCondition(
                        key="position", range=models.Range(gte=len(points))
                    ),
                ]
            ),
            wait=True,
        )

    def search(
        self,
        text: str,
        vector: Sequence[float],
        colbert: Sequence[Sequence[float]] | None = None,
        filters: models.Filter | None = None,
        mode: SearchMode = SearchMode.RERANK,
        limit: int = 10,
        per_proposition: int = 1,
    ) -> list[models.ScoredPoint]:
        """Return the best chunks, with at most a few from each proposition."""
        queries = {"dense": list(vector), "sparse": self.encode_sparse(text)}
        both = [
            models.Prefetch(query=query, using=using, filter=filters, limit=CANDIDATES)
            for using, query in queries.items()
        ]
        fusion = models.RrfQuery(rrf=models.Rrf(k=RRF_K))

        if mode == SearchMode.RERANK:
            if colbert is None:
                raise ValueError(
                    "The rerank mode needs the ColBERT vectors of the question"
                )
            finalists = models.Prefetch(
                prefetch=both, query=fusion, limit=RERANK_CANDIDATES
            )
            request = {"prefetch": finalists, "query": colbert, "using": "colbert"}
        elif mode == SearchMode.HYBRID:
            request = {"prefetch": both, "query": fusion}
        else:
            request = {
                "query": queries[mode],
                "using": mode.value,
                "query_filter": filters,
            }

        result = self.client.query_points_groups(
            ALIAS,
            group_by="proposition_id",
            limit=limit,
            group_size=per_proposition,
            with_payload=True,
            **request,
        )
        return [point for group in result.groups for point in group.hits]
