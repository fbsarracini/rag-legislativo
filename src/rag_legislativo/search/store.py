from collections.abc import Callable, Sequence
from enum import StrEnum
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from rag_legislativo.search.sparse import bm25_document

ALIAS = "proposition_chunks"
COLLECTION = f"{ALIAS}_v2"

CANDIDATES = 100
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
        if self.client.collection_exists(COLLECTION):
            return
        self.client.create_collection(
            COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                )
            },
            # IDF: rare words, like a law number, are worth more than common ones
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field, schema in INDEXED_FIELDS.items():
            self.client.create_payload_index(COLLECTION, field, schema)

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
                    collection_name=COLLECTION, alias_name=ALIAS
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
    ) -> None:
        """Write the chunks of a proposition and remove the ones left from an older version."""
        # The same proposition and position always get the same id, so writing again overwrites
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{proposition_id}:{payload['position']}")),
                vector={"dense": list(vector), "sparse": self.encode_sparse(text)},
                payload=payload,
            )
            for payload, text, vector in zip(payloads, texts, dense, strict=True)
        ]
        if points:
            self.client.upsert(COLLECTION, points, wait=True)
        self.client.delete(
            COLLECTION,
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
        filters: models.Filter | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        limit: int = 10,
        per_proposition: int = 1,
    ) -> list[models.ScoredPoint]:
        """Return the best chunks, with at most a few from each proposition."""
        queries = {"dense": list(vector), "sparse": self.encode_sparse(text)}
        if mode == SearchMode.HYBRID:
            request = {
                "prefetch": [
                    models.Prefetch(
                        query=query, using=using, filter=filters, limit=CANDIDATES
                    )
                    for using, query in queries.items()
                ],
                "query": models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            }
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
