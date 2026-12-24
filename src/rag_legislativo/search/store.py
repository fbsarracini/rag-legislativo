from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

ALIAS = "proposition_chunks"
COLLECTION = f"{ALIAS}_v1"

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


def match(field: str, value: int | str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


class ChunkStore:
    """Read and write the chunks in Qdrant."""

    def __init__(self, client: QdrantClient):
        self.client = client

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
        dense: Sequence[Sequence[float]],
    ) -> None:
        """Write the chunks of a proposition and remove the ones left from an older version."""
        # The same proposition and position always get the same id, so writing again overwrites
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{proposition_id}:{payload['position']}")),
                vector={"dense": list(vector)},
                payload=payload,
            )
            for payload, vector in zip(payloads, dense, strict=True)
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

    def search_dense(
        self, vector: Sequence[float], filters: models.Filter | None, limit: int
    ) -> list[models.ScoredPoint]:
        """Return the chunks closest in meaning, applying the filters inside the search."""
        return self.client.query_points(
            ALIAS,
            query=list(vector),
            using="dense",
            query_filter=filters,
            limit=limit,
            with_payload=True,
        ).points
