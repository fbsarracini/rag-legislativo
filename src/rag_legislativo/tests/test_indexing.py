from collections.abc import Sequence
from datetime import UTC, date, datetime

import numpy as np
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.db.models import (
    Authorship,
    Base,
    Mandate,
    Party,
    Politician,
    Proposition,
)
from rag_legislativo.indexing.chunking import SemanticChunker
from rag_legislativo.indexing.indexer import Indexer
from rag_legislativo.search.filters import SearchFilters
from rag_legislativo.search.store import COLLECTION, ChunkStore

NOW = datetime.now(UTC)
SCHOOL = [1.0, 0.1]


def fake_embed(texts: Sequence[str]) -> np.ndarray:
    return np.array([[1.0, 0.1] if "escola" in text else [0.1, 1.0] for text in texts])


@pytest.fixture
def store() -> ChunkStore:
    # Qdrant has a small version that runs in memory, made for tests
    store = ChunkStore(QdrantClient(":memory:"))
    store.prepare(dimension=2)
    store.activate()
    return store


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        for id, name, acronym, state in [
            (1, "Ana", "PT", "BA"),
            (2, "Bia", "PL", "SP"),
        ]:
            mandate = Mandate(
                house="chamber", source_id=str(id), state=state, legislature=57
            )
            session.add(Party(id=id, acronym=acronym))
            session.add(
                Politician(id=id, name=name, normalized_name=name, mandates=[mandate])
            )
        for id, author, summary in [(1, 1, "Cria escola"), (2, 2, "Reforma escola")]:
            session.add(
                Proposition(
                    id=id,
                    house="chamber",
                    source_id=str(id),
                    type="PL",
                    number=id,
                    year=2026,
                    summary=summary,
                    presented_on=date(2026, 11, id),
                    full_text=f"Art. 1º {summary}.\nJUSTIFICAÇÃO\nA escola importa.",
                    text_hash="old",
                    details_fetched_at=NOW,
                    authors_fetched_at=NOW,
                    authorships=[
                        Authorship(
                            politician_id=author,
                            party_id=author,
                            signature_order=1,
                            is_proposer=True,
                        )
                    ],
                )
            )
        session.commit()
        yield session


@pytest.fixture
def indexer(session, store) -> Indexer:
    return Indexer(session, SemanticChunker(fake_embed), fake_embed, store)


def index_all(indexer: Indexer) -> int:
    pending = indexer.pending()
    for proposition in pending:
        indexer.index(proposition)
    indexer.session.commit()
    return len(pending)


def test_only_changed_propositions_are_indexed_again(indexer, session):
    assert index_all(indexer) == 2
    assert index_all(indexer) == 0

    session.get(Proposition, 1).text_hash = "new"
    session.commit()
    assert [item.id for item in indexer.pending()] == [1]


def test_indexing_again_replaces_the_old_chunks(indexer, store, session):
    index_all(indexer)
    assert store.client.count(COLLECTION).count == 4

    proposition = session.get(Proposition, 1)
    proposition.full_text = "Art. 1º Cria escola."
    indexer.index(proposition)
    assert store.client.count(COLLECTION).count == 3


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (SearchFilters(), {1, 2}),
        (SearchFilters(party="PT"), {1}),
        (SearchFilters(politician_id=2), {2}),
        (SearchFilters(state="BA"), {1}),
        (SearchFilters(number=2, year=2026), {2}),
        (SearchFilters(since=date(2026, 11, 2)), {2}),
        (SearchFilters(until=date(2026, 11, 1)), {1}),
        (SearchFilters(party="PSOL"), set()),
    ],
)
def test_filters(indexer, store, filters, expected):
    index_all(indexer)
    points = store.search_dense(SCHOOL, filters.to_qdrant(), limit=10)
    assert {point.payload["proposition_id"] for point in points} == expected


def test_broadcast_licenses_are_hidden_unless_requested(indexer, store, session):
    proposition = session.get(Proposition, 1)
    proposition.type = "PDL"
    proposition.summary = "Aprova o ato que renova a permissão da rádio escola"
    index_all(indexer)

    def found(filters: SearchFilters) -> set[int]:
        points = store.search_dense(SCHOOL, filters.to_qdrant(), limit=10)
        return {point.payload["proposition_id"] for point in points}

    assert found(SearchFilters()) == {2}
    assert found(SearchFilters(include_broadcast_licenses=True)) == {1, 2}
