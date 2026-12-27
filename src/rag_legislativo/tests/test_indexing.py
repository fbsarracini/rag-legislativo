from collections.abc import Sequence
from datetime import UTC, date, datetime

import numpy as np
import pytest
from qdrant_client import QdrantClient, models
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
from rag_legislativo.search.sparse import bm25_document
from rag_legislativo.search.store import COLLECTION_NAME, ChunkStore, SearchMode

NOW = datetime.now(UTC)
SCHOOL = [1.0, 0.1]
WORD = [[0.0, 1.0]]


def fake_embed(texts: Sequence[str]) -> np.ndarray:
    return np.array([[1.0, 0.1] if "escola" in text else [0.1, 1.0] for text in texts])


def fake_embed_tokens(texts: Sequence[str]) -> list[np.ndarray]:
    """Pretend to be ColBERT: one vector per word, and only "reforma" is different."""
    return [
        np.array(
            [
                [1.0, 0.0] if "reforma" in word else [0.0, 1.0]
                for word in text.lower().split()
            ]
        )
        for text in texts
    ]


def fake_sparse(text: str) -> models.SparseVector:
    """Pretend to be BM25: one position for each word that the tests use."""
    words = ["escola", "cria", "reforma"]
    found = [index for index, word in enumerate(words) if word in text.lower()]
    return models.SparseVector(indices=found, values=[1.0] * len(found))


@pytest.fixture
def store() -> ChunkStore:
    # Qdrant has a small version that runs in memory, made for tests
    store = ChunkStore(QdrantClient(":memory:"), fake_sparse)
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
    return Indexer(
        session, SemanticChunker(fake_embed), fake_embed, fake_embed_tokens, store
    )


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
    assert store.client.count(COLLECTION_NAME).count == 4

    proposition = session.get(Proposition, 1)
    proposition.full_text = "Art. 1º Cria escola."
    indexer.index(proposition)
    assert store.client.count(COLLECTION_NAME).count == 3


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
    points = store.search("escola", SCHOOL, WORD, filters.to_qdrant())
    assert {point.payload["proposition_id"] for point in points} == expected


def test_broadcast_licenses_are_hidden_unless_requested(indexer, store, session):
    proposition = session.get(Proposition, 1)
    proposition.type = "PDL"
    proposition.summary = "Aprova o ato que renova a permissão da rádio escola"
    index_all(indexer)

    def found(filters: SearchFilters) -> set[int]:
        points = store.search("escola", SCHOOL, WORD, filters.to_qdrant())
        return {point.payload["proposition_id"] for point in points}

    assert found(SearchFilters()) == {2}
    assert found(SearchFilters(include_broadcast_licenses=True)) == {1, 2}


def test_each_proposition_appears_once_unless_requested(indexer, store):
    index_all(indexer)
    assert len(store.search("escola", SCHOOL, WORD)) == 2
    assert len(store.search("escola", SCHOOL, WORD, per_proposition=2)) == 4


@pytest.mark.parametrize("mode", [SearchMode.SPARSE, SearchMode.HYBRID])
def test_exact_words_decide_when_the_meaning_is_the_same(indexer, store, mode):
    # For the fake dense model, both propositions are identical
    index_all(indexer)
    for word, expected in [("cria", 1), ("reforma", 2)]:
        [first, *_] = store.search(word, SCHOOL, mode=mode)
        assert first.payload["proposition_id"] == expected


def test_bm25_treats_law_numbers_with_and_without_dot_as_the_same():
    assert bm25_document("Lei nº 9.504, de 1997").text == "Lei nº 9504, de 1997"
    assert bm25_document("R$ 1.250.000,00").text == "R$ 1250000,00"
    assert bm25_document("em 10.11.2026").text == "em 10.11.2026"


def test_colbert_has_the_final_word(indexer, store):
    index_all(indexer)
    # BM25 prefers proposition 1 ("cria"), but the token vectors point to "reforma"
    [hybrid, *_] = store.search("cria", SCHOOL, mode=SearchMode.HYBRID)
    [rerank, *_] = store.search("cria", SCHOOL, [[1.0, 0.0]])
    assert hybrid.payload["proposition_id"] == 1
    assert rerank.payload["proposition_id"] == 2


def test_rerank_requires_the_question_vectors(store):
    with pytest.raises(ValueError, match="ColBERT"):
        store.search("escola", SCHOOL)
