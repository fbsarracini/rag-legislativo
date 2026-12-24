from datetime import date

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import (
    Authorship,
    Base,
    Mandate,
    Party,
    PartyAffiliation,
    Politician,
    Proposition,
)
from rag_legislativo.services.affiliations import (
    assign_parties,
    party_changes,
    pending_history,
    save_history,
)
from rag_legislativo.sources.chamber import HistoryRecord

START = "Nome no início da legislatura / Partido no início da legislatura"


def event(party: str, changed_at: str, description: str) -> HistoryRecord:
    return HistoryRecord(
        siglaPartido=party, dataHora=changed_at, descricaoStatus=description
    )


@pytest.fixture
def history() -> list[HistoryRecord]:
    """The same shape of a real answer: the first line has the new party with an old date."""
    return [
        event("MDB", "2023-02-01T00:00", START),
        event("REPUBLICANOS", "2023-02-01T00:00", START),
        event("REPUBLICANOS", "2023-02-01T12:05", "Entrada - Posse de Eleito Titular"),
        event("MDB", "2026-04-01T14:00", "Alteração de partido"),
    ]


def test_party_changes_ignores_the_lines_with_a_fake_date(history):
    assert party_changes(history) == {
        date(2023, 2, 1): "REPUBLICANOS",
        date(2026, 4, 1): "MDB",
    }


def test_author_keeps_the_party_of_the_presentation_date(history):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        mandate = Mandate(
            house="chamber", source_id="220714", state="AM", legislature=57
        )
        session.add(
            Politician(id=1, name="Ana", normalized_name="ana", mandates=[mandate])
        )
        for number, day in [(1, date(2026, 3, 31)), (2, date(2026, 4, 1))]:
            session.add(
                Proposition(
                    id=number,
                    house="chamber",
                    source_id=str(number),
                    type="PL",
                    number=number,
                    year=2026,
                    presented_on=day,
                    authorships=[
                        Authorship(politician_id=1, signature_order=1, is_proposer=True)
                    ],
                )
            )
        session.commit()

        [(politician, source_id)] = pending_history(session, max_age_days=20)
        assert source_id == "220714"
        # Saving twice must not duplicate
        for _ in range(2):
            save_history(session, politician, history)
            session.commit()

        assert assign_parties(session) == 0
        session.commit()
        query = (
            select(Party.acronym)
            .join(Authorship, Authorship.party_id == Party.id)
            .order_by(Authorship.proposition_id)
        )
        assert session.scalars(query).all() == ["REPUBLICANOS", "MDB"]
        assert len(session.scalars(select(PartyAffiliation)).all()) == 2
        assert pending_history(session, max_age_days=20) == []
