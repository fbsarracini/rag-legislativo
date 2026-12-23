from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Base, Mandate, Politician, Proposition
from rag_legislativo.services.ingestion import (
    normalize_name,
    save_deputies,
    save_propositions,
)
from rag_legislativo.sources.chamber import DeputyRecord, PropositionRecord


def record(id: int, name: str, party: str, legislature: int = 57) -> DeputyRecord:
    return DeputyRecord(
        id=id, nome=name, siglaPartido=party, siglaUf="SP", idLegislatura=legislature
    )


def test_normalize_name():
    assert normalize_name("  José  Guimarães ") == "jose guimaraes"


def test_save_deputies_does_not_duplicate():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    # Ana changed parties, so the API returns her twice
    records = [record(1, "Ana", "PT"), record(1, "Ana", "MDB"), record(2, "Bia", "PL")]

    with Session(engine) as session:
        assert save_deputies(session, records) == 2
        session.commit()
        assert save_deputies(session, records) == 0
        session.commit()

        # Same person in a new legislature: new mandate, same politician
        assert save_deputies(session, [record(1, "Ana", "MDB", legislature=58)]) == 1
        session.commit()

        assert session.scalar(select(func.count()).select_from(Politician)) == 2
        assert session.scalar(select(func.count()).select_from(Mandate)) == 3


def proposition(id: int, summary: str) -> PropositionRecord:
    return PropositionRecord(
        id=id,
        siglaTipo="PL",
        numero=5725,
        ano=2026,
        ementa=summary,
        dataApresentacao="2026-11-02T15:50",
    )


def test_save_propositions_updates_instead_of_duplicating():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        assert save_propositions(session, [proposition(1, "Old summary")]) == 1
        session.commit()
        assert save_propositions(session, [proposition(1, "New summary")]) == 0
        session.commit()

        saved = session.scalars(select(Proposition)).one()
        assert saved.summary == "New summary"
        assert saved.presented_on.isoformat() == "2026-11-02"
