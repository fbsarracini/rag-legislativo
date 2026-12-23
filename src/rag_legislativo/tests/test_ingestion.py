from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Base, Mandate, Politician
from rag_legislativo.services.ingestion import normalize_name, save_deputies
from rag_legislativo.sources.chamber import DeputyRecord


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
