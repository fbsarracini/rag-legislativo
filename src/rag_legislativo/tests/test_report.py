from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Authorship, Base, Party, Politician, Proposition
from rag_legislativo.services.report import build_report, previous_month


def proposition(number, presented_on, type="PL", summary="Summary", proposer=True):
    authorships = []
    if proposer:
        authorships = [
            Authorship(politician_id=1, party_id=1, signature_order=1, is_proposer=True)
        ]
    return Proposition(
        house="chamber",
        source_id=str(number),
        type=type,
        number=number,
        year=presented_on.year,
        summary=summary,
        presented_on=presented_on,
        authorships=authorships,
    )


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Party(id=1, acronym="ABC"))
        session.add(Politician(id=1, name="Ana", normalized_name="ana"))
        session.add_all(
            [
                proposition(1, date(2026, 10, 5)),
                proposition(2, date(2026, 11, 2)),
                proposition(3, date(2026, 11, 30), proposer=False),
                proposition(4, date(2026, 11, 9), "PDL", "Aprova o ato que renova"),
            ]
        )
        session.commit()
        yield session


def test_report_counts_and_compares(session):
    report = build_report(session, "2026-11")

    assert "| **Total** | 2 | 1 | +1 |" in report
    assert "| Licenças de rádio e TV (à parte) | 1 | 0 | +1 |" in report
    assert "| 1 | ABC | 1 |" in report
    assert "| 1 | Ana | 1 |" in report
    assert "1 projetos (por exemplo" in report


def test_report_without_previous_month(session):
    assert "Diferença" not in build_report(session, "2026-10")


def test_report_of_empty_month_fails(session):
    with pytest.raises(ValueError):
        build_report(session, "2025-01")


def test_previous_month_crosses_the_year():
    assert previous_month("2027-01") == "2026-12"


def test_report_groups_by_topic(session):
    assert "## Assuntos" not in build_report(session, "2026-11")
    session.query(Proposition).filter_by(number=2).update({"topic": "Saúde"})
    session.commit()

    report = build_report(session, "2026-11")
    assert "| Saúde | 1 |" in report
    assert "| Sem classificação | 1 |" in report
