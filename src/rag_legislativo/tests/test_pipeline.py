from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.answering.interpreter import Question
from rag_legislativo.answering.pipeline import answer
from rag_legislativo.db.models import Authorship, Base, Party, Politician, Proposition


def question(intent, **fields):
    return Question(
        **dict.fromkeys(Question.model_fields) | {"intent": intent} | fields
    )


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Party(id=1, acronym="PT"))
        session.add(Politician(id=1, name="Ana Lima", normalized_name="ana lima"))
        for number, type, day in [
            (1, "PL", date(2026, 11, 3)),
            (2, "PEC", date(2026, 11, 4)),
            (3, "PL", date(2026, 10, 5)),
        ]:
            session.add(
                Proposition(
                    house="chamber",
                    source_id=str(number),
                    type=type,
                    number=number,
                    year=2026,
                    summary="Summary",
                    presented_on=day,
                    authorships=[
                        Authorship(
                            politician_id=1,
                            party_id=1,
                            signature_order=1,
                            is_proposer=True,
                        )
                    ],
                )
            )
        session.commit()
        yield session


def test_count_filters_by_party_type_and_month(session):
    result = answer(
        session, question("count", party="PT", bill_type="PL", year=2026, month=11)
    )
    assert [item.number for item in result.items] == [1]
    assert result.message.startswith("1 proposições (PT, PL; 11/2026)")


def test_list_by_politician_ignores_accents(session):
    assert len(answer(session, question("list", politician="Ána")).items) == 3


def test_unknown_name_does_not_drop_the_filter(session):
    assert answer(session, question("list", politician="Bia")).items == []
    assert answer(session, question("count", party="XYZ")).items == []


def test_status(session):
    result = answer(session, question("status", bill_type="PL", number=1, year=2026))
    assert result.message == "PL 1/2026: sem situação informada"
