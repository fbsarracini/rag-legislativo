from datetime import date

from rag_legislativo.answering.answer_service import cited
from rag_legislativo.db.models import Proposition


def test_only_cited_propositions_are_sources():
    items = [
        Proposition(type="PL", number=number, year=2026, presented_on=date(2026, 11, 1))
        for number in (5745, 574, 5995)
    ]
    text = "O **PL\u202f5.745/2026** propõe. O PL nº 5995/2026 também."

    assert [item.number for item in cited(text, items)] == [5745, 5995]
    assert cited("Nada sobre isso.", items) == []
