import json
from datetime import date

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.answering.context import build_context
from rag_legislativo.answering.writer import write_answer
from rag_legislativo.db.models import Base, Proposition


def test_context_groups_chunks_and_filters_the_month():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(
            Proposition(
                id=1,
                house="chamber",
                source_id="1",
                type="PL",
                number=7,
                year=2026,
                summary="Summary",
                presented_on=date(2026, 11, 3),
            )
        )
        session.commit()
        payloads = [
            {"proposition_id": 1, "text": "first"},
            {"proposition_id": 1, "text": "second"},
        ]

        context, items = build_context(session, payloads)
        assert context.count("## PL 7/2026") == 1
        assert "first\n---\nsecond" in context
        assert len(items) == 1
        assert build_context(session, payloads, month=10) == ("", [])


def test_write_answer_sends_the_question_and_the_context():
    def handler(request):
        content = json.loads(request.content)["messages"][1]["content"]
        assert content == "Pergunta: q\n\nctx"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "resposta"}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert write_answer(client, "fake", "model", "q", "ctx") == "resposta"
