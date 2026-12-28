import json
from datetime import date

import httpx

from rag_legislativo.db.models import Proposition
from rag_legislativo.services.topics import classify


def test_classify_waits_on_the_limit_and_ignores_unknown_ids():
    items = [{"id": 1, "topic": "Saúde"}, {"id": 99, "topic": "Outros"}]
    content = json.dumps({"items": items})
    responses = [
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(200, json={"choices": [{"message": {"content": content}}]}),
    ]
    waits = []
    proposition = Proposition(id=1, summary="Summary", presented_on=date(2026, 11, 1))

    transport = httpx.MockTransport(lambda request: responses.pop(0))
    with httpx.Client(transport=transport) as client:
        result = classify(client, "fake", "model", [proposition], sleep=waits.append)

    assert result == {1: "Saúde"}
    assert waits == [7.0]
