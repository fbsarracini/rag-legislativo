import json
from datetime import date

import httpx

from rag_legislativo.answering.interpreter import Question, interpret


def test_interpret_sends_a_strict_schema_and_reads_the_answer():
    answer = dict.fromkeys(Question.model_fields) | {
        "intent": "search",
        "topic": "educação",
    }

    def handler(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        assert request.headers["Authorization"] == "Bearer fake"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        assert "2026-12-27" in body["messages"][0]["content"]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(answer)}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        question = interpret(client, "fake", "model", "?", today=date(2026, 12, 27))

    assert question.intent == "search"
    assert question.topic == "educação"
    assert question.party is None
