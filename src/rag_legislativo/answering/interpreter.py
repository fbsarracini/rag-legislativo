"""Turn a question in Portuguese into structured data, using Groq."""

from datetime import date
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict

from rag_legislativo.config.prompts import INTERPRET_PROMPT

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["search", "list", "count", "status"]
    politician: str | None
    party: str | None
    topic: str | None
    bill_type: Literal["PL", "PEC", "PLP", "PDL"] | None
    number: int | None
    year: int | None
    month: int | None


def interpret(
    client: httpx.Client, api_key: str, model: str, text: str, today: date | None = None
) -> Question:
    """Ask the model to fill the Question fields."""
    response = client.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": INTERPRET_PROMPT.format(today=today or date.today()),
                },
                {"role": "user", "content": text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "question",
                    "strict": True,
                    "schema": Question.model_json_schema(),
                },
            },
        },
    )
    response.raise_for_status()
    return Question.model_validate_json(
        response.json()["choices"][0]["message"]["content"]
    )
