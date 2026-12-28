"""Classify the propositions by subject, in small batches, using Groq."""

import time
from collections.abc import Callable, Sequence
from typing import Literal, get_args

import httpx
from pydantic import BaseModel, ConfigDict

from rag_legislativo.answering.interpreter import GROQ_URL
from rag_legislativo.config.prompts import TOPICS_PROMPT
from rag_legislativo.db.models import Proposition

Topic = Literal[
    "Saúde",
    "Educação",
    "Segurança e justiça",
    "Economia e tributos",
    "Trabalho e previdência",
    "Direitos humanos e assistência social",
    "Meio ambiente e agricultura",
    "Transporte e cidades",
    "Comunicação e tecnologia",
    "Cultura, esporte e homenagens",
    "Política, eleições e administração pública",
    "Relações exteriores e defesa",
    "Outros",
]
TOPICS: tuple[str, ...] = get_args(Topic)

BATCH_SIZE = 20
SUMMARY_LIMIT = 300
ATTEMPTS = 3


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    topic: Topic


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[Item]


def classify(
    client: httpx.Client,
    api_key: str,
    model: str,
    propositions: Sequence[Proposition],
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, str]:
    """Return the topic of each proposition of one batch, by id."""
    lines = [
        f"{item.id}: {' '.join((item.summary or '').split())[:SUMMARY_LIMIT]}"
        for item in propositions
    ]
    body = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 2000,
        "messages": [
            {"role": "system", "content": TOPICS_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "classification",
                "strict": True,
                "schema": Classification.model_json_schema(),
            },
        },
    }
    for attempt in range(1, ATTEMPTS + 1):
        response = client.post(
            GROQ_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body
        )
        if response.status_code != 429 or attempt == ATTEMPTS:
            break
        wait = float(response.headers.get("retry-after", 60))
        # A long wait means the daily limit is over: better to stop and run again later
        if wait > 120:
            break
        sleep(wait)

    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    asked = {item.id for item in propositions}
    result = Classification.model_validate_json(content)
    return {item.id: item.topic for item in result.items if item.id in asked}
