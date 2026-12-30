"""The whole path from a question to an answer, shared by the CLI and the API."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import httpx
from sqlalchemy.orm import Session

from rag_legislativo.answering.context import build_context
from rag_legislativo.answering.interpreter import Question, interpret
from rag_legislativo.answering.pipeline import answer
from rag_legislativo.answering.resolver import find_politician
from rag_legislativo.answering.writer import write_answer
from rag_legislativo.db.models import Proposition
from rag_legislativo.search.filters import SearchFilters
from rag_legislativo.services.queries import find_party

# Receives the subject and the filters, returns the payloads of the best chunks
Retriever = Callable[[str, SearchFilters], list[dict]]


@dataclass
class Answer:
    text: str
    sources: list[Proposition] = field(default_factory=list)


def cited(text: str, items: Sequence[Proposition]) -> list[Proposition]:
    """Keep only the propositions that the answer mentions."""
    text = re.sub(r"(?<=\d)\.(?=\d)", "", text)
    return [
        item
        for item in items
        if re.search(
            rf"\b{item.type}\s+(n[ºo°]\.?\s*)?{item.number}/{item.year}\b", text
        )
    ]


def answer_question(
    session: Session,
    client: httpx.Client,
    api_key: str,
    model: str,
    text: str,
    retrieve: Retriever,
) -> Answer:
    question = interpret(client, api_key, model, text)
    if question.intent != "search":
        result = answer(session, question)
        return Answer(result.message, result.items[:10])

    filters = _filters(session, question)
    if isinstance(filters, str):
        return Answer(filters)

    payloads = retrieve(question.topic or text, filters)
    context, items = build_context(session, payloads, question.month)
    if not items:
        return Answer("Não encontrei projetos sobre isso com esses filtros.")

    written = write_answer(client, api_key, model, text, context)
    return Answer(written, cited(written, items))


def _filters(session: Session, question: Question) -> SearchFilters | str:
    """Turn names into filters. A name that is not found never drops the filter."""
    person = party = None
    if question.politician:
        person = find_politician(session, question.politician)
        if isinstance(person, str):
            return person
    if question.party:
        party = find_party(session, question.party)
        if party is None:
            return f"Não encontrei o partido {question.party}."
    return SearchFilters(
        party=party.acronym if party else None,
        politician_id=person.id if person else None,
        type=question.bill_type,
        year=question.year,
    )
