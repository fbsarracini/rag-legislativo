"""Decide how to answer a question and fetch the data from Postgres."""

from dataclasses import dataclass, field

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from rag_legislativo.answering.interpreter import Question
from rag_legislativo.answering.resolver import find_politician
from rag_legislativo.db.models import Authorship, Proposition
from rag_legislativo.services.cleaning import is_broadcast_license
from rag_legislativo.services.queries import find_party
from rag_legislativo.services.report import TEST_SUMMARIES


@dataclass
class Result:
    message: str
    items: list[Proposition] = field(default_factory=list)


def answer(session: Session, question: Question) -> Result:
    """Answer the questions that Postgres alone can solve."""
    if question.intent == "search" or question.topic:
        return Result(
            "Não sei contar nem listar por assunto: a busca traz só os mais relevantes."
        )
    if question.intent == "status":
        return _status(session, question)
    return _list(session, question)


def _status(session: Session, question: Question) -> Result:
    if not (question.bill_type and question.number and question.year):
        return Result("Informe tipo, número e ano, por exemplo: PL 5742/2026.")

    query = select(Proposition).where(
        Proposition.type == question.bill_type,
        Proposition.number == question.number,
        Proposition.year == question.year,
    )
    item = session.scalars(query).first()
    label = f"{question.bill_type} {question.number}/{question.year}"
    if item is None:
        return Result(f"{label} não está na base.")
    return Result(f"{label}: {item.status or 'sem situação informada'}", [item])


def _list(session: Session, question: Question) -> Result:
    """List or count propositions. A name that is not found never drops the filter."""
    query = select(Proposition).order_by(
        Proposition.presented_on.desc(), Proposition.number
    )
    filters = []
    authorship = [Authorship.is_proposer]

    if question.politician:
        person = find_politician(session, question.politician)
        if isinstance(person, str):
            return Result(person)
        authorship.append(Authorship.politician_id == person.id)
        filters.append(person.name)

    if question.party:
        party = find_party(session, question.party)
        if party is None:
            return Result(f"Não encontrei o partido {question.party}.")
        authorship.append(Authorship.party_id == party.id)
        filters.append(party.acronym)

    if len(authorship) > 1:
        query = query.where(Proposition.authorships.any(and_(*authorship)))
    if question.bill_type:
        query = query.where(Proposition.type == question.bill_type)
        filters.append(question.bill_type)
    if question.number:
        query = query.where(Proposition.number == question.number)

    items = [
        item
        for item in session.scalars(query)
        if not is_broadcast_license(item.type, item.summary)
        and (item.summary or "").strip().lower() not in TEST_SUMMARIES
        and (question.year is None or item.presented_on.year == question.year)
        and (question.month is None or item.presented_on.month == question.month)
    ]

    first, last = session.execute(
        select(func.min(Proposition.presented_on), func.max(Proposition.presented_on))
    ).one()
    coverage = f"{first:%d/%m/%Y} a {last:%d/%m/%Y}" if first else "vazia"
    label = ", ".join(filters) or "sem filtros"
    period = (
        f"{question.month:02d}/{question.year}"
        if question.month and question.year
        else str(question.year or "todo o período")
    )
    return Result(
        f"{len(items)} proposições ({label}; {period}). "
        f"Sem licenças de rádio e TV. Base: {coverage}.",
        items,
    )
