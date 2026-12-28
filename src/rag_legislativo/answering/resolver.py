"""Find in Postgres what the question mentions by name."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Politician
from rag_legislativo.services.ingestion import normalize_name


def find_politician(session: Session, text: str) -> Politician | str:
    """Return the deputy, or a message explaining why there is no single one."""
    name = normalize_name(text)
    people = session.scalars(
        select(Politician).where(Politician.normalized_name.contains(name))
    ).all()
    exact = [person for person in people if person.normalized_name == name]
    people = exact or people
    if not people:
        return f"Não encontrei {text} entre os deputados."
    if len(people) > 1:
        names = ", ".join(sorted(person.name for person in people)[:10])
        return f"Há mais de um deputado com esse nome: {names}."
    return people[0]
