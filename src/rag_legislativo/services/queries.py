from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Authorship, Politician, Proposition
from rag_legislativo.services.ingestion import normalize_name


def search_politicians(
    session: Session, name: str, limit: int = 20
) -> list[Politician]:
    """Find politicians whose name contains the text, ignoring case and accents."""
    query = (
        select(Politician)
        .where(
            Politician.normalized_name.contains(normalize_name(name), autoescape=True)
        )
        .order_by(Politician.name)
        .limit(limit)
    )
    return list(session.scalars(query))


def list_propositions(
    session: Session,
    politician_id: int,
    type: str | None = None,
    year: int | None = None,
    only_proposer: bool = True,
    limit: int = 20,
    offset: int = 0,
) -> tuple[int, list[Proposition]]:
    """Return the total and one page of the propositions signed by a politician."""
    query = (
        select(Proposition)
        .join(Authorship)
        .where(Authorship.politician_id == politician_id)
    )
    if only_proposer:
        query = query.where(Authorship.is_proposer)
    if type:
        query = query.where(Proposition.type == type.upper())
    if year:
        query = query.where(Proposition.year == year)

    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = query.order_by(Proposition.presented_on.desc(), Proposition.id.desc())
    return total, list(session.scalars(page.limit(limit).offset(offset)))
