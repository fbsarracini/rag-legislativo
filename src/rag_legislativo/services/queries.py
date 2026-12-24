from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Authorship, Party, Politician, Proposition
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


def find_party(session: Session, acronym: str) -> Party | None:
    """Find a party by its acronym, ignoring case: "pcdob" finds "PCdoB"."""
    return session.scalar(
        select(Party).where(func.lower(Party.acronym) == acronym.lower())
    )


def list_politician_propositions(
    session: Session,
    politician_id: int,
    type: str | None = None,
    year: int | None = None,
    only_proposer: bool = True,
    limit: int = 20,
    offset: int = 0,
) -> tuple[int, list[Proposition]]:
    """Return the total and one page of the propositions signed by a politician."""
    signed = select(Authorship.proposition_id).where(
        Authorship.politician_id == politician_id
    )
    if only_proposer:
        signed = signed.where(Authorship.is_proposer)
    return _page(session, signed, type, year, limit, offset)


def list_party_propositions(
    session: Session,
    party_id: int,
    type: str | None = None,
    year: int | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[int, list[Proposition]]:
    """Return the propositions whose proposers were in the party on the presentation date."""
    proposed = select(Authorship.proposition_id).where(
        Authorship.party_id == party_id, Authorship.is_proposer
    )
    return _page(session, proposed, type, year, limit, offset)


def _page(
    session: Session,
    proposition_ids: Select[tuple[int]],
    type: str | None,
    year: int | None,
    limit: int,
    offset: int,
) -> tuple[int, list[Proposition]]:
    # "IN" counts each proposition once, even with many authors of the same party
    query = select(Proposition).where(Proposition.id.in_(proposition_ids))
    if type:
        query = query.where(Proposition.type == type.upper())
    if year:
        query = query.where(Proposition.year == year)

    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    page = query.order_by(Proposition.presented_on.desc(), Proposition.id.desc())
    return total, list(session.scalars(page.limit(limit).offset(offset)))
