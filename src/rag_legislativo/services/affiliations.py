from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.orm import Session

from rag_legislativo.db.models import (
    Authorship,
    Mandate,
    Party,
    PartyAffiliation,
    Politician,
    Proposition,
)
from rag_legislativo.services.ingestion import CHAMBER, save_parties
from rag_legislativo.sources.chamber import HistoryRecord


def pending_history(
    session: Session, max_age_days: int
) -> list[tuple[Politician, str]]:
    """Return the deputies whose history is missing or old, with their Chamber id."""
    limit = datetime.now(UTC) - timedelta(days=max_age_days)
    query = (
        select(Politician, func.min(Mandate.source_id))
        .join(Mandate)
        .where(Mandate.house == CHAMBER)
        .where(
            or_(
                Politician.history_fetched_at.is_(None),
                Politician.history_fetched_at < limit,
            )
        )
        .group_by(Politician.id)
        .order_by(Politician.id)
    )
    return [(politician, source_id) for politician, source_id in session.execute(query)]


def party_changes(records: Iterable[HistoryRecord]) -> dict[date, str]:
    """Reduce the history to the dates when the party really changed."""
    changes: dict[date, str] = {}
    current = None
    for record in sorted(records, key=lambda record: record.changed_at):
        if record.party and record.has_real_date and record.party != current:
            current = record.party
            changes[record.changed_at.date()] = current
    return changes


def save_history(
    session: Session, politician: Politician, records: list[HistoryRecord]
) -> None:
    """Replace the party affiliations of a politician."""
    changes = party_changes(records)
    save_parties(session, set(changes.values()))
    session.flush()
    party_ids = {
        acronym: id for acronym, id in session.execute(select(Party.acronym, Party.id))
    }

    session.execute(
        delete(PartyAffiliation).where(PartyAffiliation.politician_id == politician.id)
    )
    session.add_all(
        PartyAffiliation(
            politician_id=politician.id,
            start_date=start_date,
            party_id=party_ids[acronym],
        )
        for start_date, acronym in changes.items()
    )
    politician.history_fetched_at = datetime.now(UTC)


def assign_parties(session: Session) -> int:
    """Fill the party each author had on the presentation date; return how many are missing."""
    party_on_date = (
        select(PartyAffiliation.party_id)
        .join(Proposition, Proposition.id == Authorship.proposition_id)
        .where(
            PartyAffiliation.politician_id == Authorship.politician_id,
            PartyAffiliation.start_date <= Proposition.presented_on,
        )
        .order_by(PartyAffiliation.start_date.desc())
        .limit(1)
        .correlate(Authorship)
        .scalar_subquery()
    )
    session.execute(
        update(Authorship)
        .values(party_id=party_on_date)
        .execution_options(synchronize_session=False)
    )
    missing = (
        select(func.count())
        .select_from(Authorship)
        .where(Authorship.party_id.is_(None))
    )
    return session.scalar(missing) or 0
