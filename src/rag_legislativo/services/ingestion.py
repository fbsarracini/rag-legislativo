import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import (
    Authorship,
    Mandate,
    Party,
    Politician,
    Proposition,
    TextStatus,
)
from rag_legislativo.services.pdf import extract_text
from rag_legislativo.sources.chamber import (
    AuthorRecord,
    DeputyRecord,
    DetailsRecord,
    PropositionRecord,
)

CHAMBER = "chamber"
MIN_TEXT_LENGTH = 200


def normalize_name(name: str) -> str:
    """Lowercase and strip accents: "José Guimarães" becomes "jose guimaraes"."""
    decomposed = unicodedata.normalize("NFKD", name)
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(without_accents.lower().split())


def save_parties(session: Session, acronyms: set[str]) -> int:
    """Insert the parties that do not exist yet and return how many were created"""
    existing = set(session.scalars(select(Party.acronym)))
    missing = acronyms - existing
    session.add_all(Party(acronym=acronym) for acronym in sorted(missing))
    return len(missing)


def save_deputies(session: Session, records: Iterable[DeputyRecord]) -> int:
    """Insert or update deputies and return how many mandates were created."""
    mandates = session.scalars(select(Mandate).where(Mandate.house == CHAMBER)).all()
    mandate_by_key = {(m.source_id, m.legislature): m for m in mandates}
    politician_by_source = {m.source_id: m.politician for m in mandates}

    created = 0
    for record in records:
        source_id = str(record.source_id)

        politician = politician_by_source.get(source_id)
        if politician is None:
            politician = Politician()
            politician_by_source[source_id] = politician
            session.add(politician)
        politician.name = record.name
        politician.normalized_name = normalize_name(record.name)

        key = (source_id, record.legislature)
        if key not in mandate_by_key:
            mandate = Mandate(
                politician=politician,
                house=CHAMBER,
                source_id=source_id,
                state=record.state,
                legislature=record.legislature,
            )
            mandate_by_key[key] = mandate
            session.add(mandate)
            created += 1

    return created


def save_propositions(session: Session, records: Iterable[PropositionRecord]) -> int:
    """Insert or update propositions and return how many were created."""
    by_source_id = {str(record.source_id): record for record in records}
    query = select(Proposition).where(
        Proposition.house == CHAMBER, Proposition.source_id.in_(by_source_id)
    )

    existing = {
        proposition.source_id: proposition for proposition in session.scalars(query)
    }

    for source_id, record in by_source_id.items():
        proposition = existing.get(source_id)
        if proposition is None:
            proposition = Proposition(house=CHAMBER, source_id=source_id)
            session.add(proposition)
        proposition.type = record.type
        proposition.number = record.number
        proposition.year = record.year
        proposition.summary = record.summary
        proposition.presented_on = record.presented_at.date()

    return len(by_source_id) - len(existing)


def pending_authors(session: Session) -> list[Proposition]:
    """Return the propositions whose authors were not fetched yet."""
    query = (
        select(Proposition)
        .where(Proposition.house == CHAMBER, Proposition.authors_fetched_at.is_(None))
        .order_by(Proposition.presented_on, Proposition.id)
    )

    return list(session.scalars(query))


def politician_ids_by_source(session: Session) -> dict[str, int]:
    """Map the Chamber id of each deputy to our politician id."""
    query = select(Mandate.source_id, Mandate.politician_id).where(
        Mandate.house == CHAMBER
    )
    return {
        source_id: politician_id for source_id, politician_id in session.execute(query)
    }


def save_authors(
    proposition: Proposition,
    records: Iterable[AuthorRecord],
    politician_ids: dict[str, int],
) -> list[str]:
    """Link a proposition to its authors and return the names that were not found."""
    current = {
        authorship.politician_id: authorship for authorship in proposition.authorships
    }
    authorships: dict[int, Authorship] = {}
    not_found = []

    for record in records:
        politician_id = (
            politician_ids.get(record.deputy_id) if record.deputy_id else None
        )
        if politician_id is None:
            not_found.append(record.name)
            continue
        authorship = current.get(politician_id) or Authorship(
            politician_id=politician_id
        )
        authorship.signature_order = record.signature_order
        authorship.is_proposer = record.is_proposer
        authorships[politician_id] = authorship

    proposition.authorships = list(authorships.values())
    proposition.authors_fetched_at = datetime.now(UTC)
    return not_found


def pending_details(session: Session, refresh: bool = False) -> list[Proposition]:
    """Return the propositions without details, or all of them, oldest fetch first."""
    query = select(Proposition).where(Proposition.house == CHAMBER)
    if not refresh:
        query = query.where(Proposition.details_fetched_at.is_(None))
    query = query.order_by(
        Proposition.details_fetched_at.asc().nulls_first(), Proposition.id
    )
    return list(session.scalars(query))


def save_details(proposition: Proposition, record: DetailsRecord) -> None:
    """Update the status and the full text link of a proposition."""
    updated_at = record.status.updated_at
    proposition.status = record.status.description
    proposition.status_date = updated_at.date() if updated_at else None
    if proposition.full_text_url != (record.full_text_url or None):
        proposition.full_text_url = record.full_text_url or None
        proposition.text_fetched_at = None  # the file changed: extract it again
    proposition.details_fetched_at = datetime.now(UTC)


def pending_texts(session: Session) -> list[Proposition]:
    """Return the propositions that have a file but were not extracted yet."""
    query = (
        select(Proposition)
        .where(
            Proposition.full_text_url.is_not(None),
            Proposition.text_fetched_at.is_(None),
        )
        .order_by(Proposition.id)
    )
    return list(session.scalars(query))


def save_text(proposition: Proposition, content: bytes) -> None:
    """Extract the text of a PDF and store it with its status."""
    proposition.text_fetched_at = datetime.now(UTC)
    proposition.full_text = None
    proposition.text_hash = None

    try:
        text = extract_text(content)
    except Exception:  # noqa: BLE001 - a broken PDF can raise anything and must not stop the batch
        proposition.text_status = TextStatus.INVALID
        return

    if len(text) < MIN_TEXT_LENGTH:
        proposition.text_status = TextStatus.SCANNED
        return

    proposition.full_text = text
    proposition.text_hash = sha256(text.encode()).hexdigest()
    proposition.text_status = TextStatus.EXTRACTED
