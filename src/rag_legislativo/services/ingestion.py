import unicodedata
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Mandate, Party, Politician
from rag_legislativo.sources.chamber import DeputyRecord

CHAMBER = "chamber"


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
