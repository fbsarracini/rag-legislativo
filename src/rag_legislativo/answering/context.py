"""Build what the language model reads before answering a search."""

from collections.abc import Sequence

from sqlalchemy.orm import Session

from rag_legislativo.db.models import Proposition


def build_context(
    session: Session, payloads: Sequence[dict], month: int | None = None
) -> tuple[str, list[Proposition]]:
    """Group the chunks by proposition and add the current data from Postgres."""
    chunks: dict[int, list[str]] = {}
    for payload in payloads:
        chunks.setdefault(payload["proposition_id"], []).append(payload["text"])

    blocks: list[str] = []
    propositions: list[Proposition] = []
    for proposition_id, texts in chunks.items():
        item = session.get(Proposition, proposition_id)
        if item is None or (month and item.presented_on.month != month):
            continue
        propositions.append(item)
        excerpts = "\n---\n".join(texts)
        blocks.append(
            f"## {item.type} {item.number}/{item.year}\n"
            f"Situação: {item.status or 'não informada'}\n"
            f"Ementa: {item.summary}\n"
            f"Trechos:\n{excerpts}"
        )
    return "\n\n".join(blocks), propositions
