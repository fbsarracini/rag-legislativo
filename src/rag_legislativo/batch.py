from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx
import typer
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Proposition


@dataclass
class BatchResult:
    saved: int = 0
    failed: int = 0


def run_batch(
    session: Session,
    propositions: Sequence[Proposition],
    label: str,
    action: Callable[[Proposition], None],
) -> BatchResult:
    """Apply an action to each proposition, saving one at a time."""
    result = BatchResult()

    with typer.progressbar(propositions, label=label) as progress:
        for proposition in progress:
            try:
                action(proposition)
            except httpx.HTTPError:
                session.rollback()
                result.failed += 1
                continue
            session.commit()
            result.saved += 1

    typer.echo(f"Propositions updated: {result.saved}")
    typer.echo(f"Failed (run again to retry): {result.failed}")
    return result
