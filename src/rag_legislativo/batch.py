from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx
import typer
from sqlalchemy.orm import Session


@dataclass
class BatchResult:
    saved: int = 0
    failed: int = 0


def run_batch[Item](
    session: Session,
    items: Sequence[Item],
    label: str,
    action: Callable[[Item], None],
) -> BatchResult:
    """Apply an action to each item, saving one at a time."""
    result = BatchResult()

    with typer.progressbar(items, label=label) as progress:
        for item in progress:
            try:
                action(item)
            except httpx.HTTPError:
                session.rollback()
                result.failed += 1
                continue
            session.commit()
            result.saved += 1

    typer.echo(f"Updated: {result.saved}")
    typer.echo(f"Failed (run again to retry): {result.failed}")
    return result
