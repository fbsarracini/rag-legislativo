from calendar import monthrange
from datetime import datetime
from typing import Annotated

import httpx
import typer
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from rag_legislativo.config.settings import Settings
from rag_legislativo.db.session import create_session
from rag_legislativo.services.db_health_check import check_postgres, check_qdrant
from rag_legislativo.services.ingestion import (
    pending_authors,
    pending_details,
    politician_ids_by_source,
    save_authors,
    save_deputies,
    save_details,
    save_parties,
    save_propositions,
)
from rag_legislativo.sources.chamber import (
    create_client,
    fetch_authors,
    fetch_deputies,
    fetch_details,
    fetch_propositions,
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def principal() -> None:
    """RAG Legislativo: perguntas sobre proposições."""


@app.command()
def status() -> None:
    """Mostra se o Postgres e o Qdrant estão no ar."""
    config = Settings()
    failed = False

    for name, check in [
        ("Postgres", check_postgres),
        ("Qdrant", check_qdrant),
    ]:
        try:
            check(config)
            typer.echo(f"{name}: ok")
        except (SQLAlchemyError, ApiException) as error:
            typer.echo(f"{name}: ERRO - {error}")
            failed = True

    if failed:
        raise typer.Exit(code=1)


@app.command()
def deputies(legislature: int = 57) -> None:
    """Fetch the deputies of a legislature and save."""
    with create_client() as client:
        records = list(fetch_deputies(client, legislature))

    acronyms = {record.party for record in records if record.party}

    with create_session() as session, session.begin():
        new_parties = save_parties(session, acronyms)
        new_mandates = save_deputies(session, records)

    typer.echo(f"Records fetched: {len(records)}")
    typer.echo(f"New parties: {new_parties}")
    typer.echo(f"New mandates: {new_mandates}")


@app.command()
def ingest(
    month: Annotated[
        datetime, typer.Option(formats=["%Y-%m"], help="Month to ingest: 2026-11")
    ],
) -> None:
    """Fetch the propositions presented in a month and save them."""
    start = month.date()
    end = start.replace(day=monthrange(start.year, start.month)[1])

    with create_client() as client:
        records = list(fetch_propositions(client, start, end))

    with create_session() as session, session.begin():
        created = save_propositions(session, records)

    typer.echo(f"Period: {start} to {end}")
    typer.echo(f"Records fetched: {len(records)}")
    typer.echo(f"New propositions: {created}")


@app.command()
def authors(limit: int | None = None) -> None:
    """Fetch the authors of the propositions that do not have them yet."""
    saved = 0
    failed = 0
    not_found: set[str] = set()

    with create_client() as client, create_session() as session:
        politician_ids = politician_ids_by_source(session)
        propositions = pending_authors(session)[:limit]

        with typer.progressbar(propositions, label="Authors") as progress:
            for proposition in progress:
                try:
                    records = fetch_authors(client, proposition.source_id)
                except httpx.HTTPError:
                    failed += 1
                    continue
                not_found.update(save_authors(proposition, records, politician_ids))
                session.commit()
                saved += 1

    typer.echo(f"Propositions updated: {saved}")
    typer.echo(f"Failed (run again to retry): {failed}")
    typer.echo(f"Authors that are not known deputies: {len(not_found)}")
    for name in sorted(not_found)[:10]:
        typer.echo(f"  {name}")


@app.command()
def details(limit: int | None = None, refresh: bool = False) -> None:
    """Fetch the status and full text link of the propositions."""
    saved = 0
    failed = 0

    with create_client() as client, create_session() as session:
        propositions = pending_details(session, refresh)[:limit]

        with typer.progressbar(propositions, label="Details") as progress:
            for proposition in progress:
                try:
                    record = fetch_details(client, proposition.source_id)
                except httpx.HTTPError:
                    failed += 1
                    continue
                save_details(proposition, record)
                session.commit()
                saved += 1

    typer.echo(f"Propositions updated: {saved}")
    typer.echo(f"Failed (run again to retry): {failed}")
