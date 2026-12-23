import typer
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from rag_legislativo.config.settings import Settings
from rag_legislativo.db.session import create_session
from rag_legislativo.services.db_health_check import check_postgres, check_qdrant
from rag_legislativo.services.ingestion import save_deputies, save_parties
from rag_legislativo.sources.chamber import create_client, fetch_deputies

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
