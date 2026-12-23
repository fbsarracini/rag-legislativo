import typer
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from rag_legislativo.config.settings import Settings
from rag_legislativo.services.db_health_check import check_postgres, check_qdrant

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
