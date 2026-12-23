import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """RAG Legislativo: perguntas sobre proposições"""


@app.command()
def status() -> None:
    """Project Status"""
    typer.echo("Is running!")
