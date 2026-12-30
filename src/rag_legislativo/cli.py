import time
from calendar import monthrange
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Annotated

import httpx
import typer
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from rag_legislativo.answering.answer_service import answer_question
from rag_legislativo.answering.interpreter import interpret as interpret_question
from rag_legislativo.answering.retrieval import load_retriever
from rag_legislativo.batch import run_batch
from rag_legislativo.config.settings import Settings
from rag_legislativo.db.models import Politician, Proposition
from rag_legislativo.db.session import create_session
from rag_legislativo.indexing.paragraphs import split_paragraphs
from rag_legislativo.search.evaluation import (
    describe_result,
    load_cases,
    recall,
    reciprocal_rank,
    save_result,
)
from rag_legislativo.search.filters import SearchFilters
from rag_legislativo.search.question import format_law_numbers
from rag_legislativo.search.store import ChunkStore, SearchMode
from rag_legislativo.services import affiliations, ingestion
from rag_legislativo.services.cleaning import remove_noise
from rag_legislativo.services.db_health_check import check_postgres, check_qdrant
from rag_legislativo.services.report import build_report, load_month
from rag_legislativo.services.topics import BATCH_SIZE, classify
from rag_legislativo.sources import chamber

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """RAG Legislativo: questions about Brazilian legislative proposals."""


@app.command()
def status() -> None:
    """Show whether Postgres and Qdrant are up."""
    settings = Settings()
    failed = False

    for name, check in [("Postgres", check_postgres), ("Qdrant", check_qdrant)]:
        try:
            check(settings)
            typer.echo(f"{name}: ok")
        except (SQLAlchemyError, ApiException) as error:
            typer.echo(f"{name}: ERROR - {error}")
            failed = True

    if failed:
        raise typer.Exit(code=1)


@app.command()
def deputies(legislature: int = 57) -> None:
    """Fetch the deputies of a legislature and save them."""
    with chamber.create_client() as client:
        records = list(chamber.fetch_deputies(client, legislature))

    acronyms = {record.party for record in records if record.party}

    with create_session() as session, session.begin():
        new_parties = ingestion.save_parties(session, acronyms)
        new_mandates = ingestion.save_deputies(session, records)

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

    with chamber.create_client() as client:
        records = list(chamber.fetch_propositions(client, start, end))

    with create_session() as session, session.begin():
        created = ingestion.save_propositions(session, records)

    typer.echo(f"Period: {start} to {end}")
    typer.echo(f"Records fetched: {len(records)}")
    typer.echo(f"New propositions: {created}")


@app.command()
def authors(limit: int | None = None) -> None:
    """Fetch the authors of the propositions that do not have them yet."""
    not_found: set[str] = set()

    with chamber.create_client() as client, create_session() as session:
        politician_ids = ingestion.politician_ids_by_source(session)

        def update(proposition: Proposition) -> None:
            records = chamber.fetch_authors(client, proposition.source_id)
            not_found.update(
                ingestion.save_authors(proposition, records, politician_ids)
            )

        run_batch(
            session, ingestion.pending_authors(session)[:limit], "Authors", update
        )

    typer.echo(f"Authors that are not known deputies: {len(not_found)}")
    for name in sorted(not_found):
        typer.echo(f"  {name}")


@app.command()
def details(limit: int | None = None, refresh: bool = False) -> None:
    """Fetch the status and full text link of the propositions."""
    with chamber.create_client() as client, create_session() as session:

        def update(proposition: Proposition) -> None:
            record = chamber.fetch_details(client, proposition.source_id)
            ingestion.save_details(proposition, record)

        run_batch(
            session,
            ingestion.pending_details(session, refresh)[:limit],
            "Details",
            update,
        )


@app.command()
def texts(limit: int | None = None) -> None:
    """Download the PDF of the propositions and extract the text."""
    statuses: Counter[str] = Counter()

    with chamber.create_client() as client, create_session() as session:

        def update(proposition: Proposition) -> None:
            content = chamber.download_file(client, proposition.full_text_url)
            ingestion.save_text(proposition, content)
            statuses[proposition.text_status] += 1

        run_batch(session, ingestion.pending_texts(session)[:limit], "Texts", update)

    for name, count in statuses.most_common():
        typer.echo(f"  {name}: {count}")


@app.command()
def paragraphs(proposition_id: int) -> None:
    """Show how the text of a proposition is split into paragraphs."""
    with create_session() as session:
        proposition = session.get(Proposition, proposition_id)
        if proposition is None or not proposition.full_text:
            typer.echo("Proposition not found or without text")
            raise typer.Exit(code=1)
        text = remove_noise(proposition.full_text)

    for number, paragraph in enumerate(split_paragraphs(text), start=1):
        typer.echo(f"[{number}] ({paragraph.section}) {paragraph.text}\n")


@app.command()
def chunks(proposition_id: int) -> None:
    """Show how a proposition is split into chunks, using the real model."""
    # PyTorch takes seconds to load, so only the commands that need it import it
    from rag_legislativo.embeddings.dense import DenseEmbedder
    from rag_legislativo.indexing.chunking import SemanticChunker

    with create_session() as session:
        proposition = session.get(Proposition, proposition_id)
        if proposition is None:
            typer.echo("Proposition not found")
            raise typer.Exit(code=1)

        embedder = DenseEmbedder(Settings().embedding_model)
        typer.echo(f"Model loaded on: {embedder.device}\n")

        chunker = SemanticChunker(embedder.embed, embedder.count_tokens)
        result = chunker.chunk_proposition(
            proposition.type, proposition.summary, proposition.full_text
        )

    for number, chunk in enumerate(result, start=1):
        tokens = embedder.count_tokens(chunk.text)
        typer.echo(f"=== Chunk {number} ({chunk.section}, {tokens} tokens) ===")
        typer.echo(f"{chunk.text}\n")


@app.command()
def parties(limit: int | None = None, max_age_days: int = 20) -> None:
    """Fetch the party history of the deputies and fill the party of each author."""
    with chamber.create_client() as client, create_session() as session:

        def save(item: tuple[Politician, str]) -> None:
            politician, source_id = item
            records = chamber.fetch_history(client, source_id)
            affiliations.save_history(session, politician, records)

        pending = affiliations.pending_history(session, max_age_days)
        run_batch(session, pending[:limit], "Parties", save)

        missing = affiliations.assign_parties(session)
        session.commit()

    typer.echo(f"Authors without a party on the date: {missing}")


@app.command()
def index(limit: int | None = None, reindex: bool = False) -> None:
    """Send the new and changed propositions to Qdrant."""
    from rag_legislativo.embeddings.colbert import ColbertEmbedder
    from rag_legislativo.embeddings.dense import DenseEmbedder
    from rag_legislativo.indexing.chunking import SemanticChunker
    from rag_legislativo.indexing.indexer import Indexer

    settings = Settings()
    embedder = DenseEmbedder(settings.embedding_model)
    colbert = ColbertEmbedder(embedder.model, settings.embedding_model)
    typer.echo(f"Model loaded on: {embedder.device}")

    store = ChunkStore(QdrantClient(url=settings.qdrant_url))
    store.prepare(dimension=embedder.embed(["test"]).shape[1])
    total_chunks = 0

    with create_session() as session:
        chunker = SemanticChunker(embedder.embed, embedder.count_tokens)
        indexer = Indexer(session, chunker, embedder.embed, colbert.embed, store)

        def save(proposition: Proposition) -> None:
            nonlocal total_chunks
            total_chunks += indexer.index(proposition)

        run_batch(session, indexer.pending(reindex)[:limit], "Index", save)
        remaining = len(indexer.pending())

    typer.echo(f"Chunks written: {total_chunks}")
    if remaining:
        typer.echo(
            f"Still pending: {remaining}. The search keeps using the previous version."
        )
    else:
        store.activate()


@app.command()
def search(
    question: str,
    party: str | None = None,
    politician_id: int | None = None,
    type: str | None = None,
    year: int | None = None,
    mode: SearchMode = SearchMode.RERANK,
    limit: int = 5,
    per_proposition: int = 1,
) -> None:
    """Search the chunks, with optional filters. Modes: dense, sparse, hybrid or rerank."""
    from rag_legislativo.embeddings.colbert import ColbertEmbedder
    from rag_legislativo.embeddings.dense import DenseEmbedder

    question = format_law_numbers(question)
    settings = Settings()
    embedder = DenseEmbedder(settings.embedding_model)
    store = ChunkStore(QdrantClient(url=settings.qdrant_url))
    filters = SearchFilters(
        party=party, politician_id=politician_id, type=type, year=year
    )
    [vector] = embedder.embed([question])
    [tokens] = ColbertEmbedder(embedder.model, settings.embedding_model).embed(
        [question]
    )

    points = store.search(
        question,
        vector.tolist(),
        tokens.tolist(),
        filters.to_qdrant(),
        mode,
        limit,
        per_proposition,
    )
    for point in points:
        chunk = point.payload
        parties = ", ".join(chunk["proposer_parties"]) or "-"
        title = f"{chunk['type']} {chunk['number']}/{chunk['year']}"
        typer.echo(f"[{point.score:.3f}] {title} ({parties}, {chunk['section']})")
        typer.echo(f"  {' '.join(chunk['text'].split())[:250]}\n")


@app.command()
def evaluate(
    path: Path = Path("evaluation/questions.json"),
    limit: int = 10,
    details: Annotated[
        bool, typer.Option(help="Show what each question found and where.")
    ] = False,
    output: Annotated[
        Path | None, typer.Option(help="Folder where the result is also saved.")
    ] = None,
) -> None:
    """Compare the search modes using questions with known answers."""
    from rag_legislativo.embeddings.colbert import ColbertEmbedder
    from rag_legislativo.embeddings.dense import DenseEmbedder

    settings = Settings()
    embedder = DenseEmbedder(settings.embedding_model)
    colbert = ColbertEmbedder(embedder.model, settings.embedding_model)
    store = ChunkStore(QdrantClient(url=settings.qdrant_url))

    cases = load_cases(path)
    questions = [format_law_numbers(case.question) for case in cases]
    vectors = embedder.embed(questions).tolist()
    tokens = [matrix.tolist() for matrix in colbert.embed(questions)]
    filters = SearchFilters().to_qdrant()

    lines = []

    def show(line: str) -> None:
        typer.echo(line)
        lines.append(line)

    typer.echo()
    show(f"{'mode':<10}{'recall@' + str(limit):>12}{'MRR':>8}")
    for mode in SearchMode:
        recalls, ranks, notes = [], [], []
        for case, question, vector, matrix in zip(
            cases, questions, vectors, tokens, strict=True
        ):
            points = store.search(question, vector, matrix, filters, mode, limit)
            found = [
                f"{point.payload['type']} {point.payload['number']}/{point.payload['year']}"
                for point in points
            ]
            recalls.append(recall(found, case.relevant))
            ranks.append(reciprocal_rank(found, case.relevant))
            if details:
                notes.extend(describe_result(case, found))
            elif ranks[-1] < 1:
                notes.append(f"    not first ({ranks[-1]:.2f}): {case.question}")

        mean_recall, mean_rank = sum(recalls) / len(cases), sum(ranks) / len(cases)
        show(f"{mode.value:<10}{mean_recall:>12.2f}{mean_rank:>8.2f}")
        for note in notes:
            show(note)

    if output:
        saved = save_result(
            output,
            lines,
            now=datetime.now(),
            limit=limit,
            questions=len(cases),
        )
        typer.echo(f"\nResult saved to {saved}")


@app.command()
def report(month: str, full: bool = False) -> None:
    """Write the report of a month (YYYY-MM) to reports/."""
    with create_session() as session:
        try:
            content = build_report(session, month, full)
        except ValueError as error:
            typer.echo(f"ERROR - {error}")
            raise typer.Exit(code=1) from error

    path = Path("reports") / f"{month}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(content, encoding="utf-8")
    typer.echo(f"Report saved to {path}")


@app.command()
def interpret(text: str) -> None:
    """Show how a question is understood."""
    settings = Settings()
    with httpx.Client(timeout=30) as client:
        question = interpret_question(
            client, settings.groq_api_key, settings.groq_model, text
        )
    typer.echo(question.model_dump_json(indent=2))


@app.command()
def ask(text: str) -> None:
    """Answer a question using the database and the search."""
    settings = Settings()

    def retrieve(query, filters):
        return load_retriever(settings.embedding_model, settings.qdrant_url)(
            query, filters
        )

    with httpx.Client(timeout=60) as client, create_session() as session:
        result = answer_question(
            session, client, settings.groq_api_key, settings.groq_model, text, retrieve
        )
        typer.echo(result.text)
        if result.sources:
            typer.echo("\nFontes:")
        for item in result.sources:
            typer.echo(f"- {item.type} {item.number}/{item.year}: {item.official_url}")


@app.command()
def topics(month: str, limit: int | None = None) -> None:
    """Classify the propositions of a month (YYYY-MM) that have no topic yet."""
    settings = Settings()

    with httpx.Client(timeout=60) as client, create_session() as session:
        regular, _ = load_month(session, month)
        pending = [item for item in regular if item.topic is None][:limit]
        typer.echo(f"To classify: {len(pending)}")

        for start in range(0, len(pending), BATCH_SIZE):
            if start:
                time.sleep(35)  # keeps under the tokens per minute of the free plan
            batch = pending[start : start + BATCH_SIZE]
            try:
                found = classify(
                    client, settings.groq_api_key, settings.groq_model, batch
                )
            except (httpx.HTTPError, ValueError) as error:
                typer.echo(f"ERROR - {error}. Run again to continue.")
                raise typer.Exit(code=1) from error

            for item in batch:
                item.topic = found.get(item.id)
            session.commit()
            typer.echo(
                f"Classified: {min(start + BATCH_SIZE, len(pending))}/{len(pending)}"
            )
