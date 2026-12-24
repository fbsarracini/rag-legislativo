from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.batch import run_batch
from rag_legislativo.db.models import Base, Proposition, TextStatus
from rag_legislativo.services import ingestion
from rag_legislativo.services.pdf import clean_text


@pytest.fixture
def proposition() -> Proposition:
    return Proposition(source_id="1", full_text_url="https://example.com/1")


def blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_clean_text_removes_nul_and_extra_spaces():
    assert (
        clean_text("Art.  1º\x00 \n\n\n\n Fica   criado ") == "Art. 1º\n\nFica criado"
    )


def test_pdf_without_text_is_marked_as_scanned(proposition):
    ingestion.save_text(proposition, blank_pdf())
    assert proposition.text_status == TextStatus.SCANNED
    assert proposition.full_text is None


def test_broken_file_is_marked_as_invalid(proposition):
    ingestion.save_text(proposition, b"<html>not a pdf</html>")
    assert proposition.text_status == TextStatus.INVALID


def test_valid_text_is_saved_with_hash(proposition, monkeypatch):
    monkeypatch.setattr(ingestion, "extract_text", lambda content: "Art. 1º " * 50)
    ingestion.save_text(proposition, b"pdf")
    assert proposition.text_status == TextStatus.EXTRACTED
    assert len(proposition.text_hash) == 64


def test_run_batch_continues_after_a_network_error():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    items = [Proposition(source_id=str(number)) for number in range(3)]

    def action(item: Proposition) -> None:
        if item.source_id == "1":
            raise httpx.ReadTimeout("slow")

    with Session(engine) as session:
        result = run_batch(session, items, "Test", action)

    assert (result.saved, result.failed) == (2, 1)
