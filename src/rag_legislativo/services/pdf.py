import re
from io import BytesIO

from pypdf import PdfReader


def clean_text(text: str) -> str:
    """Remove invalid characters and extra whitespace, keeping the line breaks."""
    # Postgres rejects NUL characters and broken unicode, which some PDFs contain
    text = text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_text(content: bytes) -> str:
    """Return the text of every page of a PDF."""
    reader = PdfReader(BytesIO(content))
    return clean_text("\n\n".join(page.extract_text() for page in reader.pages))
