import re

from qdrant_client import models

THOUSANDS_DOT = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")

BM25_OPTIONS = models.Bm25Config(language="portuguese", ascii_folding=True)


def bm25_document(text: str) -> models.Document:
    """Ask Qdrant to turn the text into a BM25 vector, with Portuguese rules."""
    # "Lei 9.504" and "Lei 9504" must be the same word
    text = THOUSANDS_DOT.sub("", text)
    return models.Document(text=text, model="qdrant/bm25", options=BM25_OPTIONS)
