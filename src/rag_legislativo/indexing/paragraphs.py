import re
from dataclasses import dataclass
from enum import StrEnum


class Section(StrEnum):
    BILL = "bill"
    RATIONALE = "rationale"


@dataclass(frozen=True)
class Paragraph:
    text: str
    section: Section


# Beginnings that always open a paragraph: Art. 1º, § 2º, Parágrafo único, IV -, a)
STRUCTURE = re.compile(
    r"[\"“]?(Art\.\s*\d|§|Parágrafo único|[IVXLC]+\s*[-–—]|[a-z]\)\s|\[\.\.\.\])"
)
RATIONALE_TITLE = re.compile(r"JUSTIFICA(ÇÃO|ÇÕES|TIVA|TIVAS)\W*", re.IGNORECASE)
SENTENCE_END = (".", ";", ":", "!", "?", "”", '"', "[...]")


def _is_rationale_title(line: str) -> bool:
    # Some documents write the title with spaces: "J U S T I F I C A Ç Ã O"
    return RATIONALE_TITLE.fullmatch(line.replace(" ", "")) is not None


def _is_title(line: str) -> bool:
    return len(line) >= 8 and line.isupper()


def split_paragraphs(text: str) -> list[Paragraph]:
    """Rebuild the paragraphs of a text whose lines were broken by the PDF."""
    paragraphs: list[Paragraph] = []
    section = Section.BILL
    current: list[str] = []

    def close() -> None:
        if current:
            paragraphs.append(Paragraph(" ".join(current), section))
            current.clear()

    for line in (raw.strip() for raw in text.splitlines()):
        if _is_rationale_title(line):
            close()
            section = Section.RATIONALE
            continue

        previous = current[-1] if current else ""
        # A blank line in the middle of a sentence is only a page break, so it closes nothing
        if (
            STRUCTURE.match(line)
            or _is_title(line)
            or _is_title(previous)
            or previous.endswith(SENTENCE_END)
        ):
            close()
        if line:
            current.append(line)

    close()
    return paragraphs
