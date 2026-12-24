from collections.abc import Sequence

import numpy as np
import pytest

from rag_legislativo.indexing.chunking import SemanticChunker, estimate_tokens
from rag_legislativo.indexing.paragraphs import (
    Paragraph,
    Section,
    drop_signatures,
    split_paragraphs,
)


def fake_embed(texts: Sequence[str]) -> np.ndarray:
    """Pretend to be the model: each subject points to a different side."""
    return np.array(
        [
            [1.0, 0.01 * i] if "escola" in text else [0.01 * i, 1.0]
            for i, text in enumerate(texts)
        ]
    )


@pytest.fixture
def chunker() -> SemanticChunker:
    return SemanticChunker(fake_embed)


def bill(texts: Sequence[str]) -> list[Paragraph]:
    return [Paragraph(text, Section.BILL) for text in texts]


def rationale(texts: Sequence[str]) -> list[Paragraph]:
    return [Paragraph(text, Section.RATIONALE) for text in texts]


def test_split_paragraphs_joins_broken_lines():
    text = (
        "O CONGRESSO NACIONAL decreta:\n"
        "Art. 1º Fica criada a política de\n"
        "\n"
        "transporte escolar.\n"
        "Art. 2º Esta Lei entra em vigor na data de sua\n"
        "publicação.\n"
        "JUSTIFICAÇÃO\n"
        "O projeto é importante."
    )
    assert split_paragraphs(text) == [
        Paragraph("O CONGRESSO NACIONAL decreta:", Section.BILL),
        Paragraph(
            "Art. 1º Fica criada a política de transporte escolar.", Section.BILL
        ),
        Paragraph(
            "Art. 2º Esta Lei entra em vigor na data de sua publicação.", Section.BILL
        ),
        Paragraph("O projeto é importante.", Section.RATIONALE),
    ]


def test_short_text_becomes_a_single_chunk(chunker):
    [chunk] = chunker.create_chunks(
        bill(["Art. 1º Fica criada.", "Art. 2º Entra em vigor."])
    )
    assert chunk.text == "Art. 1º Fica criada.\nArt. 2º Entra em vigor."


def test_subjects_are_separated_even_when_interleaved(chunker):
    texts = [
        f"{'escola' if i % 2 else 'trânsito'} {i} " + "palavra " * 30 for i in range(12)
    ]
    chunks = chunker.create_chunks(rationale([text.strip() for text in texts]))
    assert len(chunks) > 1
    assert all(
        ("escola" in chunk.text) != ("trânsito" in chunk.text) for chunk in chunks
    )


def test_no_paragraph_is_lost_or_repeated_and_budget_is_respected():
    # Random vectors produce clusters and orphans, exercising every path
    rng = np.random.default_rng(0)
    chunker = SemanticChunker(lambda texts: rng.normal(size=(len(texts), 8)))

    for size in range(1, 60):
        texts = [
            f"item {i} " + "palavra " * int(rng.integers(1, 90)) for i in range(size)
        ]
        texts = [text.strip() for text in texts]
        chunks = chunker.create_chunks(rationale(texts))
        assert all(
            estimate_tokens(chunk.text) <= chunker.max_tokens for chunk in chunks
        )
        assert sorted(line for c in chunks for line in c.text.splitlines()) == sorted(
            texts
        )


def test_bill_keeps_the_order_and_the_articles_together(chunker):
    filler = " palavra" * 60
    texts = [
        f"Art. 1º Altera o Código.{filler * 2}",
        f"Art. 2º Fica criado o crime.{filler}",
        "Pena - reclusão, de 1 a 5 anos.",
        f"§ 1º A pena é aumentada se:{filler}",
        "I - houver vantagem;",
        "II - houver robôs;",
        "Art. 3º Entra em vigor.",
    ]
    chunks = [chunk.text.splitlines() for chunk in chunker.create_chunks(bill(texts))]
    assert chunks == [texts[:1], texts[1:]]


def test_long_article_repeats_its_opening_in_each_part(chunker):
    opening = "Art. 1º São diretrizes da política:"
    items = [f"{number} - diretriz{' palavra' * 50}" for number in range(12)]
    chunks = chunker.create_chunks(bill([opening, *items]))

    assert len(chunks) > 1
    assert all(chunk.text.startswith(opening) for chunk in chunks)
    assert all(estimate_tokens(chunk.text) <= chunker.max_tokens for chunk in chunks)
    found = [line for c in chunks for line in c.text.splitlines() if line != opening]
    assert found == items


def test_long_paragraph_is_split_without_losing_words(chunker):
    text = ("Uma frase qualquer do texto. " * 200).strip()
    chunks = chunker.create_chunks(bill([text]))
    assert len(chunks) > 1
    assert " ".join(chunk.text for chunk in chunks).split() == text.split()


def test_bill_and_rationale_are_never_mixed(chunker):
    paragraphs = [
        Paragraph("Art. 1º Fica criada.", Section.BILL),
        Paragraph("É importante.", Section.RATIONALE),
    ]
    sections = [chunk.section for chunk in chunker.create_chunks(paragraphs)]
    assert sections == [Section.BILL, Section.RATIONALE]


def test_broadcast_license_uses_only_the_summary(chunker):
    summary = "Aprova o ato que renova a permissão outorgada à Rádio X"
    [chunk] = chunker.chunk_proposition("PDL", summary, "texto longo " * 500)
    assert chunk.text == summary


def test_signature_is_dropped_but_an_annex_is_kept():
    reason = rationale(["O projeto é importante."])
    signature = rationale(
        ["Sala das Sessões, em ___ de 2026.", "FULANO", "Deputado Federal"]
    )
    annex = rationale(["ANEXO " + "palavra " * 60])

    assert drop_signatures(reason + signature) == reason
    assert drop_signatures(reason + signature + annex) == reason + signature + annex
