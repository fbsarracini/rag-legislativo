from pathlib import Path

import pytest

from rag_legislativo.search.evaluation import load_cases, recall, reciprocal_rank
from rag_legislativo.search.question import format_law_numbers


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("alteração da Lei 9504", "alteração da Lei 9.504"),
        ("Lei nº 14133, de 2021", "Lei nº 14.133, de 2021"),
        ("Lei 9.504 de 1997", "Lei 9.504 de 1997"),
        ("lei complementar 214", "lei complementar 214"),
        ("projetos de 2026 sobre o PL 5745", "projetos de 2026 sobre o PL 5745"),
    ],
)
def test_format_law_numbers(question, expected):
    assert format_law_numbers(question) == expected


def test_metrics():
    assert recall(["a", "b", "c"], {"a", "c"}) == 1
    assert recall(["a", "b"], {"a", "z"}) == 0.5
    assert recall([], {"a"}) == 0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0


def test_evaluation_file_is_valid():
    cases = load_cases(Path("evaluation/questions.json"))
    assert len(cases) >= 15
    assert all(case.relevant for case in cases)
