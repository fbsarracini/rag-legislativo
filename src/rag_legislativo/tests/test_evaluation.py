from datetime import datetime
from pathlib import Path

import pytest

from rag_legislativo.search.evaluation import (
    EvaluationCase,
    describe_result,
    load_cases,
    recall,
    reciprocal_rank,
    save_result,
)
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


def test_describe_result():
    case = EvaluationCase("question", {"a", "b", "z"})
    assert describe_result(case, ["x", "b", "a"]) == [
        "    question",
        "        expected: b (#2), a (#3), z (not found)",
        "        found:    1. x, 2. ***b***, 3. ***a***",
    ]
    assert describe_result(case, [])[-1] == "        found:    nothing"


def test_save_result(tmp_path):
    path = save_result(
        tmp_path / "results",
        ["mode", "dense"],
        now=datetime(2026, 12, 30, 16, 5, 9),
        limit=10,
        questions=17,
    )
    assert path == tmp_path / "results" / "2026-12-30-160509.txt"
    assert path.read_text(encoding="utf-8").splitlines() == [
        "date:      2026-12-30 16:05:09",
        "limit:     10",
        "questions: 17",
        "",
        "mode",
        "dense",
    ]


def test_evaluation_file_is_valid():
    cases = load_cases(Path("evaluation/questions.json"))
    assert len(cases) >= 15
    assert all(case.relevant for case in cases)
