import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    relevant: set[str]


def load_cases(path: Path) -> list[EvaluationCase]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationCase(item["question"], set(item["relevant"])) for item in items]


def recall(found: Sequence[str], relevant: set[str]) -> float:
    """How many of the right answers appeared: 1.0 means all of them."""
    return len(relevant.intersection(found)) / len(relevant)


def reciprocal_rank(found: Sequence[str], relevant: set[str]) -> float:
    """How high the first right answer is: 1.0 for the first place, 0.5 for the second..."""
    for position, title in enumerate(found, start=1):
        if title in relevant:
            return 1 / position
    return 0.0


def describe_result(case: EvaluationCase, found: Sequence[str]) -> list[str]:
    """Show the position of each right answer and everything found, in order."""
    positions = {title: place for place, title in enumerate(found, start=1)}
    expected = sorted(
        case.relevant, key=lambda title: (positions.get(title, len(found) + 1), title)
    )
    places = [
        f"{title} (#{positions[title]})"
        if title in positions
        else f"{title} (not found)"
        for title in expected
    ]
    results = [
        f"{place}. ***{title}***" if title in case.relevant else f"{place}. {title}"
        for place, title in enumerate(found, start=1)
    ]
    return [
        f"    {case.question}",
        f"        expected: {', '.join(places)}",
        f"        found:    {', '.join(results) or 'nothing'}",
    ]


def save_result(
    folder: Path,
    lines: Sequence[str],
    *,
    now: datetime,
    limit: int,
    questions: int,
) -> Path:
    """Write the result to a new file, with what is needed to compare it later."""
    header = [
        f"date:      {now:%Y-%m-%d %H:%M:%S}",
        f"limit:     {limit}",
        f"questions: {questions}",
        "",
    ]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y-%m-%d-%H%M%S}.txt"
    path.write_text("\n".join([*header, *lines]) + "\n", encoding="utf-8")
    return path
