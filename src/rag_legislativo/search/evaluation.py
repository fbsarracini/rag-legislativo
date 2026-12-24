import json
from collections.abc import Sequence
from dataclasses import dataclass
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
