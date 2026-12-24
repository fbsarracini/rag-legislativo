import re

LAW_NUMBER = re.compile(
    r"\b(lei|leis|lei complementar|lc|decreto|decreto-lei)(\s+n[º°o.]*)?\s+(\d{4,6})(?!\d|\.\d)",
    re.IGNORECASE,
)


def format_law_numbers(question: str) -> str:
    """Write "Lei 9504" as "Lei 9.504", the way the bills do, so the models recognize it."""

    def add_dot(found: re.Match[str]) -> str:
        name, separator, number = (
            found.group(1),
            found.group(2) or "",
            int(found.group(3)),
        )
        return f"{name}{separator} {number:,}".replace(",", ".")

    return LAW_NUMBER.sub(add_dot, question)
