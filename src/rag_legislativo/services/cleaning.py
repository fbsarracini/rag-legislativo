import re

# Lines printed on every page by the Chamber's system, not written by the author.
# The size limits protect the text: a longer line may have a piece of the bill glued to it.
NOISE_PATTERNS = [
    r"\*CD\d+\*.{0,30}",
    r"Apresentação: \d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}\.\d+ - .{0,30}",
    r"Para verificar a assinatura, acesse https://\S+",
    r"Assinado eletronicamente pelo\(a\).{0,80}",
    r"CÂMARA DOS DEPUTADOS",
]
NOISE_LINE = re.compile("|".join(NOISE_PATTERNS))


def remove_noise(text: str) -> str:
    """Drop page headers, page numbers and signatures, and shorten the dotted lines."""
    # Dots mean "the rest of the law stays the same", so they are kept as [...]
    text = re.sub(r"\.{10,}", "[...]", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if not NOISE_LINE.fullmatch(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(_remove_page_numbers(lines))).strip()


def is_broadcast_license(type: str, summary: str | None) -> bool:
    """Tell whether it is a PDL that only approves a radio or TV license."""
    return type == "PDL" and (summary or "").startswith("Aprova o ato que")


def _remove_page_numbers(lines: list[str]) -> list[str]:
    """Drop the lines that only have the next page number: 1 (or 2), 2, 3..."""
    kept = []
    page = 0
    for line in lines:
        number = int(line) if re.fullmatch(r"[0-9]{1,3}", line) else None
        # The first page often has no number, so the count may start at 2
        if number is not None and (number == page + 1 or (page == 0 and number == 2)):
            page = number
        else:
            kept.append(line)
    return kept
