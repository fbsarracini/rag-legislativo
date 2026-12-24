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
    """Drop page headers and signatures, and shorten the dotted lines."""
    # Dots mean "the rest of the law stays the same", so they are kept as [...]
    text = re.sub(r"\.{10,}", "[...]", text)
    lines = [
        line for line in text.splitlines() if not NOISE_LINE.fullmatch(line.strip())
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def is_broadcast_license(type: str, summary: str | None) -> bool:
    """Tell whether it is a PDL that only approves a radio or TV license."""
    return type == "PDL" and (summary or "").startswith("Aprova o ato que")
