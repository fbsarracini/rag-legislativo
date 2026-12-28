"""Monthly report built only from Postgres data."""

from collections import Counter
from collections.abc import Sequence
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from rag_legislativo.db.models import Party, Politician, Proposition
from rag_legislativo.services.cleaning import is_broadcast_license

TYPES = ["PL", "PEC", "PLP", "PDL"]
ADVANCED_MARKERS = ("sanção", "norma jurídica", "senado", "promulgação")
TOP = 10
TEST_SUMMARIES = {"teste de comissão"}


def month_bounds(month: str) -> tuple[date, date]:
    """Turn 'YYYY-MM' into the first day of the month and of the next one."""
    start = date.fromisoformat(f"{month}-01")
    end = date(start.year + start.month // 12, start.month % 12 + 1, 1)
    return start, end


def previous_month(month: str) -> str:
    start, _ = month_bounds(month)
    year, number = (
        (start.year, start.month - 1) if start.month > 1 else (start.year - 1, 12)
    )
    return f"{year}-{number:02d}"


def load_month(
    session: Session, month: str
) -> tuple[list[Proposition], list[Proposition]]:
    """Return the propositions of a month, split into regular ones and broadcast licenses."""
    start, end = month_bounds(month)
    query = (
        select(Proposition)
        .where(Proposition.presented_on >= start, Proposition.presented_on < end)
        .options(selectinload(Proposition.authorships))
        .order_by(Proposition.presented_on, Proposition.type, Proposition.number)
    )
    regular, licenses = [], []
    for item in session.scalars(query):
        if (item.summary or "").strip().lower() in TEST_SUMMARIES:
            continue
        target = licenses if is_broadcast_license(item.type, item.summary) else regular
        target.append(item)
    return regular, licenses


def _ranking(counter: Counter, names: dict[int, str]) -> list[str]:
    rows = sorted(counter.items(), key=lambda pair: (-pair[1], names[pair[0]]))[:TOP]
    lines = ["| # | Nome | Projetos |", "|---|---|---|"]
    lines += [
        f"| {i} | {names[key]} | {total} |" for i, (key, total) in enumerate(rows, 1)
    ]
    return lines if rows else ["Sem dados."]


def _describe(item: Proposition) -> str:
    summary = " ".join((item.summary or "").replace("º?", "º ").split())
    if len(summary) > 200:
        summary = summary[:200].rsplit(" ", 1)[0] + "…"
    label = f"{item.type} {item.number}/{item.year}"
    status = item.status or "sem situação informada"
    return f"- [{label}]({item.official_url}) ({status}): {summary}"


def _by_type(items: Sequence[Proposition]) -> Counter:
    return Counter(item.type for item in items)


def _topics(items: Sequence[Proposition]) -> list[str]:
    """Count and list the propositions of each topic, the biggest first."""
    groups: dict[str, list[Proposition]] = {}
    for item in items:
        if item.topic:
            groups.setdefault(item.topic, []).append(item)
    if not groups:
        return []

    ordered = sorted(
        groups.items(), key=lambda pair: (pair[0] == "Outros", -len(pair[1]), pair[0])
    )
    lines = [
        "",
        "## Assuntos",
        "",
        "Classificação feita por IA a partir da ementa; pode errar.",
    ]
    lines += ["", "| Assunto | Projetos |", "|---|---|"]
    lines += [f"| {topic} | {len(group)} |" for topic, group in ordered]
    missing = len(items) - sum(len(group) for group in groups.values())
    if missing:
        lines.append(f"| Sem classificação | {missing} |")
    for topic, group in ordered:
        links = ", ".join(
            f"[{i.type} {i.number}/{i.year}]({i.official_url})" for i in group
        )
        lines += ["", f"### {topic}", "", links]
    return lines


def build_report(session: Session, month: str, full: bool = False) -> str:
    """Render the report of a month as Markdown."""
    regular, licenses = load_month(session, month)
    if not regular and not licenses:
        raise ValueError(f"No propositions found for {month}")

    before = previous_month(month)
    old_regular, old_licenses = load_month(session, before)
    has_before = bool(old_regular or old_licenses)

    parties: Counter = Counter()
    deputies: Counter = Counter()
    without_deputy = 0
    for item in regular:
        proposers = [a for a in item.authorships if a.is_proposer]
        if not proposers:
            without_deputy += 1
        deputies.update(a.politician_id for a in proposers)
        parties.update({a.party_id for a in proposers if a.party_id is not None})

    party_names = dict(session.execute(select(Party.id, Party.acronym)).all())
    deputy_names = dict(
        session.execute(
            select(Politician.id, Politician.name).where(Politician.id.in_(deputies))
        ).all()
    )

    updated = max(item.updated_at for item in regular + licenses)
    lines = [
        f"# Proposições apresentadas na Câmara em {month}",
        "",
        f"Última atualização dos dados: {updated:%d/%m/%Y}.",
        "",
        "> Projeto apresentado não é lei: ele ainda precisa ser analisado e aprovado.",
        "",
        "## Totais",
        "",
        f"| Tipo | {month} |" + (f" {before} | Diferença |" if has_before else ""),
        "|---|---|" + ("---|---|" if has_before else ""),
    ]

    now, then = _by_type(regular), _by_type(old_regular)
    types = TYPES + sorted((now.keys() | then.keys()) - set(TYPES))
    rows = [(name, now[name], then[name]) for name in types]
    rows.append(("**Total**", len(regular), len(old_regular)))
    rows.append(("Licenças de rádio e TV (à parte)", len(licenses), len(old_licenses)))
    for name, current, old in rows:
        extra = f" {old} | {current - old:+d} |" if has_before else ""
        lines.append(f"| {name} | {current} |{extra}")

    lines += _topics(regular)
    lines += [
        "",
        "## Partidos",
        "",
        "Partido do proponente na data do protocolo. Um projeto com proponentes de partidos",
        "diferentes conta uma vez para cada um, então a soma pode passar do total.",
        "",
        *_ranking(parties, party_names),
        "",
        "## Deputados proponentes",
        "",
        *_ranking(deputies, deputy_names),
        "",
        "## Projetos sem deputado proponente",
        "",
        f"{without_deputy} projetos (por exemplo, do Executivo, do Senado ou de comissões).",
        "",
        "## Projetos mais avançados",
        "",
    ]
    advanced = [
        item
        for item in regular
        if any(marker in (item.status or "").lower() for marker in ADVANCED_MARKERS)
    ]
    lines += [_describe(item) for item in advanced] or [
        "Nenhum até a última atualização."
    ]
    if full:
        lines += [
            "",
            "## Todos os projetos",
            "",
            *[_describe(item) for item in regular],
        ]
    return "\n".join(lines) + "\n"
