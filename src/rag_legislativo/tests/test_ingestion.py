from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from rag_legislativo.db.models import Authorship, Base, Mandate, Politician, Proposition
from rag_legislativo.services.ingestion import (
    normalize_name,
    pending_authors,
    pending_details,
    politician_ids_by_source,
    save_authors,
    save_deputies,
    save_details,
    save_propositions,
)
from rag_legislativo.sources.chamber import (
    BASE_URL,
    AuthorRecord,
    DeputyRecord,
    DetailsRecord,
    PropositionRecord,
)


def record(id: int, name: str, party: str, legislature: int = 57) -> DeputyRecord:
    return DeputyRecord(
        id=id, nome=name, siglaPartido=party, siglaUf="SP", idLegislatura=legislature
    )


def test_normalize_name():
    assert normalize_name("  José  Guimarães ") == "jose guimaraes"


def test_save_deputies_does_not_duplicate():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    # Ana changed parties, so the API returns her twice
    records = [record(1, "Ana", "PT"), record(1, "Ana", "MDB"), record(2, "Bia", "PL")]

    with Session(engine) as session:
        assert save_deputies(session, records) == 2
        session.commit()
        assert save_deputies(session, records) == 0
        session.commit()

        # Same person in a new legislature: new mandate, same politician
        assert save_deputies(session, [record(1, "Ana", "MDB", legislature=58)]) == 1
        session.commit()

        assert session.scalar(select(func.count()).select_from(Politician)) == 2
        assert session.scalar(select(func.count()).select_from(Mandate)) == 3


def proposition(id: int, summary: str) -> PropositionRecord:
    return PropositionRecord(
        id=id,
        siglaTipo="PL",
        numero=5725,
        ano=2026,
        ementa=summary,
        dataApresentacao="2026-11-02T15:50",
    )


def test_save_propositions_updates_instead_of_duplicating():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        assert save_propositions(session, [proposition(1, "Old summary")]) == 1
        session.commit()
        assert save_propositions(session, [proposition(1, "New summary")]) == 0
        session.commit()

        saved = session.scalars(select(Proposition)).one()
        assert saved.summary == "New summary"
        assert saved.presented_on.isoformat() == "2026-11-02"


def author(uri: str, name: str, order: int, proposer: int) -> AuthorRecord:
    return AuthorRecord(
        uri=f"{BASE_URL}{uri}", nome=name, ordemAssinatura=order, proponente=proposer
    )


def test_save_authors_links_deputies_and_reports_the_others():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    records = [
        author("/deputados/2", "Bia", order=2, proposer=0),
        author("/deputados/1", "Ana", order=1, proposer=1),
        author("/orgaos/78", "Senado Federal", order=3, proposer=0),
    ]

    with Session(engine) as session:
        save_deputies(session, [record(1, "Ana", "PT"), record(2, "Bia", "PL")])
        save_propositions(session, [proposition(1, "Summary")])
        session.commit()
        politician_ids = politician_ids_by_source(session)
        [saved] = pending_authors(session)

        # Saving twice must not duplicate
        for _ in range(2):
            assert save_authors(saved, records, politician_ids) == ["Senado Federal"]
            session.commit()

        assert pending_authors(session) == []
        assert session.scalar(select(func.count()).select_from(Authorship)) == 2
        proposer = session.scalars(
            select(Authorship).where(Authorship.is_proposer)
        ).one()
        assert proposer.politician_id == politician_ids["1"]


def test_save_details_updates_status_and_marks_as_fetched():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    details = DetailsRecord(
        urlInteiroTeor="https://example.com/text.pdf",
        statusProposicao={
            "descricaoSituacao": "Aguardando Parecer",
            "dataHora": "2026-11-10T12:01",
        },
    )

    with Session(engine) as session:
        save_propositions(session, [proposition(1, "Summary")])
        session.commit()
        [saved] = pending_details(session)
        save_details(saved, details)
        session.commit()

        assert saved.status == "Aguardando Parecer"
        assert saved.status_date.isoformat() == "2026-11-10"
        assert saved.full_text_url == "https://example.com/text.pdf"
        assert pending_details(session) == []
        assert pending_details(session, refresh=True) == [saved]
