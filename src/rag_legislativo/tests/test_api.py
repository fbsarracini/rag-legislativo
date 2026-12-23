from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from rag_legislativo.api.dependencies import get_session
from rag_legislativo.api.main import app
from rag_legislativo.db.models import Authorship, Base, Politician, Proposition


@pytest.fixture
def client():
    # StaticPool keeps a single in-memory database shared by the whole test
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add(Politician(id=1, name="José Silva", normalized_name="jose silva"))
        for number, is_proposer in [(10, True), (11, False)]:
            session.add(
                Proposition(
                    house="chamber",
                    source_id=str(number),
                    type="PL",
                    number=number,
                    year=2026,
                    summary="Summary",
                    presented_on=date(2026, 11, 2),
                    authorships=[
                        Authorship(
                            politician_id=1, signature_order=1, is_proposer=is_proposer
                        )
                    ],
                )
            )
        session.commit()

        app.dependency_overrides[get_session] = lambda: session
        yield TestClient(app)
        app.dependency_overrides.clear()


def test_search_ignores_accents(client):
    response = client.get("/v1/politicians", params={"name": "JOSE"})
    assert response.json() == [{"id": 1, "name": "José Silva"}]


def test_propositions_returns_only_proposer_by_default(client):
    body = client.get("/v1/politicians/1/propositions").json()
    assert body["total"] == 1
    assert body["items"][0]["number"] == 10


def test_propositions_can_include_signed_ones(client):
    url = "/v1/politicians/1/propositions"
    assert client.get(url, params={"only_proposer": False}).json()["total"] == 2


def test_unknown_politician_returns_404(client):
    assert client.get("/v1/politicians/999/propositions").status_code == 404
