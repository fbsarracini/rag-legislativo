from collections.abc import Iterator
from datetime import date, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field

BASE_URL = "https://dadosabertos.camara.leg.br/api/v2"
PROPOSITION_TYPES = "PL,PEC,PLP,PDL"


class DeputyRecord(BaseModel):
    source_id: int = Field(alias="id")
    name: str = Field(alias="nome")
    party: str | None = Field(alias="siglaPartido")
    state: str = Field(alias="siglaUf")
    legislature: int = Field(alias="idLegislatura")


class PropositionRecord(BaseModel):
    source_id: int = Field(alias="id")
    type: str = Field(alias="siglaTipo")
    number: int = Field(alias="numero")
    year: int = Field(alias="ano")
    summary: str | None = Field(alias="ementa")
    presented_at: datetime = Field(alias="dataApresentacao")


class AuthorRecord(BaseModel):
    uri: str | None
    name: str = Field(alias="nome")
    signature_order: int = Field(alias="ordemAssinatura")
    is_proposer: bool = Field(alias="proponente")

    @property
    def deputy_id(self) -> str | None:
        """Id of the deputy, or None when the author is a senator, committee, etc."""
        if self.uri and "/deputados/" in self.uri:
            return self.uri.rsplit("/", 1)[-1]
        return None


class StatusRecord(BaseModel):
    description: str | None = Field(alias="descricaoSituacao")
    stage: str | None = Field(alias="descricaoTramitacao", default=None)
    updated_at: datetime | None = Field(alias="dataHora")

    @property
    def label(self) -> str | None:
        """Between two situations, the Chamber only informs the last stage."""
        return self.description or self.stage


class DetailsRecord(BaseModel):
    full_text_url: str | None = Field(alias="urlInteiroTeor")
    status: StatusRecord = Field(alias="statusProposicao")


class HistoryRecord(BaseModel):
    party: str | None = Field(alias="siglaPartido")
    changed_at: datetime = Field(alias="dataHora")
    description: str | None = Field(alias="descricaoStatus")

    @property
    def has_real_date(self) -> bool:
        """The "start of the legislature" lines repeat one date for every legislature."""
        return not (self.description or "").startswith("Nome no início")


def create_client() -> httpx.Client:
    return httpx.Client(
        timeout=30, follow_redirects=True, headers={"Accept": "application/json"}
    )


def _fetch_pages(
    client: httpx.Client, path: str, params: dict[str, str | int]
) -> Iterator[dict[str, Any]]:
    """Yield the items of every page of an endpoint."""
    url: str | None = f"{BASE_URL}{path}"
    page_params: dict[str, str | int] | None = {**params, "itens": 100}

    while url:
        response = client.get(url, params=page_params)
        response.raise_for_status()
        payload = response.json()
        yield from payload["dados"]

        # The "next" link already carries all the parameters
        url = next(
            (link["href"] for link in payload["links"] if link["rel"] == "next"), None
        )
        page_params = None


def fetch_deputies(client: httpx.Client, legislature: int) -> Iterator[DeputyRecord]:
    """Yield every deputy record of a legislature."""
    params = {"idLegislatura": legislature, "ordem": "ASC", "ordenarPor": "nome"}
    for item in _fetch_pages(client, "/deputados", params):
        yield DeputyRecord.model_validate(item)


def fetch_propositions(
    client: httpx.Client, start: date, end: date
) -> Iterator[PropositionRecord]:
    """Yield the propositions presented between two dates, both included."""
    params = {
        "siglaTipo": PROPOSITION_TYPES,
        "dataApresentacaoInicio": start.isoformat(),
        "dataApresentacaoFim": end.isoformat(),
        "ordem": "ASC",
        "ordenarPor": "id",
    }
    for item in _fetch_pages(client, "/proposicoes", params):
        yield PropositionRecord.model_validate(item)


def fetch_authors(client: httpx.Client, proposition_id: str) -> list[AuthorRecord]:
    """Return everyone who signed a proposition."""
    response = client.get(f"{BASE_URL}/proposicoes/{proposition_id}/autores")
    response.raise_for_status()
    return [AuthorRecord.model_validate(item) for item in response.json()["dados"]]


def fetch_details(client: httpx.Client, proposition_id: str) -> DetailsRecord:
    """Return the current status and the full text link of a proposition."""
    response = client.get(f"{BASE_URL}/proposicoes/{proposition_id}")
    response.raise_for_status()
    return DetailsRecord.model_validate(response.json()["dados"])


def download_file(client: httpx.Client, url: str) -> bytes:
    """Download a file and return its content."""
    response = client.get(url, headers={"Accept": "*/*"})
    response.raise_for_status()
    return response.content


def fetch_history(client: httpx.Client, deputy_id: str) -> list[HistoryRecord]:
    """Return the status changes of a deputy, including the party changes."""
    response = client.get(f"{BASE_URL}/deputados/{deputy_id}/historico")
    response.raise_for_status()
    return [HistoryRecord.model_validate(item) for item in response.json()["dados"]]
