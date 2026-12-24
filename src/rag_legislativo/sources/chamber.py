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
    updated_at: datetime | None = Field(alias="dataHora")


class DetailsRecord(BaseModel):
    full_text_url: str | None = Field(alias="urlInteiroTeor")
    status: StatusRecord = Field(alias="statusProposicao")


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
