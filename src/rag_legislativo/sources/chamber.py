from collections.abc import Iterator

import httpx
from pydantic import BaseModel, Field

BASE_URL = "https://dadosabertos.camara.leg.br/api/v2"


class DeputyRecord(BaseModel):
    source_id: int = Field(alias="id")
    name: str = Field(alias="nome")
    party: str | None = Field(alias="siglaPartido")
    state: str = Field(alias="siglaUf")
    legislature: int = Field(alias="idLegislatura")


def create_client() -> httpx.Client:
    return httpx.Client(timeout=30, headers={"Accept": "application/json"})


def fetch_deputies(client: httpx.Client, legislature: int) -> Iterator[DeputyRecord]:
    """Yield every deputy record of a legislature, following the pagination."""
    url: str | None = f"{BASE_URL}/deputados"
    params: dict[str, str | int] | None = {
        "idLegislatura": legislature,
        "ordem": "ASC",
        "ordenarPor": "nome",
        "itens": 100,
    }

    while url:
        response = client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()

        for item in payload["dados"]:
            yield DeputyRecord.model_validate(item)

        # The "next" link already carries all the parameters
        url = next(
            (link["href"] for link in payload["links"] if link["rel"] == "next"), None
        )
        params = None
