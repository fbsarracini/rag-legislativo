import httpx

from rag_legislativo.sources.chamber import BASE_URL, StatusRecord, fetch_deputies


def deputy(id: int, name: str, party: str) -> dict:
    return {
        "id": id,
        "nome": name,
        "siglaPartido": party,
        "siglaUf": "SP",
        "idLegislatura": 57,
    }


def test_fetch_deputies_follows_pagination():
    next_url = f"{BASE_URL}/deputados?idLegislatura=57&pagina=2"

    def fake_api(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("pagina") == "2":
            return httpx.Response(
                200, json={"dados": [deputy(2, "Bia", "MDB")], "links": []}
            )
        links = [{"rel": "next", "href": next_url}]
        return httpx.Response(
            200, json={"dados": [deputy(1, "Ana", "PT")], "links": links}
        )

    client = httpx.Client(transport=httpx.MockTransport(fake_api))
    records = list(fetch_deputies(client, legislature=57))

    assert [record.name for record in records] == ["Ana", "Bia"]
    assert records[0].source_id == 1
    assert records[0].state == "SP"


def test_status_uses_the_stage_when_there_is_no_situation():
    status = {"descricaoTramitacao": "Distribuição", "dataHora": "2026-12-16T11:26"}
    assert StatusRecord(**status, descricaoSituacao=None).label == "Distribuição"
    assert (
        StatusRecord(**status, descricaoSituacao="Aguardando Sanção").label
        == "Aguardando Sanção"
    )
