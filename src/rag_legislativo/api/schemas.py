from datetime import date

from pydantic import BaseModel, ConfigDict


class PoliticianResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str


class PropositionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    number: int
    year: int
    summary: str | None
    presented_on: date
    status: str | None
    status_date: date | None
    official_url: str
    full_text_url: str | None


class PropositionPage(BaseModel):
    politician: PoliticianResponse
    total: int
    items: list[PropositionResponse]
