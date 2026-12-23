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


class PropositionPage(BaseModel):
    politician: PoliticianResponse
    total: int
    items: list[PropositionResponse]
