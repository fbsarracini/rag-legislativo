from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from rag_legislativo.api.dependencies import SessionDep
from rag_legislativo.api.schemas import PoliticianResponse, PropositionPage
from rag_legislativo.db.models import Politician
from rag_legislativo.services.queries import (
    list_politician_propositions,
    search_politicians,
)

router = APIRouter(prefix="/v1/politicians", tags=["politicians"])


@router.get("", response_model=list[PoliticianResponse])
def search(session: SessionDep, name: Annotated[str, Query(min_length=2)]):
    """Search politicians by name, ignoring case and accents."""
    return search_politicians(session, name)


@router.get("/{politician_id}/propositions", response_model=PropositionPage)
def propositions(
    session: SessionDep,
    politician_id: int,
    type: str | None = None,
    year: int | None = None,
    only_proposer: bool = True,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """List the propositions of a politician, newest first."""
    politician = session.get(Politician, politician_id)
    if politician is None:
        raise HTTPException(status_code=404, detail="Politician not found")

    total, items = list_politician_propositions(
        session, politician_id, type, year, only_proposer, limit, offset
    )
    return {"politician": politician, "total": total, "items": items}
