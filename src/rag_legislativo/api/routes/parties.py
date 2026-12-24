from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from rag_legislativo.api.dependencies import SessionDep
from rag_legislativo.api.schemas import PartyPropositionPage
from rag_legislativo.services.queries import find_party, list_party_propositions

router = APIRouter(prefix="/v1/parties", tags=["parties"])


@router.get("/{acronym}/propositions", response_model=PartyPropositionPage)
def propositions(
    session: SessionDep,
    acronym: str,
    type: str | None = None,
    year: int | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """List the propositions of a party, using the party on the presentation date."""
    party = find_party(session, acronym)
    if party is None:
        raise HTTPException(status_code=404, detail="Party not found")

    total, items = list_party_propositions(session, party.id, type, year, limit, offset)
    return {"party": party, "total": total, "items": items}
