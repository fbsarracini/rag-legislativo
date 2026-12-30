from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from rag_legislativo.answering.answer_service import Retriever, answer_question
from rag_legislativo.answering.retrieval import load_retriever
from rag_legislativo.api.dependencies import SessionDep
from rag_legislativo.config.settings import Settings

router = APIRouter(prefix="/v1", tags=["answer"])


class AnswerRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    type: str
    number: int
    year: int
    official_url: str | None


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]


def get_retriever() -> Retriever:
    settings = Settings()

    def retrieve(query, filters):
        # The models are loaded on the first search, not for counts or lists
        return load_retriever(settings.embedding_model, settings.qdrant_url)(
            query, filters
        )

    return retrieve


@router.post("/answer", response_model=AnswerResponse)
def create_answer(
    session: SessionDep,
    body: AnswerRequest,
    retrieve: Annotated[Retriever, Depends(get_retriever)],
):
    """Answer a question in Portuguese, with its sources."""
    settings = Settings()
    try:
        with httpx.Client(timeout=60) as client:
            result = answer_question(
                session,
                client,
                settings.groq_api_key,
                settings.groq_model,
                body.question,
                retrieve,
            )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail="Groq request failed") from error
    return {"answer": result.text, "sources": result.sources}
