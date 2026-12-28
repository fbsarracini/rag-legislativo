from fastapi import FastAPI
from pydantic import BaseModel

from rag_legislativo.api.routes import answer, parties, politicians

app = FastAPI(title="RAG Legislativo", version="0.1.0")

app.include_router(politicians.router)
app.include_router(parties.router)
app.include_router(answer.router)


class Health(BaseModel):
    status: str


@app.get("/health")
def health() -> Health:
    return Health(status="ok")
