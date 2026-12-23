from fastapi import FastAPI
from pydantic import BaseModel

from rag_legislativo.api.routes import politicians

app = FastAPI(title="RAG Legislativo", version="0.1.0")

app.include_router(politicians.router)


class Health(BaseModel):
    status: str


@app.get("/health")
def health() -> Health:
    return Health(status="ok")
