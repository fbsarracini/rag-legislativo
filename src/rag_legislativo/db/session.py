from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from rag_legislativo.config.settings import Settings


def create_session() -> Session:
    return Session(create_engine(Settings().postgres_url))
