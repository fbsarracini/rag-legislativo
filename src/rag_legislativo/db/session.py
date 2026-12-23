from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from rag_legislativo.config.settings import Settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(Settings().postgres_url)


def create_session() -> Session:
    return Session(get_engine())
