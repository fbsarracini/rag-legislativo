from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from rag_legislativo.db.session import create_session


def get_session() -> Iterator[Session]:
    with create_session() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
