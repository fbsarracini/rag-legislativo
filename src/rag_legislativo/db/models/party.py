from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

from rag_legislativo.db.models.base import Base


class Party(Base):
    __tablename__ = "parties"

    id: Mapped[int] = mapped_column(primary_key=True)
    acronym: Mapped[str] = mapped_column(String(20), unique=True)
    name: Mapped[str | None]
