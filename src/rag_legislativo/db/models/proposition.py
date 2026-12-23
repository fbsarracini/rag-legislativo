from datetime import date, datetime

from sqlalchemy import DateTime, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from rag_legislativo.db.models.base import Base


class Proposition(Base):
    __tablename__ = "propositions"
    __table_args__ = (UniqueConstraint("house", "source_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    house: Mapped[str] = mapped_column(String(20))
    source_id: Mapped[str] = mapped_column(String(50))
    type: Mapped[str] = mapped_column(String(20))
    number: Mapped[int]
    year: Mapped[int]
    summary: Mapped[str | None]
    presented_on: Mapped[date] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
