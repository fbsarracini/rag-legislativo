from datetime import date, datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from rag_legislativo.db.models.base import Base


class Politician(Base):
    __tablename__ = "politicians"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    normalized_name: Mapped[str] = mapped_column(index=True)
    birth_date: Mapped[date | None]
    history_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    mandates: Mapped[list["Mandate"]] = relationship(back_populates="politician")


class Mandate(Base):
    __tablename__ = "mandates"
    __table_args__ = (UniqueConstraint("house", "source_id", "legislature"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    politician_id: Mapped[int] = mapped_column(ForeignKey("politicians.id"), index=True)
    house: Mapped[str] = mapped_column(String(20))
    source_id: Mapped[str] = mapped_column(String(50))
    state: Mapped[str] = mapped_column(String(2))
    legislature: Mapped[int]

    politician: Mapped[Politician] = relationship(back_populates="mandates")
