from datetime import date

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from rag_legislativo.db.models.base import Base


class Party(Base):
    __tablename__ = "parties"

    id: Mapped[int] = mapped_column(primary_key=True)
    acronym: Mapped[str] = mapped_column(String(20), unique=True)
    name: Mapped[str | None]


class PartyAffiliation(Base):
    __tablename__ = "party_affiliations"

    politician_id: Mapped[int] = mapped_column(
        ForeignKey("politicians.id"), primary_key=True
    )
    start_date: Mapped[date] = mapped_column(primary_key=True)
    party_id: Mapped[int] = mapped_column(ForeignKey("parties.id"), index=True)
