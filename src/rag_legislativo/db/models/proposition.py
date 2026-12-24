from datetime import date, datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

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
    status: Mapped[str | None]
    status_date: Mapped[date | None]
    full_text_url: Mapped[str | None]
    details_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    authors_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    @property
    def official_url(self) -> str:
        return (
            "https://www.camara.leg.br/proposicoesWeb/fichadetramitacao"
            f"?idProposicao={self.source_id}"
        )

    authorships: Mapped[list["Authorship"]] = relationship(
        back_populates="proposition", cascade="all, delete-orphan"
    )


class Authorship(Base):
    __tablename__ = "authorships"

    proposition_id: Mapped[int] = mapped_column(
        ForeignKey("propositions.id"), primary_key=True
    )
    politician_id: Mapped[int] = mapped_column(
        ForeignKey("politicians.id"), primary_key=True, index=True
    )
    signature_order: Mapped[int]
    is_proposer: Mapped[bool]

    proposition: Mapped[Proposition] = relationship(back_populates="authorships")
