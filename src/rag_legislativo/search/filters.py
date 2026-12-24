from dataclasses import dataclass
from datetime import date

from qdrant_client import models

from rag_legislativo.search.store import match


@dataclass(frozen=True)
class SearchFilters:
    politician_id: int | None = None
    party: str | None = None
    state: str | None = None
    type: str | None = None
    number: int | None = None
    year: int | None = None
    since: date | None = None
    until: date | None = None
    include_broadcast_licenses: bool = False

    def to_qdrant(self) -> models.Filter:
        """Translate the filters to the Qdrant format."""
        values = {
            "proposer_ids": self.politician_id,
            "proposer_parties": self.party,
            "proposer_states": self.state,
            "type": self.type,
            "number": self.number,
            "year": self.year,
        }
        must: list[models.Condition] = [
            match(field, value) for field, value in values.items() if value is not None
        ]
        if self.since or self.until:
            period = models.DatetimeRange(gte=self.since, lte=self.until)
            must.append(models.FieldCondition(key="presented_on", range=period))
        if not self.include_broadcast_licenses:
            must.append(match("is_broadcast_license", False))
        return models.Filter(must=must)
