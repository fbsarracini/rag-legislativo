import json
from collections.abc import Callable, Sequence
from hashlib import sha256

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from rag_legislativo.db.models import Mandate, Party, Proposition
from rag_legislativo.indexing.chunking import Embedder, SemanticChunker
from rag_legislativo.search.store import COLLECTION_NAME, ChunkStore
from rag_legislativo.services.cleaning import is_broadcast_license

# Change this number when the cleaning, the chunking or the header changes
INDEX_VERSION = 2

TokenEmbedder = Callable[[Sequence[str]], list[np.ndarray]]


class Indexer:
    """Turn propositions of Postgres into searchable chunks in Qdrant."""

    def __init__(
        self,
        session: Session,
        chunker: SemanticChunker,
        embed: Embedder,
        embed_tokens: TokenEmbedder,
        store: ChunkStore,
    ):
        self.session = session
        self.chunker = chunker
        self.embed = embed
        self.embed_tokens = embed_tokens
        self.store = store
        self.parties = dict(session.execute(select(Party.id, Party.acronym)).all())
        # When there are many mandates, the most recent one wins
        states = select(Mandate.politician_id, Mandate.state).order_by(
            Mandate.legislature
        )
        self.states = dict(session.execute(states).all())

    def pending(self, reindex: bool = False) -> list[Proposition]:
        """Return the propositions that are new or changed since they were indexed."""
        query = (
            select(Proposition)
            .where(
                Proposition.details_fetched_at.is_not(None),
                Proposition.authors_fetched_at.is_not(None),
            )
            .options(selectinload(Proposition.authorships))
            .order_by(Proposition.id)
        )
        propositions = list(self.session.scalars(query))
        if reindex:
            return propositions
        return [
            item
            for item in propositions
            if item.index_fingerprint != self.fingerprint(item)
        ]

    def metadata(self, proposition: Proposition) -> dict:
        """Build the fields that are the same in every chunk of a proposition."""
        signers = proposition.authorships
        proposers = [authorship for authorship in signers if authorship.is_proposer]
        parties = {self.parties.get(author.party_id) for author in proposers}
        states = {self.states.get(author.politician_id) for author in proposers}
        return {
            "proposition_id": proposition.id,
            "house": proposition.house,
            "type": proposition.type,
            "number": proposition.number,
            "year": proposition.year,
            "presented_on": proposition.presented_on.isoformat(),
            "proposer_ids": sorted(author.politician_id for author in proposers),
            "signer_ids": sorted(author.politician_id for author in signers),
            "proposer_parties": sorted(parties - {None}),
            "proposer_states": sorted(states - {None}),
            "is_broadcast_license": is_broadcast_license(
                proposition.type, proposition.summary
            ),
        }

    def fingerprint(self, proposition: Proposition) -> str:
        """Summarize everything that goes to the index, to know when it changed."""
        content = [
            COLLECTION_NAME,
            INDEX_VERSION,
            self.metadata(proposition),
            proposition.summary,
            proposition.text_hash,
        ]
        return sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    def index(self, proposition: Proposition) -> int:
        """Write a proposition to Qdrant and return the number of chunks."""
        chunks = self.chunker.chunk_proposition(
            proposition.type, proposition.summary, proposition.full_text
        )
        metadata = self.metadata(proposition)
        payloads = [
            {
                **metadata,
                "section": chunk.section,
                "position": position,
                "text": chunk.text,
            }
            for position, chunk in enumerate(chunks)
        ]

        # The header tells the model which proposition the chunk belongs to
        title = f"{proposition.type} {proposition.number}/{proposition.year}"
        header = f"{title}: {proposition.summary or ''}"
        texts = [
            header if chunk.text == proposition.summary else f"{header}\n\n{chunk.text}"
            for chunk in chunks
        ]

        dense = self.embed(texts).tolist() if texts else []
        # Four decimal places are enough to compare, and make the request 3 times smaller
        colbert = [
            np.round(matrix.astype(np.float64), 4).tolist()
            for matrix in self.embed_tokens(texts)
        ]
        self.store.replace(proposition.id, payloads, texts, dense, colbert)
        proposition.index_fingerprint = self.fingerprint(proposition)
        return len(chunks)
