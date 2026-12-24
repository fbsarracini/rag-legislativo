import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import HDBSCAN

from rag_legislativo.indexing.paragraphs import (
    Paragraph,
    Section,
    drop_signatures,
    split_paragraphs,
)
from rag_legislativo.services.cleaning import is_broadcast_license, remove_noise

Embedder = Callable[[Sequence[str]], np.ndarray]
TokenCounter = Callable[[str], int]

ARTICLE = re.compile(r"[\"“]?Art\.\s*\d")


@dataclass(frozen=True)
class Chunk:
    text: str
    section: Section


def estimate_tokens(text: str) -> int:
    """Approximate the token count: about 4 characters per token in Portuguese."""
    return len(text) // 4 + 1


class SemanticChunker:
    def __init__(
        self,
        embed: Embedder,
        count_tokens: TokenCounter = estimate_tokens,
        min_cluster_size: int = 3,
        orphan_cluster_size: int = 2,
        max_tokens: int = 400,
        min_tokens: int = 60,
    ):
        self.embed = embed
        self.count_tokens = count_tokens
        self.min_cluster_size = min_cluster_size
        self.orphan_cluster_size = orphan_cluster_size
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens

    def chunk_proposition(
        self, type: str, summary: str | None, full_text: str | None
    ) -> list[Chunk]:
        """Split a proposition, or use only its summary when that is enough."""
        if not full_text or is_broadcast_license(type, summary):
            return [Chunk(summary, Section.BILL)] if summary else []
        paragraphs = split_paragraphs(remove_noise(full_text))
        return self.create_chunks(drop_signatures(paragraphs))

    def create_chunks(self, paragraphs: Sequence[Paragraph]) -> list[Chunk]:
        """Build the chunks, never mixing the bill with its rationale."""
        chunks: list[Chunk] = []
        for section in Section:
            texts = [
                piece
                for paragraph in paragraphs
                if paragraph.section == section
                for piece in self._split_long(paragraph.text)
            ]
            chunks.extend(
                Chunk(text, section) for text in self._chunk_section(texts, section)
            )
        return chunks

    def _chunk_section(self, texts: list[str], section: Section) -> list[str]:
        if not texts:
            return []
        if self._fits(texts):
            return ["\n".join(texts)]
        if section == Section.BILL:
            return self._chunk_by_article(texts)
        return self._chunk_by_meaning(texts)

    def _chunk_by_article(self, texts: list[str]) -> list[str]:
        """Keep the order of the law: a paragraph only makes sense under its article."""
        articles: list[list[str]] = []
        for text in texts:
            if not articles or ARTICLE.match(text):
                articles.append([])
            articles[-1].append(text)

        chunks: list[list[str]] = []
        for article in articles:
            if chunks and self._fits(chunks[-1] + article):
                chunks[-1].extend(article)
            else:
                chunks.extend(self._split_article(article))
        return ["\n".join(chunk) for chunk in chunks]

    def _split_article(self, article: list[str]) -> list[list[str]]:
        """Divide an article over the budget, repeating its first paragraph in each part."""
        opening = article[0]
        repeat = (
            ARTICLE.match(opening)
            and self.count_tokens(opening) <= self.max_tokens // 4
        )

        parts: list[list[str]] = [[]]
        for text in article:
            if parts[-1] and not self._fits([*parts[-1], text]):
                parts.append(
                    [opening] if repeat and self._fits([opening, text]) else []
                )
            parts[-1].append(text)
        return parts

    def _chunk_by_meaning(self, texts: list[str]) -> list[str]:
        """Group the paragraphs by subject: good for the rationale, which is plain prose."""
        packed = [
            chunk for group in self._group(texts) for chunk in self._pack(group, texts)
        ]
        # Back to the order of the document, by the first paragraph of each chunk
        packed.sort(key=lambda chunk: chunk[0])
        merged = self._merge_small(packed, texts)
        return ["\n".join(texts[index] for index in sorted(chunk)) for chunk in merged]

    def _group(self, texts: list[str]) -> list[list[int]]:
        """Group the paragraphs by meaning, giving the orphans a second chance."""
        vectors = np.asarray(self.embed(texts), dtype=float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)

        groups, orphans = self._cluster(
            vectors, list(range(len(texts))), self.min_cluster_size
        )
        more_groups, orphans = self._cluster(vectors, orphans, self.orphan_cluster_size)

        # Whoever is still alone stays with the neighbors that are also alone
        runs: list[list[int]] = []
        for index in orphans:
            if runs and runs[-1][-1] == index - 1:
                runs[-1].append(index)
            else:
                runs.append([index])
        return groups + more_groups + runs

    def _cluster(
        self, vectors: np.ndarray, indexes: list[int], min_size: int
    ) -> tuple[list[list[int]], list[int]]:
        """Run HDBSCAN and return the clusters and the orphans, as paragraph positions."""
        if len(indexes) <= min_size:
            return [], indexes

        labels = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(
            vectors[indexes]
        )
        clusters: defaultdict[int, list[int]] = defaultdict(list)
        for index, label in zip(indexes, labels, strict=True):
            clusters[int(label)].append(index)

        orphans = clusters.pop(-1, [])  # HDBSCAN marks the noise as -1
        return list(clusters.values()), orphans

    def _pack(self, group: list[int], texts: list[str]) -> list[list[int]]:
        """Divide a group into chunks that respect the token budget."""
        chunks: list[list[int]] = [[]]
        for index in group:
            if chunks[-1] and not self._fits([texts[i] for i in [*chunks[-1], index]]):
                chunks.append([])
            chunks[-1].append(index)
        return chunks

    def _merge_small(
        self, chunks: list[list[int]], texts: list[str]
    ) -> list[list[int]]:
        """Join very small chunks to the previous one: they say little alone."""
        merged: list[list[int]] = []
        for chunk in chunks:
            if merged:
                previous = [texts[index] for index in merged[-1]]
                current = [texts[index] for index in chunk]
                has_small = self._is_small(previous) or self._is_small(current)
                if has_small and self._fits(previous + current):
                    merged[-1].extend(chunk)
                    continue
            merged.append(list(chunk))
        return merged

    def _split_long(self, text: str) -> list[str]:
        """Split a paragraph over the budget by sentences, or by words when needed."""
        if self._fits([text]):
            return [text]

        sentences = re.split(r"(?<=[.;!?])\s+", text)
        units = sentences if len(sentences) > 1 else text.split()
        if len(units) == 1:
            return [text]

        pieces = [""]
        for unit in units:
            candidate = f"{pieces[-1]} {unit}".strip()
            if pieces[-1] and not self._fits([candidate]):
                pieces.append(unit)
            else:
                pieces[-1] = candidate
        return [part for piece in pieces for part in self._split_long(piece)]

    def _fits(self, texts: list[str]) -> bool:
        return self.count_tokens("\n".join(texts)) <= self.max_tokens

    def _is_small(self, texts: list[str]) -> bool:
        return self.count_tokens("\n".join(texts)) < self.min_tokens
