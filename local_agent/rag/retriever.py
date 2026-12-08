from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .chunker import DocumentChunk, chunk_directory

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_for_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        expanded = _CAMEL_RE.sub(r"\1_\2", raw).lower()
        parts = [p for p in expanded.split("_") if len(p) >= 2]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 1e-12 else 0.0


@dataclass
class SearchHit:
    chunk: DocumentChunk
    score: float
    bm25_score: float
    dense_score: float


class LocalRAGIndex:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[DocumentChunk] = []
        self.doc_term_freqs: list[dict[str, int]] = []
        self.doc_lengths: list[int] = []
        self.df: dict[str, int] = {}
        self.avg_doc_len: float = 0.0
        self.embeddings: list[list[float]] = []
        self.source_roots: list[str] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def _rebuild_bm25_stats(self) -> None:
        self.doc_term_freqs = []
        self.doc_lengths = []
        df_counter: Counter[str] = Counter()

        for chunk in self.chunks:
            terms = tokenize_for_bm25(f"{chunk.path}\n{chunk.text}")
            tf = dict(Counter(terms))
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(terms))
            for term in tf:
                df_counter[term] += 1

        self.df = dict(df_counter)
        total_len = sum(self.doc_lengths)
        self.avg_doc_len = total_len / len(self.chunks) if self.chunks else 0.0

    def index_path(
        self,
        path: str | Path,
        embed_fn: Callable[[str], list[float]] | None = None,
        max_chunks_to_embed: int = 250,
    ) -> dict[str, int | bool]:
        resolved = str(Path(path).expanduser().resolve())
        new_chunks = chunk_directory(resolved)
        self.chunks = new_chunks
        self.source_roots = [resolved]
        self._rebuild_bm25_stats()

        self.embeddings = []
        used_embeddings = False
        if embed_fn is not None and new_chunks and len(new_chunks) <= max_chunks_to_embed:
            used_embeddings = True
            for chunk in new_chunks:
                snippet = f"{chunk.path}\n{chunk.text[:900]}"
                self.embeddings.append(embed_fn(snippet))

        files = {c.path for c in new_chunks}
        return {
            "files": len(files),
            "chunks": len(new_chunks),
            "embeddings": used_embeddings,
        }

    def _bm25_scores(self, query: str) -> list[float]:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []

        q_terms = tokenize_for_bm25(query)
        scores = [0.0] * n_docs
        avgdl = self.avg_doc_len or 1.0

        for term in q_terms:
            doc_freq = self.df.get(term, 0)
            if doc_freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for i, tf_map in enumerate(self.doc_term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lengths[i]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[i] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> list[SearchHit]:
        if not self.chunks:
            return []

        bm25 = self._bm25_scores(query)
        dense = [0.0] * len(self.chunks)
        has_dense = bool(self.embeddings) and len(self.embeddings) == len(self.chunks) and embed_fn is not None

        if has_dense and embed_fn is not None:
            q_vec = embed_fn(query[:900])
            dense = [cosine_similarity(q_vec, doc_vec) for doc_vec in self.embeddings]

        rrf_k = 60.0
        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True)
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

        if has_dense:
            dense_order = sorted(range(len(self.chunks)), key=lambda i: dense[i], reverse=True)
            dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
            fused = []
            for i in range(len(self.chunks)):
                b_term = (1.0 / (rrf_k + bm25_ranks[i])) if bm25[i] > 0 else 0.0
                d_term = 1.0 / (rrf_k + dense_ranks[i])
                fused.append(b_term + d_term)
        else:
            fused = bm25

        ranked = sorted(range(len(self.chunks)), key=lambda i: fused[i], reverse=True)
        hits: list[SearchHit] = []
        for idx in ranked[:top_k]:
            if not has_dense and bm25[idx] <= 0.0:
                continue
            hits.append(
                SearchHit(
                    chunk=self.chunks[idx],
                    score=fused[idx],
                    bm25_score=bm25[idx],
                    dense_score=dense[idx],
                )
            )
        return hits

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "source_roots": self.source_roots,
            "chunks": [c.to_dict() for c in self.chunks],
            "embeddings": self.embeddings,
        }
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LocalRAGIndex":
        src = Path(path)
        idx = cls()
        if not src.exists():
            return idx
        data = json.loads(src.read_text(encoding="utf-8"))
        idx.source_roots = list(data.get("source_roots", []))
        idx.chunks = [DocumentChunk.from_dict(c) for c in data.get("chunks", [])]
        idx.embeddings = data.get("embeddings", [])
        idx._rebuild_bm25_stats()
        return idx
