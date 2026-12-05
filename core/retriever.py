import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.schemas import PolicyChunk

POLICY_PATH = Path("data/airline_policy.json")
RRF_K = int(os.getenv("RRF_K", "60"))
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Sparse keyword retriever using BM25 scoring (Session 6)."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [_tokenize(doc) for doc in documents]
        self.doc_count = len(self.tokenized_docs)
        self.avg_dl = sum(len(d) for d in self.tokenized_docs) / max(self.doc_count, 1)
        self.term_freqs = [Counter(doc) for doc in self.tokenized_docs]

        df: Counter = Counter()
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log(((self.doc_count - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in df.items()
        }

    def rank(self, query: str) -> List[Tuple[int, float]]:
        q_tokens = _tokenize(query)
        scores: List[Tuple[int, float]] = []
        for idx, doc_tokens in enumerate(self.tokenized_docs):
            dl = len(doc_tokens)
            tf = self.term_freqs[idx]
            score = 0.0
            for token in q_tokens:
                if token not in tf:
                    continue
                freq = tf[token]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1.0)))
                score += self.idf.get(token, 0.0) * (freq * (self.k1 + 1.0) / denom)
            scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


class HybridPolicyRetriever:
    """
    Session 6 Hybrid Search:
    Combines Sparse BM25 + Dense Embeddings (SentenceTransformer when available,
    falling back to TF-IDF cosine on lightweight CPU laptops) via RRF (k=60).
    """

    def __init__(self, policy_path: Path = POLICY_PATH, rrf_k: int = RRF_K):
        self.rrf_k = rrf_k
        self.sections: List[Dict[str, str]] = json.loads(
            policy_path.read_text(encoding="utf-8")
        )
        self.corpus = [
            f"{s['section_id']} {s['title']} {s['content']}" for s in self.sections
        ]
        self.bm25 = BM25Index(self.corpus)

        self.dense_mode = "tfidf_fallback"
        self._embedder = None
        self._dense_embeddings = None
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(EMBEDDING_MODEL_ID)
            self._dense_embeddings = self._embedder.encode(
                self.corpus, normalize_embeddings=True
            )
            self.dense_mode = f"dense:{EMBEDDING_MODEL_ID}"
        except Exception:
            self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._tfidf_matrix = self._vectorizer.fit_transform(self.corpus)

    def _dense_rank(self, query: str) -> List[Tuple[int, float]]:
        if self._embedder is not None and self._dense_embeddings is not None:
            q_vec = self._embedder.encode([query], normalize_embeddings=True)[0]
            sims = np.dot(self._dense_embeddings, q_vec)
        else:
            q_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        ranked = [(idx, float(score)) for idx, score in enumerate(sims)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def retrieve(self, query: str, top_k: int = 2) -> List[PolicyChunk]:
        sparse_ranked = self.bm25.rank(query)
        dense_ranked = self._dense_rank(query)

        rrf_scores: Dict[int, float] = {}
        for rank_pos, (doc_idx, score) in enumerate(sparse_ranked, start=1):
            if score > 0:
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (self.rrf_k + rank_pos)
        for rank_pos, (doc_idx, score) in enumerate(dense_ranked, start=1):
            if score > 0.05:
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (self.rrf_k + rank_pos)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: List[PolicyChunk] = []
        for doc_idx, fused_score in fused:
            sec = self.sections[doc_idx]
            results.append(
                PolicyChunk(
                    section_id=sec["section_id"],
                    title=sec["title"],
                    content=sec["content"],
                    rrf_score=round(fused_score, 5),
                )
            )
        return results

    def answer_policy_question(self, query: str) -> Dict[str, Any]:
        chunks = self.retrieve(query, top_k=2)
        if not chunks:
            return {
                "answer": "I could not find a matching disruption policy rule. I can answer questions about cancellation fees, cabin upgrade charges, and sold-out alternatives.",
                "citations": [],
                "retriever_mode": f"bm25+{self.dense_mode}+rrf(k={self.rrf_k})",
            }
        top = chunks[0]
        return {
            "answer": f"{top.content} [{top.section_id}]",
            "citations": [c.section_id for c in chunks],
            "retriever_mode": f"bm25+{self.dense_mode}+rrf(k={self.rrf_k})",
        }