"""Retrievers: BM25 (keyword), dense (meaning), hybrid via reciprocal rank fusion,
and an optional cross-encoder reranker. All of these stay FIXED in the loop;
only the query rewriter changes.

Dense backends
  "lsa": TF-IDF + truncated SVD vectors (no download needed; used in the
         offline run).
  "st":  sentence-transformers model, e.g. all-MiniLM-L6-v2 (needs Hugging Face).
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

_TOK = re.compile(r"[a-z0-9]+")
STOP = ENGLISH_STOP_WORDS


def tokenize(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in STOP and len(t) > 1]


def passage_text(p) -> str:
    return f"{p.title}. {p.text}"


class BM25:
    """BM25 as one sparse matrix, so a batch of queries is a single product."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.cv.fit_transform(texts).tocsr().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # vocab x docs

    def scores(self, queries: list[str]) -> np.ndarray:
        q = self.cv.transform(queries)
        q.data[:] = 1.0
        return np.asarray((q @ self.W).todense())


class LSADense:
    def __init__(self, texts: list[str], dim: int = 256, seed: int = 0):
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                     sublinear_tf=True, min_df=2)
        X = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(dim, random_state=seed)
        self.D = normalize(self.svd.fit_transform(X)).astype(np.float32)

    def encode(self, queries: list[str]) -> np.ndarray:
        return normalize(self.svd.transform(self.tfidf.transform(queries))).astype(np.float32)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self.encode(queries) @ self.D.T


class STDense:
    def __init__(self, texts: list[str], model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.D = self.m.encode(texts, batch_size=128, normalize_embeddings=True,
                               show_progress_bar=True).astype(np.float32)

    def scores(self, queries: list[str]) -> np.ndarray:
        q = self.m.encode(queries, batch_size=128, normalize_embeddings=True).astype(np.float32)
        return q @ self.D.T


def _topk(S: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first.

    Ties are broken by passage index (stable sort) so that runs are exactly
    reproducible. Doc2Dial contains sections with identical text in different
    documents, so exact score ties are common; the original
    argpartition-based version broke them arbitrarily.
    """
    k = min(k, S.shape[1])
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


class Retriever:
    """mode: 'dense' | 'bm25' | 'hybrid'."""

    def __init__(self, passages, dense: str = "lsa", st_model: str | None = None,
                 reranker: str | None = None, pool: int = 100, rrf_k: int = 60,
                 dense_weight: float = 1.0):
        self.passages = passages
        self.pids = np.array([p.pid for p in passages])
        texts = [passage_text(p) for p in passages]
        self.texts = texts
        self.bm25 = BM25(texts)
        self.dense = STDense(texts, st_model) if dense == "st" else LSADense(texts)
        self.pool, self.rrf_k, self.dense_weight = pool, rrf_k, dense_weight
        self.reranker = None
        if reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(reranker)

    def search(self, queries: list[str], mode: str = "hybrid", k: int = 10,
               batch: int = 512) -> list[list[str]]:
        out = []
        for s in range(0, len(queries), batch):
            qs = queries[s:s + batch]
            if mode == "bm25":
                ranked = _topk(self.bm25.scores(qs), self.pool)
            elif mode == "dense":
                ranked = _topk(self.dense.scores(qs), self.pool)
            else:
                a = _topk(self.bm25.scores(qs), self.pool)
                d = _topk(self.dense.scores(qs), self.pool)
                ranked = []
                for ra, rd in zip(a, d):
                    sc: dict[int, float] = {}
                    for r, i in enumerate(ra):
                        sc[i] = sc.get(i, 0) + 1 / (self.rrf_k + r + 1)
                    for r, i in enumerate(rd):
                        sc[i] = sc.get(i, 0) + self.dense_weight / (self.rrf_k + r + 1)
                    ranked.append(sorted(sc, key=sc.get, reverse=True)[:self.pool])
            for q, r in zip(qs, ranked):
                r = list(r)
                if self.reranker is not None:
                    cand = r[:30]
                    ce = self.reranker.predict([(q, self.texts[i]) for i in cand])
                    r = [cand[i] for i in np.argsort(-ce)] + r[30:]
                out.append(list(self.pids[r[:k]]))
        return out
