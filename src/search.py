"""Search over the chunks: vector (Qdrant), BM25, hybrid (RRF), reranking and filters by metadata.

    python main.py search "who could be punished for gross indecency between men"
    python main.py search "penalty for keeping a brothel" --config hybrid+rerank --k 5 --doc-type law --as-of 1921

Four configurations (the same question can be asked of each, to compare them later):
    vector          the embedding of the question against the embeddings of the chunks (cosine)
    bm25            the words of the question against the words of the chunks
    hybrid          the two lists above, merged by Reciprocal Rank Fusion
    hybrid+rerank   the best candidates of hybrid are read again by a cross-encoder, which sees question and chunk
                    together

Filters are applied INSIDE the search (a Qdrant filter, the same check for BM25), not after it: a filter after the
top-k would leave a few results or none.
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")      # Windows without symlinks: the warning is noise

try:                                    # the certificate store of Python is rejected on some computers (see README)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from fastembed import TextEmbedding
from py_rust_stemmers import SnowballStemmer      # a dependency of fastembed; the English Snowball (Porter 2) stemmer
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / ".models"                       # downloaded once, not in git
CACHE = ROOT / "output" / "embeddings_cache.npz"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"          # 384 dimensions, reads 512 tokens, English
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # cross-encoder, English, reads 512 tokens
K = 5                                           # how many results are returned
CANDIDATES = 20                                 # how many candidates every list gives to the fusion and to the reranker
RRF_K = 60                                      # the constant of Reciprocal Rank Fusion
CONFIGS = ["vector", "bm25", "hybrid", "hybrid+rerank"]
STEM_CONFIGS = ["bm25+stem", "hybrid+stem", "hybrid+stem+rerank"]      # the same with the words reduced to their stems (an experiment)

STOPWORDS = set("""a an the of to in on at by for with from and or but not no nor is are was were be been being
this that these those it its as if than then so such there their they them he she his her him who whom which what
when where how do does did have has had may might shall should will would can could""".split())


# ---------------------------------------------------------------- chunks and filters

def load_chunks(name: str = "chunks.jsonl") -> list[dict]:
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def effective_year(chunk: dict) -> int | None:
    """The year from which the text of an Act is in force ("1861-08-06" -> 1861); None for other documents."""
    value = chunk.get("effective") or ""
    return int(value[:4]) if value[:4].isdigit() else None


@dataclass
class Filters:
    doc_type: str | None = None          # law / debate / article / book / newspaper
    source: str | None = None            # legislation / hansard / tna / ...
    version: str | None = None           # original / enacted / latest (Acts)
    groups: tuple = ("public",)          # access groups the user belongs to
    as_of: int | None = None             # a year: Acts that came into force later are left out (other documents stay)


def passes(chunk: dict, f: Filters) -> bool:
    """The same check as the Qdrant filter, for the BM25 side."""
    if chunk["access"] not in f.groups:
        return False
    if f.doc_type and chunk["doc_type"] != f.doc_type:
        return False
    if f.source and chunk["source"] != f.source:
        return False
    if f.version and chunk["version"] != f.version:
        return False
    year = effective_year(chunk)
    return not (f.as_of is not None and chunk["doc_type"] == "law" and year is not None and year > f.as_of)


def qdrant_filter(f: Filters) -> models.Filter:
    must = [models.FieldCondition(key="access", match=models.MatchAny(any=list(f.groups)))]
    for key, value in (("doc_type", f.doc_type), ("source", f.source), ("version", f.version)):
        if value:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    must_not = []
    if f.as_of is not None:
        must_not.append(models.Filter(must=[
            models.FieldCondition(key="doc_type", match=models.MatchValue(value="law")),
            models.FieldCondition(key="effective_year", range=models.Range(gt=f.as_of))]))
    return models.Filter(must=must, must_not=must_not or None)


# ---------------------------------------------------------------- embeddings

def embed_text(chunk: dict) -> str:
    """What is embedded and re-read by the reranker: the heading "document > section" and the text of the chunk."""
    return f"{chunk['section']}\n{chunk['text']}"


_embedder = None


def embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(MODELS))
    return _embedder


def embed(texts: list[str]) -> list[np.ndarray]:
    """Embeddings of the texts. Computed once and kept in output/embeddings_cache.npz (key: model + text)."""
    keys = [hashlib.sha1((EMBED_MODEL + "\n" + t).encode("utf-8")).hexdigest() for t in texts]
    cache: dict[str, np.ndarray] = {}
    if CACHE.exists():
        stored = np.load(CACHE, allow_pickle=False)
        cache = dict(zip(stored["keys"].tolist(), stored["vectors"]))
    missing = [i for i, key in enumerate(keys) if key not in cache]
    if missing:
        print(f"embedding {len(missing)} of {len(texts)} texts ({EMBED_MODEL}) ...", flush=True)
        for i, vector in zip(missing, embedder().embed([texts[i] for i in missing])):
            cache[keys[i]] = np.asarray(vector, dtype=np.float32)
        CACHE.parent.mkdir(exist_ok=True)
        np.savez(CACHE, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
    return [cache[key] for key in keys]


def embed_query(query: str) -> list[float]:
    return [float(x) for x in next(iter(embedder().embed([query])))]


# ---------------------------------------------------------------- BM25

_stemmer = SnowballStemmer("english")


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    return _stemmer.stem_word(word)


def tokenize(text: str, stemming: bool = False) -> list[str]:
    """Lower-case words and numbers; no stop words (they would put the chunks full of "the" and "to" on top).
    With stemming a word is reduced to its stem ("prosecuting", "prosecutions" -> "prosecut")."""
    words = re.findall(r"[a-z0-9£]+", text.lower())
    words = [w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]
    return [stem(w) for w in words] if stemming else words


# ---------------------------------------------------------------- the index

class Index:
    """The chunks, their vectors in Qdrant (in memory) and the BM25 statistics."""

    def __init__(self, chunks: list[dict], name: str = "chunks") -> None:
        self.chunks = chunks
        self.collection = name
        texts = [embed_text(c) for c in chunks]
        vectors = embed(texts)

        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            self.collection, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = {key: chunk[key] for key in ("access", "doc_type", "source", "version")}
            year = effective_year(chunk)
            if year is not None:
                payload["effective_year"] = year
            points.append(models.PointStruct(id=i, vector=vector.tolist(), payload=payload))
        self.client.upsert(self.collection, points=points)

        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.bm25_stem = BM25Okapi([tokenize(t, stemming=True) for t in texts])
        self._reranker = None

    def _result(self, chunk: dict, score: float) -> dict:
        return {"chunk": chunk, "score": float(score)}

    def vector_search(self, query: str, f: Filters, k: int = K) -> list[dict]:
        hits = self.client.query_points(self.collection, query=embed_query(query), query_filter=qdrant_filter(f),
                                        limit=k).points
        return [self._result(self.chunks[hit.id], hit.score) for hit in hits]

    def bm25_search(self, query: str, f: Filters, k: int = K, stemming: bool = False) -> list[dict]:
        bm25 = self.bm25_stem if stemming else self.bm25
        scores = bm25.get_scores(tokenize(query, stemming))
        order = np.argsort(-scores)
        results = []
        for i in order:
            if scores[i] <= 0:                              # no common word with the question
                break
            if passes(self.chunks[i], f):
                results.append(self._result(self.chunks[i], scores[i]))
                if len(results) == k:
                    break
        return results

    def hybrid_search(self, query: str, f: Filters, k: int = K, stemming: bool = False) -> list[dict]:
        return rrf([self.vector_search(query, f, CANDIDATES), self.bm25_search(query, f, CANDIDATES, stemming)], k)

    def rerank(self, query: str, candidates: list[dict], k: int = K) -> list[dict]:
        if self._reranker is None:
            self._reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODELS))
        scores = list(self._reranker.rerank(query, [embed_text(c["chunk"]) for c in candidates]))
        ranked = sorted(zip(scores, candidates), key=lambda pair: -pair[0])
        return [self._result(c["chunk"], score) for score, c in ranked[:k]]

    def search(self, config: str, query: str, f: Filters | None = None, k: int = K) -> list[dict]:
        f = f or Filters()
        if config == "vector":
            return self.vector_search(query, f, k)
        if config == "bm25":
            return self.bm25_search(query, f, k)
        if config == "hybrid":
            return self.hybrid_search(query, f, k)
        if config == "hybrid+rerank":
            return self.rerank(query, self.hybrid_search(query, f, CANDIDATES), k)
        if config == "bm25+stem":
            return self.bm25_search(query, f, k, stemming=True)
        if config == "hybrid+stem":
            return self.hybrid_search(query, f, k, stemming=True)
        if config == "hybrid+stem+rerank":
            return self.rerank(query, self.hybrid_search(query, f, CANDIDATES, stemming=True), k)
        raise ValueError(f"unknown configuration {config!r}, choose from {CONFIGS + STEM_CONFIGS}")


def rrf(rankings: list[list[dict]], k: int = K) -> list[dict]:
    """Reciprocal Rank Fusion: a chunk gets 1 / (RRF_K + rank) from every list that holds it; the scores are added."""
    scores: dict[str, float] = {}
    chunks: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            cid = item["chunk"]["chunk_id"]
            chunks[cid] = item["chunk"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (RRF_K + rank)
    best = sorted(scores, key=lambda cid: -scores[cid])[:k]
    return [{"chunk": chunks[cid], "score": scores[cid]} for cid in best]


# ---------------------------------------------------------------- command line

def show(results: list[dict], elapsed_ms: float) -> None:
    for rank, item in enumerate(results, start=1):
        c = item["chunk"]
        snippet = re.sub(r"\s+", " ", c["text"])[:170]
        print(f"{rank}. [{item['score']:.3f}] {c['chunk_id']}  ({c['doc_type']}, {c['version'] or '-'}, {c['date']})")
        print(f"   {c['section']}")
        print(f"   {snippet}")
    print(f"\n{len(results)} results, {elapsed_ms:.0f} ms")


def run(args) -> int:
    chunks = load_chunks("chunks_fixed.jsonl" if args.fixed else "chunks.jsonl")
    print(f"embeddings: {EMBED_MODEL} | reranker: {RERANK_MODEL} | {len(chunks)} chunks "
          f"({'fixed window' if args.fixed else 'structural'})")
    index = Index(chunks)
    f = Filters(doc_type=args.doc_type, source=args.source, version=args.version, as_of=args.as_of,
                groups=tuple(args.group))
    started = time.perf_counter()
    results = index.search(args.config, args.query, f, args.k)
    show(results, (time.perf_counter() - started) * 1000)
    return 0
