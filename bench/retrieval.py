"""Retrieval quality of the agent's search on the questions of HW2 (free: no model, no key).

    python bench/retrieval.py [--candidates 10] [--save bench/results/retrieval.json]

recall@5: share of questions for which every needed fact is among the first 5 chunks. MRR: mean of 1 / rank of the
first right chunk (10 results are read). The Ukrainian question is left out, as in HW2: the models are English.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import search as S  # noqa: E402
from llm import load_config  # noqa: E402
from tools import extra_chunks  # noqa: E402

TOP, PASSES = 10, 3


def measure(candidates: int) -> dict:
    S.CANDIDATES = candidates
    index = S.Index(S.load_chunks("chunks.jsonl") + extra_chunks())     # what the agent searches
    questions = json.loads((ROOT / "bench" / "retrieval_questions.json").read_text(encoding="utf-8"))["questions"]
    questions = [q for q in questions if not re.search("[а-яіїєґ]", q["question"], re.IGNORECASE)]
    filters = S.Filters(groups=("public",))
    index.search("hybrid+rerank", "warm up", filters)
    recall, reciprocal = [], []
    for q in questions:
        results = [r["chunk"]["chunk_id"] for r in index.search("hybrid+rerank", q["question"], filters, TOP)]
        ranks = [next((i for i, cid in enumerate(results, 1) if cid in group["chunks"]), None) for group in q["groups"]]
        recall.append(all(r is not None and r <= 5 for r in ranks))
        found = [r for r in ranks if r is not None]
        reciprocal.append(1 / min(found) if found else 0)
    times = []
    for _ in range(PASSES):
        started = time.perf_counter()
        for q in questions:
            index.search("hybrid+rerank", q["question"], filters)
        times.append((time.perf_counter() - started) / len(questions))
    return {"candidates": candidates, "questions": len(questions), "recall@5": round(sum(recall) / len(recall), 3),
            "mrr": round(sum(reciprocal) / len(reciprocal), 3), "seconds_per_query": round(sorted(times)[1], 3)}


def main() -> None:
    configured = load_config()["search"].get("rerank_candidates", 20)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=int, default=configured, help="how many chunks the reranker reads")
    parser.add_argument("--save", help="write the numbers to this file")
    args = parser.parse_args()
    result = measure(args.candidates)
    print(json.dumps(result))
    if args.save:
        Path(args.save).parent.mkdir(exist_ok=True)
        Path(args.save).write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
