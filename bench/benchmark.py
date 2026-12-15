"""Latency and cost of the agent on the real model (paid).

    python bench/benchmark.py --tag before [--runs 3]

The agent is called as the API calls it, without HTTP and without the answer cache: every question costs a turn.
TTFT is the time to the first piece of the answer; when the answer is held back for the critic (or nothing is
streamed) it equals the end-to-end time. The first request of the process is measured apart (cold). The stages come
from the trace of every turn. The queries are in bench/queries.json; the results go to bench/results/.
"""

import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent import Agent  # noqa: E402

STAGES = ("model", "retrieval", "rerank", "tools", "guardrails")


def percentile(values: list[float], share: float) -> float:
    """Nearest rank: the value that `share` of the measurements do not exceed. With fewer than 100 measurements p99
    is the slowest one."""
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)]


async def measure(agent: Agent, question: str) -> dict:
    started = time.perf_counter()
    first = None

    async def on_event(name, data):
        nonlocal first
        if name == "token" and first is None:
            first = time.perf_counter() - started
        elif name == "reset":
            first = None            # that text was a remark before a tool call, not the answer

    trace = await agent.aturn("bench", question, on_event=on_event)
    total = time.perf_counter() - started
    return {"question": question, "ttft": first if first is not None else total, "total": total,
            "path": "live" if first is not None else "held", "stop": trace["stop"], "fallback": trace.get("fallback", False),
            "stages": trace["stages"], "model_calls": len(trace["steps"]),
            "tokens_in": trace["tokens_in"], "tokens_out": trace["tokens_out"], "usd": trace["usd"],
            "billed_usd": sum(step.get("billed_usd") or 0 for step in trace["steps"]),
            "cached_tokens": sum(step.get("cached_tokens") or 0 for step in trace["steps"])}


def summarize(rows: list[dict]) -> dict:
    def both(values):
        return {"p50": round(percentile(values, 0.5), 2), "p99": round(percentile(values, 0.99), 2),
                "mean": round(sum(values) / len(values), 2)}

    mean = lambda key: sum(r[key] for r in rows) / len(rows)  # noqa: E731
    paths = {p: [r for r in rows if r["path"] == p] for p in ("live", "held")}
    return {"requests": len(rows), "ttft": both([r["ttft"] for r in rows]), "total": both([r["total"] for r in rows]),
            "ttft_by_path": {p: {"requests": len(v), **both([r["ttft"] for r in v])} for p, v in paths.items() if v},
            "stages": {s: both([r["stages"].get(s, 0.0) for r in rows]) for s in STAGES},
            "tokens_in": round(mean("tokens_in")), "tokens_out": round(mean("tokens_out")),
            "cached_tokens": round(mean("cached_tokens")), "model_calls": round(mean("model_calls"), 2),
            "usd_per_1000": round(mean("usd") * 1000, 3), "billed_usd_per_1000": round(mean("billed_usd") * 1000, 3),
            "fallbacks": sum(r["fallback"] for r in rows),
            "not_answered": sum(r["stop"] != "answer" for r in rows)}


def report(result: dict) -> str:
    s, cold = result["summary"], result["cold"]
    lines = [f"# Benchmark: {result['tag']}", "",
             f"{result['at']}, {result['model']}, {s['requests']} requests ({result['queries']} queries x "
             f"{result['runs']} runs).", "",
             f"Start of the process: search models and index {result['prepare_s']} s. First request after it (cold): "
             f"TTFT {cold['ttft']:.2f} s, total {cold['total']:.2f} s.", "",
             "| seconds | p50 | p99 | mean |", "| --- | --- | --- | --- |"]
    rows = [("TTFT", s["ttft"]), ("end to end", s["total"]), *[(f"stage: {n}", v) for n, v in s["stages"].items()]]
    lines += [f"| {name} | {v['p50']} | {v['p99']} | {v['mean']} |" for name, v in rows]
    lines += ["", "| TTFT by path | requests | p50 | p99 |", "| --- | --- | --- | --- |"]
    names = {"live": "streamed as written", "held": "checked first, or no text to stream"}
    lines += [f"| {names[p]} | {v['requests']} | {v['p50']} | {v['p99']} |" for p, v in s["ttft_by_path"].items()]
    lines += ["", "| per request | value |", "| --- | --- |",
              f"| model calls | {s['model_calls']} |", f"| input tokens (of them cached) | {s['tokens_in']} "
              f"({s['cached_tokens']}) |", f"| output tokens | {s['tokens_out']} |",
              f"| **USD per 1000 requests, charged by the provider** | **{s['billed_usd_per_1000']}** |",
              f"| USD per 1000 requests, by the price list | {s['usd_per_1000']} |",
              f"| answered by the spare model | {s['fallbacks']} |", f"| not finished normally | {s['not_answered']} |", ""]
    return "\n".join(lines)


async def run(args) -> dict:
    queries = json.loads((ROOT / "bench" / "queries.json").read_text(encoding="utf-8"))
    agent = Agent.from_config()
    print(agent.info["endpoint"], f"| {len(queries)} queries x {args.runs} runs", flush=True)
    prepare_s = round(agent.prepare(), 1)
    cold = await measure(agent, queries[0])
    rows = []
    for number in range(args.runs):
        for question in queries:
            rows.append(await measure(agent, question))
        print(f"run {number + 1} of {args.runs} done", flush=True)
    return {"tag": args.tag, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": agent.info["model"],
            "runs": args.runs, "queries": len(queries), "prepare_s": prepare_s, "cold": cold,
            "summary": summarize(rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="name of the result files")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    folder = ROOT / "bench" / "results"
    folder.mkdir(exist_ok=True)
    (folder / f"{args.tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (folder / f"{args.tag}.md").write_text(report(result), encoding="utf-8")
    print(report(result))


if __name__ == "__main__":
    main()
