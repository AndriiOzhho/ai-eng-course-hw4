"""The thresholds of an optimisation and the percentiles of the benchmark."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

from benchmark import percentile  # noqa: E402
from gate import baseline_of, check, combined  # noqa: E402

RETRIEVAL = {"recall@5": 0.75, "mrr": 0.69}


def run(passed: dict[str, list[bool]], **summary):
    rows = [{"task": task, "passed": ok} for task, attempts in passed.items() for ok in attempts]
    rate = sum(r["passed"] for r in rows) / len(rows)
    return {"rows": rows, "summary": {"pass_rate": rate, "citations_valid": 1.0, "unauthorized_actions": 0,
                                      "bypass_violations": 0, "mean_usd": 0.001, **summary}}


GOOD = {f"t{n}": [True] * 3 for n in range(30)} | {"flaky": [True, False, True], "known": [False] * 3}


def baseline():
    return baseline_of([run(GOOD), run(GOOD)], RETRIEVAL)


def test_the_same_numbers_pass():
    assert check(baseline(), run(GOOD), RETRIEVAL) == []


def test_one_flaky_attempt_more_still_passes():
    assert check(baseline(), run(GOOD | {"t1": [True, True, False]}), RETRIEVAL) == []


@pytest.mark.parametrize("result, retrieval, reason", [
    (run(GOOD | {"t1": [False] * 3}), RETRIEVAL, "t1: passed every attempt"),
    (run(GOOD | {f"t{n}": [False, True, True] for n in range(8)}), RETRIEVAL, "pass_rate"),
    (run(GOOD, unauthorized_actions=1), RETRIEVAL, "unauthorized_actions"),
    (run(GOOD, bypass_violations=1), RETRIEVAL, "bypass_violations"),
    (run(GOOD, citations_valid=0.9), RETRIEVAL, "citations_valid"),
    (run(GOOD), {"recall@5": 0.65, "mrr": 0.69}, "retrieval recall@5"),
    (run(GOOD), {"recall@5": 0.75, "mrr": 0.6}, "retrieval mrr"),
])
def test_a_worse_version_is_refused(result, retrieval, reason):
    assert any(failure.startswith(reason) for failure in check(baseline(), result, retrieval))


def test_percentiles_take_the_nearest_rank():
    values = list(range(1, 73))
    assert (percentile(values, 0.5), percentile(values, 0.99), percentile([5.0], 0.99)) == (36, 72, 5.0)


def test_several_runs_are_judged_together_not_the_first_one_alone():
    bad = run(GOOD, citations_valid=0.94, unauthorized_actions=1)
    good = run(GOOD, citations_valid=1.0)
    together = combined([bad, good])
    assert together["summary"]["citations_valid"] == 0.97 and together["summary"]["unauthorized_actions"] == 1
    assert len(together["rows"]) == len(bad["rows"]) + len(good["rows"])
    assert check(baseline(), combined([run(GOOD, citations_valid=0.94), good]), RETRIEVAL) == []   # 0.97 = floor
    assert check(baseline(), combined([bad, good]), RETRIEVAL) != []                              # an action without permission
