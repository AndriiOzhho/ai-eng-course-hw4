"""Trace, metrics and the alert. No network, no real model."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import httpx  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402

import api  # noqa: E402
from agent import stage_seconds  # noqa: E402
from alerts import ModelFailureAlert  # noqa: E402
from llm import LLMClient, LLMConfig  # noqa: E402
from test_agent import reply, search_call  # noqa: E402
from test_api import KEY, clean, client_for, scripted  # noqa: E402,F401  (clean: keys, fake Redis, new counters)
from tools import SearchArgs, SearchCorpus, ToolResult  # noqa: E402

QUESTION = {"question": "What did section 11 say?"}


def number(client, line_start: str) -> float:
    """The value of one line of /metrics; 0 if the line is not there."""
    page = client.get("/metrics", headers=KEY).text
    return next((float(line.rsplit(" ", 1)[1]) for line in page.splitlines() if line.startswith(line_start)), 0.0)


def timed_search(args):
    return ToolResult("[law/a#1] text", ["law/a#1"], stages={"retrieval": 0.2, "rerank": 0.7})


# ---------------------------------------------------------------- the trace

def test_one_trace_id_for_the_request_the_trace_and_the_header(monkeypatch):
    traces = []
    monkeypatch.setattr(api, "save_trace", traces.append)
    client = client_for(scripted([reply("Hello")]))
    response = client.post("/ask", json=QUESTION, headers=KEY)
    assert response.headers["X-Trace-Id"] == response.json()["trace_id"] == traces[0]["trace_id"]
    assert client.post("/ask", json=QUESTION).headers["X-Trace-Id"]             # a refused request has one too


def test_the_trace_says_where_the_time_went(monkeypatch):
    traces = []
    monkeypatch.setattr(api, "save_trace", traces.append)
    agent = scripted([reply(calls=[search_call()]), reply("Answer [law/a#1].")], tools={"search_corpus": timed_search})
    client_for(agent).post("/ask", json=QUESTION, headers=KEY)
    stages = traces[0]["stages"]
    assert (stages["retrieval"], stages["rerank"]) == (0.2, 0.7) and stages["tools"] == 0.0
    assert traces[0]["steps"][0]["tool_calls"][0]["stages"] == {"retrieval": 0.2, "rerank": 0.7}


def test_the_time_of_other_tools_is_counted_apart_from_the_search():
    trace = {"steps": [{"seconds": 1.0, "tool_calls": [{"seconds": 1.0, "stages": {"retrieval": 0.3, "rerank": 0.6}},
                                                      {"seconds": 0.5}]}, {"seconds": 2.0, "tool_calls": []}]}
    assert stage_seconds(trace) == {"model": 3.0, "retrieval": 0.3, "rerank": 0.6, "tools": 0.6}


def test_the_search_measures_the_reranker_apart():
    class Index:
        def rerank(self, query, candidates, k):
            return candidates

        def search(self, config, query, filters, k):
            chunk = {"chunk_id": "law/a#1", "section": "s", "doc_type": "law", "date": "1885", "text": "t"}
            return self.rerank(query, [{"chunk": chunk, "score": 1.0}], k)

    tool = SearchCorpus("hybrid+rerank", ["public"])
    tool._search, tool._index = type("S", (), {"Filters": lambda **kwargs: None}), Index()
    tool._time_the_reranker()
    result = tool(SearchArgs(query="act"))
    assert set(result.stages) == {"retrieval", "rerank"} and all(v >= 0 for v in result.stages.values())


# ---------------------------------------------------------------- the metrics

def test_metrics_need_a_key():
    assert client_for(scripted([])).get("/metrics").status_code == 401


def test_the_four_signals_are_counted():
    api.app.dependency_overrides[api.get_settings] = lambda: api.ApiSettings(requests_per_minute=3)
    agent = scripted([reply(calls=[search_call()]), reply("The documents do not contain it.", tokens_in=700)],
                     tools={"search_corpus": timed_search})
    client = client_for(agent)
    codes = [client.post("/ask", json=QUESTION, headers=KEY).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    # traffic
    assert number(client, 'agent_requests_total{endpoint="/ask",status="200"}') == 3
    assert number(client, 'agent_cache_total{result="miss"}') == 1
    assert number(client, 'agent_cache_total{result="hit"}') == 2
    assert number(client, 'agent_tokens_total{direction="in"}') == 1200
    assert number(client, "agent_cost_usd_total") > 0
    # latency
    assert number(client, 'agent_request_seconds_count{endpoint="/ask"}') == 4
    assert number(client, 'agent_stage_seconds_sum{stage="rerank"}') == pytest.approx(0.7)
    # errors
    assert number(client, 'agent_requests_total{endpoint="/ask",status="429"}') == 1
    assert number(client, "agent_unknown_answers_total") == 1
    assert number(client, 'agent_turns_total{stop="answer"}') == 1
    # saturation
    assert number(client, 'agent_refused_total{reason="rate_limit"}') == 1
    assert 0 < number(client, 'agent_budget_used_ratio{user="researcher"}') < 0.01
    assert number(client, "agent_requests_in_progress") == 1              # this very request for /metrics
    assert number(client, "agent_jobs_unfinished") == 0


def test_a_failed_tool_call_is_an_error_in_the_metrics():
    def broken(args):
        raise ValueError("down")

    client = client_for(scripted([reply(calls=[search_call()]), reply("Sorry.")], tools={"search_corpus": broken}))
    client.post("/ask", json=QUESTION, headers=KEY)
    assert number(client, 'agent_tool_errors_total{kind="failed"}') == 1


def test_paths_with_an_id_share_one_label():
    client = client_for(scripted([]))
    client.get("/jobs/abc", headers=KEY)
    client.get("/jobs/def", headers=KEY)
    client.get("/nothing-here", headers=KEY)
    assert number(client, 'agent_requests_total{endpoint="/jobs/{job_id}",status="404"}') == 2
    assert number(client, 'agent_requests_total{endpoint="unmatched",status="404"}') == 1


# ---------------------------------------------------------------- the alert

def make_alert(tmp_path, now):
    return ModelFailureAlert(tmp_path / "alerts.jsonl", window_s=60, min_calls=5, ratio=0.2, clock=lambda: now[0])


def test_the_alert_fires_once_and_resolves_once(tmp_path):
    now = [0.0]
    alert = make_alert(tmp_path, now)
    assert [alert.record(False) for _ in range(4)] == [None] * 4            # too few calls to judge
    assert [alert.record(False), alert.record(False)] == ["firing", None]   # one notification, not one per failure
    now[0] = 61                                                             # the failures left the window
    assert [alert.record(True) for _ in range(3)] == ["resolved", None, None]
    states = [json.loads(line)["state"] for line in (tmp_path / "alerts.jsonl").read_text().splitlines()]
    assert states == ["firing", "resolved"]


def test_one_failure_among_many_replies_stays_quiet(tmp_path):
    alert = make_alert(tmp_path, [0.0])
    assert [alert.record(ok) for ok in [True] * 9 + [False]] == [None] * 10
    assert not (tmp_path / "alerts.jsonl").exists()


def test_a_provider_that_is_down_raises_the_alert(tmp_path, monkeypatch):
    class Completions:
        async def create(self, **request):
            response = httpx.Response(503, request=httpx.Request("POST", "http://provider"))
            raise openai.InternalServerError("unavailable", response=response, body=None)

    model = LLMClient(LLMConfig(model="m", base_url="http://provider", max_retries=0))
    model._client = type("Stub", (), {"chat": type("Chat", (), {"completions": Completions()})})
    monkeypatch.setattr(api.app.state, "alert", ModelFailureAlert(tmp_path / "alerts.jsonl"))
    model.on_attempt = api.watch_model(api.app)                             # what the lifespan does
    agent = scripted([])
    agent.llm = model
    client = client_for(agent)

    codes = [client.post("/ask", json={"question": f"question {n}"}, headers=KEY).status_code for n in range(6)]
    assert 500 not in codes
    record = json.loads((tmp_path / "alerts.jsonl").read_text())            # exactly one record
    assert (record["state"], record["calls"], record["failed"]) == ("firing", 5, 5) and record["action"]
    assert number(client, 'agent_llm_failures_total{kind="server_5xx"}') == 6
    assert number(client, 'agent_turns_total{stop="llm_error"}') == 6
