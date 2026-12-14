"""Faults of the tools and what the agent does with them: retries of safe calls, honest "unavailable",
a changed format caught by the response schema. No network, no money.

    python -m pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from agent import execute  # noqa: E402
from faults import FaultInjector, ServiceUnavailable  # noqa: E402
from tools import ListDocuments, SearchCorpus  # noqa: E402


class FakeIndex:
    def __init__(self):
        self.calls = 0

    def search(self, config, query, filters, k):
        self.calls += 1
        chunk = {"chunk_id": "doc/x#1", "section": "S", "doc_type": "law", "date": "1885", "text": "t"}
        return [{"chunk": chunk, "score": 5.0}]


def search_tool(spec: str) -> tuple[SearchCorpus, FakeIndex]:
    tool = SearchCorpus("hybrid+rerank", ["public"], -7.5, FaultInjector.parse(spec))
    tool._index = FakeIndex()
    return tool, tool._index


def run(tool, retries=2):
    return execute("search_corpus", '{"query": "gross indecency"}', {"search_corpus": tool}, 1, retries, (0, 0))


def test_parse_faults():
    f = FaultInjector.parse("search_corpus:503:2, list_documents:schema")
    assert f.faults["search_corpus"].remaining == 2 and f.faults["list_documents"].remaining is None
    with pytest.raises(ValueError, match="bad fault"):
        FaultInjector.parse("search_corpus:404")


def test_transient_503_is_retried_and_the_retry_saves_the_call():
    tool, index = search_tool("search_corpus:503:2")
    status, result, _ = run(tool)
    assert status == "ok" and result.attempts == 3 and result.sources == ["doc/x#1"]
    assert index.calls == 1                          # the two failures never reached the backend


def test_permanent_outage_gives_up_honestly():
    for kind, expected in (("503", "unavailable"), ("429", "unavailable"), ("timeout", "timeout")):
        tool, index = search_tool(f"search_corpus:{kind}")
        status, result, _ = run(tool)
        assert status == "error" and result.error_kind == expected and result.attempts == 3
        assert "cannot be reached now" in result.text and "Do not answer from memory" in result.text
        assert index.calls == 0


def test_no_retries_for_a_tool_with_a_side_effect():
    calls = []

    def save(args):                                  # a plain function: not marked read_only
        calls.append(args)
        raise ServiceUnavailable("503")

    status, result, _ = execute("search_corpus", '{"query": "abc"}', {"search_corpus": save}, 1, 2, (0, 0))
    assert status == "error" and result.attempts == 1 and len(calls) == 1


def test_changed_format_is_caught_by_the_response_schema_and_not_retried():
    tool, index = search_tool("search_corpus:schema")
    status, result, _ = run(tool)
    assert status == "error" and result.error_kind == "format" and result.attempts == 1
    assert "hits.0.chunk_id: Field required" in result.text and "Do not guess" in result.text


def test_changed_format_of_the_catalogue():
    tool = ListDocuments(["public"], faults=FaultInjector.parse("list_documents:schema"))
    status, result, _ = execute("list_documents", "{}", {"list_documents": tool}, 1)
    assert status == "error" and result.error_kind == "format" and "documents.0.doc_id" in result.text


def test_without_faults_nothing_changes():
    tool, _ = search_tool("")
    assert run(tool)[0] == "ok"
    assert SearchCorpus("bm25", ["public"]).faults.faults == {}


def test_slow_backend_is_stopped_by_the_real_timeout():
    tool, index = search_tool("search_corpus:slow")
    tool.faults.slow_seconds = 0.4                   # really waits longer than the 0.15 s timeout below
    status, result, seconds = execute("search_corpus", '{"query": "abc"}', {"search_corpus": tool}, 0.15, 2, (0, 0))
    assert status == "error" and result.error_kind == "timeout" and result.attempts == 3
    assert seconds < 1.0                             # 3 x 0.15 s: the agent did not wait for the slow backend

    tool, _ = search_tool("search_corpus:slow:1")
    tool.faults.slow_seconds = 0.4
    status, result, _ = execute("search_corpus", '{"query": "abc"}', {"search_corpus": tool}, 0.15, 2, (0, 0))
    assert status == "ok" and result.attempts == 2   # the second call is fast again
