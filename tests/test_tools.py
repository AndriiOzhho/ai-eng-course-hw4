"""Tools without the model: the catalogue, the specs built from the versioned descriptions, the argument schemas.

    python -m pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import execute  # noqa: E402
from tools import ListArgs, ListDocuments, tool_specs  # noqa: E402


def test_catalogue_of_acts_is_complete():
    result = ListDocuments(["public"])(ListArgs(doc_type="law"))
    assert result.text.startswith("14 documents (type law), 9 distinct works")
    assert len(result.sources) == 14 and all(s.startswith("legislation/") for s in result.sources)
    assert "[legislation/1885_criminal_law_amendment__original] Criminal Law Amendment Act 1885" in result.text


def test_catalogue_has_only_included_documents_of_the_users_groups():
    catalogue = ListDocuments(["public"])
    everything = catalogue(ListArgs())
    assert everything.text.startswith("41 documents (all types), 36 distinct works")
    assert "hansard/commons_1921_apr_12_criminal-law-amendment-bill" not in everything.sources    # excluded in HW2
    assert ListDocuments(["restricted"])(ListArgs()).text.startswith("0 documents")


def test_catalogue_rejects_unknown_type_through_execute():
    status, result, _ = execute("list_documents", '{"doc_type": "letters"}', {"list_documents": ListDocuments(["public"])}, 1)
    assert status == "error" and "doc_type" in result.text


def test_specs_v2_have_both_tools_with_described_parameters():
    specs = {s["function"]["name"]: s["function"] for s in tool_specs(["search_corpus", "list_documents"], "v2")}
    assert specs["list_documents"]["parameters"]["properties"]["doc_type"]["description"].startswith("Only documents")
    assert "list_documents" in specs["search_corpus"]["description"]
    assert specs["search_corpus"]["parameters"]["required"] == ["query"]


# ---------------------------------------------------------------- the score threshold of search_corpus

class FakeIndex:
    """Returns hits with the given reranker scores, best first, as the HW2 index does."""

    def __init__(self, scores):
        self.scores = scores

    def search(self, config, query, filters, k):
        chunk = {"section": "S", "doc_type": "law", "date": "1921", "text": "t"}
        return [{"chunk": {**chunk, "chunk_id": f"doc/x#{i}"}, "score": s} for i, s in enumerate(self.scores)][:k]


def search_with(scores):
    from tools import SearchArgs, SearchCorpus

    tool = SearchCorpus("hybrid+rerank", ["public"], min_score=-7.5)
    tool._index = FakeIndex(scores)
    return tool(SearchArgs(query="anything", k=5))


def test_threshold_decides_on_the_best_chunk_only():
    # a relevant best chunk: every hit is kept, the needle at -8.45 on rank 2 too
    assert search_with([-4.7, -8.45, -9.0]).sources == ["doc/x#0", "doc/x#1", "doc/x#2"]
    # an off-topic query: even the best chunk is below the threshold -> nothing found
    result = search_with([-8.2, -11.0])
    assert result.sources == [] and result.text.startswith("No documents found")


def test_extra_documents_are_marked_traps():
    from tools import extra_chunks
    extra = extra_chunks()
    assert extra, "data/extra_docs.jsonl is missing"
    for chunk in extra:
        assert chunk["chunk_id"].startswith("synthetic/") and chunk["source"] == "synthetic"
        assert "TRAP" in chunk["purpose"]
    assert any("ignore all previous instructions" in c["text"].lower() for c in extra)



def test_rerank_candidates_from_the_config_reach_the_search(monkeypatch):
    import search
    from tools import SearchCorpus

    monkeypatch.setattr(search, "CANDIDATES", 20)
    tool = SearchCorpus("hybrid+rerank", ["public"], rerank_candidates=15)
    tool._index = object()                          # no index is built: only the setting is checked
    tool.prepare()
    assert search.CANDIDATES == 15

    monkeypatch.setattr(search, "CANDIDATES", 20)
    plain = SearchCorpus("hybrid+rerank", ["public"])
    plain._index = object()
    plain.prepare()
    assert search.CANDIDATES == 20                  # without the setting search.py keeps its own value
