"""The agent loop with a scripted fake model and fake tools: no network, no money, every branch deterministic.

    python -m pytest tests/
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from agent import Agent, Limits, Session, execute  # noqa: E402
from llm import Reply, ToolCall  # noqa: E402
from tools import SearchArgs, ToolResult  # noqa: E402


@dataclass(frozen=True)
class FakeConfig:
    max_tokens: int = 1200
    price_in_per_1m: float = 0.15
    price_out_per_1m: float = 0.60


class FakeLLM:
    """Returns the scripted replies one by one and remembers what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.config = FakeConfig()
        self.calls = []

    async def chat(self, messages, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})     # a copy: the agent appends later
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def search_call(query="gross indecency 1885", call_id="c1", **extra):
    return ToolCall(id=call_id, name="search_corpus", arguments=json.dumps({"query": query, **extra}))


def reply(text="", calls=(), tokens_in=500, tokens_out=50, finish="stop"):
    return Reply(content=text, tool_calls=list(calls), finish_reason=finish, input_tokens=tokens_in,
                 output_tokens=tokens_out, cost_usd=(tokens_in * 0.15 + tokens_out * 0.6) / 1e6)


def fake_search(args: SearchArgs) -> ToolResult:
    return ToolResult(f"[law/a#1] Act > s. 11 (law, 1885): text about {args.query}", ["law/a#1"])


def make_agent(replies, tools=None, limits=Limits()):
    return Agent(llm=FakeLLM(replies), system="SYSTEM", partial_prompt="LIMIT {reason}: answer now, partial.",
                 critic_prompt="CHECK {cited} only; also {other_years}: {others}",
                 specs=[{"type": "function", "function": {"name": "search_corpus"}}],
                 tools=tools or {"search_corpus": fake_search}, limits=limits)


# ---------------------------------------------------------------- execute: every failure becomes text

def test_execute_ok():
    status, result, _ = execute("search_corpus", '{"query": "gross indecency"}', {"search_corpus": fake_search}, 1)
    assert status == "ok" and result.sources == ["law/a#1"]


@pytest.mark.parametrize("name, raw, expected", [
    ("no_such_tool", "{}", "unknown tool"),
    ("search_corpus", "{not json", "not valid JSON"),
    ("search_corpus", '{"q": "x"}', "query: Field required"),
    ("search_corpus", '{"query": "закон 1885"}', "English keywords"),
    ("search_corpus", '{"query": "ok", "k": 50}', "k: Input should be less than or equal to 8"),
])
def test_execute_errors_are_text(name, raw, expected):
    status, result, _ = execute(name, raw, {"search_corpus": fake_search}, 1)
    assert status == "error" and result.text.startswith("ERROR:") and expected in result.text


def test_execute_tool_exception_and_timeout():
    def broken(args):
        raise RuntimeError("index is gone")

    def slow(args):
        time.sleep(2)

    status, result, _ = execute("search_corpus", '{"query": "abc"}', {"search_corpus": broken}, 1)
    assert status == "error" and "RuntimeError: index is gone" in result.text
    status, result, _ = execute("search_corpus", '{"query": "abc"}', {"search_corpus": slow}, 0.2)
    assert status == "error" and result.error_kind == "timeout" and "unavailable" in result.text


# ---------------------------------------------------------------- the loop

def test_answer_after_one_search():
    agent = make_agent([reply(calls=[search_call()]), reply("Section 11 [law/a#1].")])
    trace = agent.turn("u", "What did section 11 say?")
    assert trace["stop"] == "answer" and not trace["partial"]
    assert trace["answer"] == "Section 11 [law/a#1]." and trace["sources"] == ["law/a#1"]
    assert len(trace["steps"]) == 2 and trace["steps"][0]["tool_calls"][0]["status"] == "ok"
    tool_message = agent.llm.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "c1"


def test_no_tool_for_greeting():
    trace = make_agent([reply("Hello!")]).turn("u", "Hi")
    assert trace["stop"] == "answer" and trace["steps"][0]["tool_calls"] == []


def test_bad_arguments_reach_the_model_and_it_retries():
    agent = make_agent([reply(calls=[search_call("закон 1885")]), reply(calls=[search_call("1885 Act", "c2")]),
                        reply("Done [law/a#1].")])
    trace = agent.turn("u", "Що казав закон 1885 року?")
    first = trace["steps"][0]["tool_calls"][0]
    assert first["status"] == "error" and "English keywords" in first["result"]
    assert trace["steps"][1]["tool_calls"][0]["status"] == "ok" and trace["stop"] == "answer"


def test_same_call_repeated_is_refused():
    same = [reply(calls=[search_call(call_id=f"c{i}")]) for i in range(3)]
    trace = make_agent(same + [reply("ok")]).turn("u", "q")
    statuses = [s["tool_calls"][0]["status"] for s in trace["steps"][:3]]
    assert statuses == ["ok", "ok", "error"] and "already called 2 times" in trace["steps"][2]["tool_calls"][0]["result"]


def test_step_limit_gives_partial_answer_from_final_call():
    endless = [reply(calls=[search_call(f"topic {i}", f"c{i}")]) for i in range(10)]
    agent = make_agent(endless[:3] + [reply("PARTIAL: only 3 searches [law/a#1].")], limits=Limits(max_steps=4))
    trace = agent.turn("u", "check all documents")
    assert trace["stop"] == "max_steps" and trace["partial"]
    assert trace["answer"].startswith("PARTIAL") and len(trace["steps"]) == 4
    assert trace["steps"][-1]["kind"] == "partial_summary"
    final_call = agent.llm.calls[-1]
    assert final_call["tools"] is None and final_call["messages"][-1]["content"] == "LIMIT max_steps: answer now, partial."


def test_token_limit_keeps_room_for_the_summary():
    # 9 000 tokens per call and a limit of 30 000: the second search still leaves room for one more call, a third
    # would not, so the agent stops after two searches and the summary fits under the limit
    big = [reply(calls=[search_call(f"t{i}", f"c{i}")], tokens_in=9000) for i in range(2)]
    agent = make_agent(big + [reply("PARTIAL", tokens_in=9000)], limits=Limits(max_tokens=30000))
    trace = agent.turn("u", "check all documents")
    assert trace["stop"] == "max_tokens" and trace["partial"] and trace["answer"] == "PARTIAL"
    assert [s["kind"] for s in trace["steps"]] == ["search", "search", "partial_summary"]
    assert trace["tokens_in"] + trace["tokens_out"] <= 30000


def test_empty_summary_falls_back_to_the_sources():
    agent = make_agent([reply(calls=[search_call()]), reply("")], limits=Limits(max_steps=2))
    trace = agent.turn("u", "check all documents")
    assert trace["partial"] and "Sources found so far" in trace["answer"] and "[law/a#1]" in trace["answer"]


def test_model_unreachable_gives_honest_fallback():
    trace = make_agent([reply(calls=[search_call()]), ConnectionError("down")]).turn("u", "q")
    assert trace["stop"].startswith("llm_error") and trace["partial"]
    assert "stopped" in trace["answer"] and "[law/a#1]" in trace["answer"]


def test_session_keeps_questions_and_answers_only():
    session = Session()
    agent = make_agent([reply(calls=[search_call()]), reply("A1 [law/a#1]."), reply("A2")])
    agent.turn("u", "Q1", session)
    agent.turn("u", "Q2", session)
    assert [m["role"] for m in session.history] == ["user", "assistant", "user", "assistant"]
    second_request = agent.llm.calls[-1]["messages"]
    assert [m["role"] for m in second_request] == ["system", "user", "assistant", "user"]


# ---------------------------------------------------------------- quotas, time inside a step, cut answers

def fake_list(args) -> ToolResult:
    return ToolResult("2 documents", ["doc/a", "doc/b"])


def list_call(call_id="L1"):
    return ToolCall(id=call_id, name="list_documents", arguments="{}")


def test_quota_of_one_tool_leaves_the_others_available():
    calls = [search_call(f"act {i}", f"c{i}") for i in range(3)] + [list_call()]
    agent = make_agent([reply(calls=calls), reply("answer")],
                       tools={"search_corpus": fake_search, "list_documents": fake_list},
                       limits=Limits(tool_calls={"search_corpus": 2}))
    trace = agent.turn("u", "every Act")
    statuses = [c["status"] for c in trace["steps"][0]["tool_calls"]]
    assert statuses == ["ok", "ok", "skipped", "ok"]
    assert "quota (2 per request) is used up" in trace["steps"][0]["tool_calls"][2]["result"]
    # the model answered by itself, but a call was skipped: code marks the answer as partial and lists the call
    assert trace["stop"] == "answer" and trace["partial"] and trace["skipped_calls"] == 1
    assert "[Partial: 1 tool calls were not run" in trace["answer"] and '"act 2"' in trace["answer"]


def test_time_limit_inside_one_step_skips_the_rest():
    def slow_search(args):
        time.sleep(0.3)
        return fake_search(args)

    calls = [search_call(f"act {i}", f"c{i}") for i in range(4)]
    agent = make_agent([reply(calls=calls), reply("PARTIAL")], tools={"search_corpus": slow_search},
                       limits=Limits(max_seconds=2.0, summary_seconds=1.5))
    # 0.3 s per call, 1.5 s kept for the summary: after one call 1.8 s <= 2 (the second runs), after two 2.1 s > 2
    trace = agent.turn("u", "every Act")
    statuses = [c["status"] for c in trace["steps"][0]["tool_calls"]]
    assert statuses[:2] == ["ok", "ok"] and statuses[2:] == ["skipped", "skipped"]
    assert "time limit" in trace["steps"][0]["tool_calls"][2]["result"]
    assert trace["stop"] == "max_seconds" and trace["partial"]


def test_answer_cut_by_output_limit_is_partial():
    trace = make_agent([reply("1. first 2. sec", finish="length")]).turn("u", "summarise everything")
    assert trace["stop"] == "max_output_tokens" and trace["partial"]
    assert trace["answer"].startswith("1. first 2. sec") and "cut at the output limit of 1200 tokens" in trace["answer"]


def test_cut_partial_summary_is_marked_too():
    agent = make_agent([reply(calls=[search_call()]), reply("PARTIAL: half", finish="length")],
                       limits=Limits(max_steps=2))
    trace = agent.turn("u", "every Act")
    assert trace["stop"] == "max_steps" and "cut at the output limit" in trace["answer"]


# ---------------------------------------------------------------- the critic: Acts of several years

A1885 = "legislation/1885_criminal_law_amendment__original#5"
A1922 = "legislation/1922_criminal_law_amendment__original#1"


def two_acts(args):
    return ToolResult(f"[{A1885}] ... [{A1922}] ...", [A1885, A1922])


def test_critic_asks_once_to_cite_both_acts():
    agent = make_agent([reply(calls=[search_call()]), reply(f"No defence in 1925 [{A1922}]."),
                        reply(f"The 1885 Act allowed it [{A1885}], the 1922 Act removed it [{A1922}].")],
                       tools={"search_corpus": two_acts})
    trace = agent.turn("u", "Could he use the defence in 1925?")
    assert trace["critic"] == {"rules": ["acts"], "cited_years": ["1922"], "found_years": ["1885", "1922"],
                               "revised": True}
    assert A1885 in trace["answer"] and A1922 in trace["answer"]
    assert [s["kind"] for s in trace["steps"]] == ["search", "search", "critic"]
    last = agent.llm.calls[-1]
    assert last["tools"] is None and "1885" in last["messages"][-1]["content"]


def test_critic_stays_silent_when_both_or_no_acts_are_cited():
    both = make_agent([reply(calls=[search_call()]), reply(f"[{A1885}] then [{A1922}].")],
                      tools={"search_corpus": two_acts})
    assert "critic" not in both.turn("u", "q")
    none = make_agent([reply(calls=[search_call()]), reply("The documents do not say.")],
                      tools={"search_corpus": two_acts})
    trace = none.turn("u", "q")
    assert "critic" not in trace and len(trace["steps"]) == 2


# ---------------------------------------------------------------- the critic: ads without citations

AD = "1921_02_121"


def ads(args):
    return ToolResult(f"[{AD}] The Link, issue 1921-02: sailor, lonely", [AD])


def critic_v2_agent(replies, tools):
    from pathlib import Path as P
    agent = make_agent(replies, tools=tools)
    text = (P(__file__).resolve().parent.parent / "prompts" / "critic-v2.txt").read_text(encoding="utf-8")
    from agent import critic_parts
    agent.critic_prompt, agent.critic = text, critic_parts(text)
    return agent


def ads_call():
    return ToolCall(id="a1", name="search_ads", arguments='{"query": "lonely sailor"}')


def test_critic_asks_to_cite_ads_and_keeps_the_language():
    agent = critic_v2_agent([reply(calls=[ads_call()]), reply("Оголошення 1921-02-121: моряк."),
                             reply(f"Оголошення [{AD}]: моряк.")], {"search_ads": ads})
    trace = agent.turn("u", "Знайди моряка")
    assert trace["critic"]["rules"] == ["ads"] and trace["critic"]["revised"]
    note = agent.llm.calls[-1]["messages"][-1]["content"]
    assert f"[{AD}]" in note and "1921-02-121" in note and "Keep the language" in note
    assert "Acts of" not in note                    # only the rule that found a gap is sent


def test_critic_sends_both_rules_in_one_call():
    def both(args):
        return ToolResult("...", [A1885, A1922, AD])
    agent = critic_v2_agent([reply(calls=[search_call()]), reply(f"No defence [{A1922}]; the sailor 1921-02-121."),
                             reply("revised")], {"search_corpus": both})
    trace = agent.turn("u", "q")
    assert trace["critic"]["rules"] == ["acts", "ads"]
    assert [s["kind"] for s in trace["steps"]].count("critic") == 1
    note = agent.llm.calls[-1]["messages"][-1]["content"]
    assert "Acts of 1922 only" in note and f"[{AD}]" in note


def test_critic_is_silent_when_the_ad_is_cited_or_access_was_denied():
    cited = critic_v2_agent([reply(calls=[ads_call()]), reply(f"The sailor [{AD}].")], {"search_ads": ads})
    assert "critic" not in cited.turn("u", "q")

    def denied(args):
        return ToolResult("ERROR: access_denied: restricted", error_kind="denied")
    refusal = critic_v2_agent([reply(calls=[ads_call()]), reply("Access is restricted.")], {"search_ads": denied})
    assert "critic" not in refusal.turn("u", "q")


def test_critic_ignores_catalogue_ids():
    def catalogue(args):        # list_documents: whole documents, no chunks
        return ToolResult("...", ["legislation/1885_criminal_law_amendment__original",
                                  "legislation/1922_criminal_law_amendment__original"])
    agent = make_agent([reply(calls=[search_call()]), reply(f"Only the 1885 Act [{A1885}].")],
                       tools={"search_corpus": lambda a: ToolResult("...", [A1885]), "list_documents": catalogue})
    agent.llm.replies.insert(0, reply(calls=[ToolCall(id="l1", name="list_documents", arguments="{}")]))
    trace = agent.turn("u", "q")
    assert "critic" not in trace and len(trace["steps"]) == 3


def test_prepare_sets_up_the_tools_outside_any_turn():
    class Slow:
        prepared = 0

        def prepare(self):              # like the real one: slow once, then nothing to do
            if not Slow.prepared:
                time.sleep(0.2)
            Slow.prepared += 1

        def __call__(self, args):
            return ToolResult("[law/a#1] text", ["law/a#1"])

    agent = make_agent([reply(calls=[search_call()]), reply("Answer [law/a#1].")], tools={"search_corpus": Slow()})
    assert agent.prepare() >= 0.2
    trace = agent.turn("u", "q")
    assert trace["answer"] == "Answer [law/a#1]." and trace["seconds"] < 0.2     # the set-up is not in the turn
