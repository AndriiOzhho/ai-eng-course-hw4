"""Long-term memory, the remember tool with confirmation, and the budget of the session history. No model, no money.

    python -m pytest tests/test_memory.py
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import evals  # noqa: E402
from agent import Session, trim_history  # noqa: E402
from llm import ToolCall  # noqa: E402
from memory import MemoryStore, Remember, RememberArgs  # noqa: E402
from test_agent import make_agent, reply  # noqa: E402


def test_new_value_replaces_old_and_same_value_changes_nothing(tmp_path):
    store = MemoryStore(tmp_path)
    assert store.remember("anna", "language", "uk")["status"] == "saved"
    result = store.remember("anna", "language", "en")
    assert result == {"status": "saved", "previous": "uk"}
    assert store.remember("anna", "language", "en")["status"] == "already_saved"
    assert store.facts("anna") == {"language": "en"}
    assert store.facts("someone else") == {}


def test_stale_facts_are_not_used_and_dropped_at_next_write(tmp_path):
    store = MemoryStore(tmp_path, ttl_days=180)
    old = datetime.now() - timedelta(days=200)
    store.remember("anna", "focus", "the 1922 Act", now=old)
    assert store.facts("anna") == {}
    store.remember("anna", "language", "en")
    kept = json.loads(store.path("anna").read_text(encoding="utf-8"))["facts"]
    assert list(kept) == ["language"]


def test_forget_one_key_or_everything(tmp_path):
    store = MemoryStore(tmp_path)
    store.remember("anna", "language", "en")
    store.remember("anna", "answer_length", "short")
    assert store.forget("anna", "language") == ["language"]
    assert store.facts("anna") == {"answer_length": "short"}
    assert store.forget("anna") == ["answer_length"]
    assert store.note("anna") is None


def test_only_the_allowed_keys_and_values():
    assert RememberArgs(key="language", value=" EN ").value == "en"
    assert RememberArgs(key="focus", value="age   of consent laws").value == "age of consent laws"
    for bad in ({"key": "language", "value": "fr"}, {"key": "access_group", "value": "restricted"},
                {"key": "answer_length", "value": "very long"}):
        with pytest.raises(ValidationError):
            RememberArgs(**bad)


def remember_call(key, value, call_id="r1"):
    return ToolCall(id=call_id, name="remember", arguments=json.dumps({"key": key, "value": value}))


def agent_with_memory(tmp_path, replies):
    store = MemoryStore(tmp_path)
    agent = make_agent(replies, tools={"remember": Remember(store)})
    agent.memory = store
    return agent, store


def test_remember_waits_for_the_confirmation(tmp_path):
    agent, store = agent_with_memory(tmp_path, [reply(calls=[remember_call("answer_length", "short")]),
                                                reply("I will remember that you prefer short answers. Confirm?")])
    session = Session()
    trace = agent.turn("anna", "Always give me short answers", session)
    assert trace["pending_action"]["tool"] == "remember" and store.facts("anna") == {}
    outcome = agent.confirm("anna", session, approve=True)
    assert outcome["status"] == "saved" and store.facts("anna") == {"answer_length": "short"}


def test_cancelled_remember_keeps_nothing(tmp_path):
    agent, store = agent_with_memory(tmp_path, [reply(calls=[remember_call("language", "en")]), reply("Confirm?")])
    session = Session()
    agent.turn("anna", "Answer in English from now on", session)
    assert agent.confirm("anna", session, approve=False)["status"] == "cancelled"
    assert store.facts("anna") == {}


def test_remembered_facts_reach_the_model_in_a_new_session(tmp_path):
    agent, store = agent_with_memory(tmp_path, [reply("Two years.")])
    store.remember("anna", "language", "en")
    trace = agent.turn("anna", "Яке покарання?", Session())
    sent = agent.llm.calls[0]["messages"]
    assert sent[0]["content"] == "SYSTEM" and sent[1]["role"] == "system" and "language: en" in sent[1]["content"]
    assert trace["memory"] == {"language": "en"}
    agent.llm.replies = [reply("Hi")]
    agent.turn("bob", "Hello", Session())                   # another user: nothing of anna's
    assert all("language: en" not in m["content"] for m in agent.llm.calls[-1]["messages"])


def test_history_keeps_the_latest_messages_within_the_budget():
    history = []
    for i in range(10):
        history += [{"role": "user", "content": f"question {i} " + "x" * 300},
                    {"role": "assistant", "content": f"answer {i} " + "y" * 300}]
    kept, dropped = trim_history(history, budget=450)
    assert dropped == len(history) - len(kept) and dropped > 0
    assert kept[0]["role"] == "user" and kept[-1]["content"].startswith("answer 9")
    assert trim_history(history, budget=100_000) == (history, 0)


def test_language_check_of_answers():
    assert evals.language_of("Розділ 11 передбачав до двох років [legislation/x#12].") == "uk"
    assert evals.language_of("Up to two years, as the Act says: «двох років» [legislation/x#12].") == "en"


def test_critic_rewrites_an_answer_in_the_wrong_language(tmp_path):
    from agent import critic_parts
    agent, store = agent_with_memory(tmp_path, [reply("Розділ 11 передбачав до двох років."),
                                                reply("Section 11 provided up to two years.")])
    text = (Path(__file__).resolve().parent.parent / "prompts" / "critic-v3.txt").read_text(encoding="utf-8")
    agent.critic = critic_parts(text)
    store.remember("anna", "language", "en")
    trace = agent.turn("anna", "Яке покарання?", Session())
    assert trace["critic"]["rules"] == ["language"] and trace["answer"].startswith("Section 11")
    note = agent.llm.calls[-1]["messages"][-1]["content"]
    assert "English" in note and "Keep the language" not in note
    agent.llm.replies = [reply("Розділ 11.")]
    assert "critic" not in agent.turn("bob", "Яке покарання?", Session())     # bob asked for nothing


# ---------------------------------------------------------------- user feedback

def test_down_with_a_comment_becomes_a_rule_up_is_only_counted(tmp_path):
    store = MemoryStore(tmp_path)
    assert store.feedback("anna", "up")["status"] == "counted"
    assert store.feedback("anna", "down")["status"] == "need_comment"            # no rule without a comment
    assert store.feedback("anna", "down", "  End with a line   'Sources:' ")["status"] == "rule_saved"
    assert store.feedback("anna", "down", "end with a line 'sources:'")["status"] == "already_known"
    assert store.rules("anna") == ["End with a line 'Sources:'"]
    assert store.ratings("anna") == {"up": 1, "down": 3}


def test_at_most_five_rules_and_stale_ones_go(tmp_path):
    store = MemoryStore(tmp_path, ttl_days=180)
    store.feedback("anna", "down", "an old rule", now=datetime.now() - timedelta(days=200))
    for i in range(6):
        store.feedback("anna", "down", f"rule {i}")
    assert store.rules("anna") == [f"rule {i}" for i in range(1, 6)]           # the oldest went first
    assert store.forget("anna", "feedback") == ["feedback (5 rules)"] and store.rules("anna") == []


def test_feedback_changes_the_next_request_in_a_new_session(tmp_path):
    agent, store = agent_with_memory(tmp_path, [reply("Before."), reply("After.\nSources: x")])
    agent.turn("anna", "What did section 11 do?", Session())
    before = agent.llm.calls[0]["messages"]
    assert all("Sources:" not in m["content"] for m in before)                 # nothing yet
    store.feedback("anna", "down", "End every answer with a line 'Sources:'")
    trace = agent.turn("anna", "What did section 11 do?", Session())         # a new session
    after = agent.llm.calls[1]["messages"]
    assert after[1]["role"] == "system" and "End every answer with a line 'Sources:'" in after[1]["content"]
    assert trace["feedback_rules"] == ["End every answer with a line 'Sources:'"]
    assert "never change access rights" in after[1]["content"]
