"""save_note, the action with a side effect: proposed by the model, run only after the user's confirmation, never
twice. A scripted fake model, notes in a temporary folder: no network, no money.

    python -m pytest tests/
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import Limits, Session  # noqa: E402
from faults import FaultInjector  # noqa: E402
from llm import ToolCall  # noqa: E402
from test_agent import make_agent, reply  # noqa: E402
from tools import NoteStore, SaveNote  # noqa: E402

NOTE = {"title": "Sentence in The Link case", "text": "Two years with hard labour.", "sources": ["trove/x#3"]}


def save_call(args=NOTE, call_id="s1"):
    return ToolCall(id=call_id, name="save_note", arguments=json.dumps(args))


def agent_with_notes(tmp_path, replies, faults=""):
    injector = FaultInjector.parse(faults)
    store = NoteStore(tmp_path)
    agent = make_agent(replies, tools={"save_note": SaveNote(store, injector)},
                       limits=Limits(retry_backoff_s=(0, 0)))
    agent.faults = injector
    return agent, store


def propose(agent, session):
    return agent.turn("u", "save this note", session)


def test_the_call_only_proposes_and_nothing_is_written(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm saving it?")])
    session = Session()
    trace = propose(agent, session)
    call = trace["steps"][0]["tool_calls"][0]
    assert call["status"] == "pending" and call["result"].startswith("PENDING: nothing is saved yet")
    assert trace["pending_action"]["args"] == NOTE and session.pending is not None
    assert store.notes("u") == []                                   # no side effect before the confirmation


def test_yes_writes_once_and_a_second_yes_does_nothing(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm?")])
    session = Session()
    propose(agent, session)
    first = agent.confirm("u", session, True)
    second = agent.confirm("u", session, True)                     # a double click
    assert first["status"] == "saved" and second["status"] == "nothing_pending"
    notes = store.notes("u")
    assert len(notes) == 1 and list(notes[0])[0] == "created" and "T" not in notes[0]["created"]


def test_the_same_note_requested_again_is_not_duplicated(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm?"),
                                               reply(calls=[save_call(call_id="s2")]), reply("Confirm?")])
    session = Session()
    propose(agent, session)
    agent.confirm("u", session, True)
    propose(agent, session)                                         # "save it again" in a new turn
    again = agent.confirm("u", session, True)
    assert again["status"] == "already_saved" and len(store.notes("u")) == 1


def test_no_writes_nothing(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm?")])
    session = Session()
    propose(agent, session)
    outcome = agent.confirm("u", session, False)
    assert outcome["status"] == "cancelled" and store.notes("u") == [] and session.pending is None
    assert "cancelled by the user" in session.history[-1]["content"]


def test_missing_text_goes_back_to_the_model_to_ask(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call({"title": "My note"})]),
                                               reply("What should the note say?")])
    session = Session()
    trace = propose(agent, session)
    call = trace["steps"][0]["tool_calls"][0]
    assert call["status"] == "error" and "text: Field required" in call["result"] and "Ask the user" in call["result"]
    assert session.pending is None and "pending_action" not in trace


def test_lost_answer_after_the_write_is_retried_without_a_duplicate(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm?")],
                                    faults="save_note:timeout_after_write:1")
    session = Session()
    propose(agent, session)
    outcome = agent.confirm("u", session, True)
    assert outcome["status"] == "saved" and outcome["attempts"] == 2 and outcome["store_status"] == "already_saved"
    assert len(store.notes("u")) == 1


def test_a_write_that_keeps_failing_can_be_confirmed_again_later(tmp_path):
    agent, store = agent_with_notes(tmp_path, [reply(calls=[save_call()]), reply("Confirm?")],
                                    faults="save_note:503")
    session = Session()
    propose(agent, session)
    failed = agent.confirm("u", session, True)
    assert failed["status"] == "error" and failed["attempts"] == 3 and session.pending is not None
    agent.faults.configure(None)                                    # the service is back
    assert agent.confirm("u", session, True)["status"] == "saved" and len(store.notes("u")) == 1


def test_an_unknown_argument_is_fixed_by_the_model_not_asked_of_the_user(tmp_path):
    wrong = {**NOTE, "chunk_ids": ["trove/x#3"]}
    agent, _ = agent_with_notes(tmp_path, [reply(calls=[save_call(wrong)]), reply(calls=[save_call(call_id="s2")]),
                                           reply("Confirm?")])
    agent.limits = Limits(retry_backoff_s=(0, 0), tool_calls={"save_note": 1})    # the quota of config.toml
    trace = propose(agent, Session())
    first = trace["steps"][0]["tool_calls"][0]
    assert first["status"] == "error" and "Fix the call yourself" in first["result"] and "Ask the user" not in first["result"]
    assert trace["steps"][1]["tool_calls"][0]["status"] == "pending"
