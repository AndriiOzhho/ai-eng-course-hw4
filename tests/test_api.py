"""The HTTP API with a fake model: no network, no money. The agent is replaced with dependency_overrides."""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import fakeredis  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from agent import Agent  # noqa: E402
from llm import LLMClient, LLMConfig, ToolCall  # noqa: E402
from test_agent import FakeLLM, fake_search, make_agent, reply, search_call  # noqa: E402
from test_async import SlowLLM, slow_agent  # noqa: E402
from tools import NoteStore, SaveNote, ToolResult  # noqa: E402

KEY = {"X-API-Key": "key-r"}
OTHER_KEY = {"X-API-Key": "key-a"}


class StreamingFakeLLM(FakeLLM):
    """A scripted model that hands the text of a reply over word by word when asked to stream."""

    async def chat(self, messages, tools=None, on_token=None):
        answer = await super().chat(messages, tools)
        if on_token and answer.content:             # the real client passes no empty pieces
            for piece in answer.content.split(" "):
                await on_token(piece if answer.content.endswith(piece) else piece + " ")
        return answer


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEYS", "key-r:researcher,key-a:archivist")
    monkeypatch.setattr(api, "save_trace", lambda trace: None)          # tests write nothing into output/
    api.app.state.actions = api.PendingActions()
    api.app.state.metrics = api.Metrics()                               # counters start from zero
    api.app.state.alert = api.ModelFailureAlert(tmp_path / "alerts.jsonl")
    use_redis(fakeredis.FakeServer())                                   # a new, empty Redis for every test
    api.app.dependency_overrides[api.get_settings] = lambda: api.ApiSettings(requests_per_minute=1000)
    yield
    api.app.dependency_overrides.clear()


def use_redis(server):
    """A client per request on one fake server: the test client runs requests on different event loops."""
    api.app.dependency_overrides[api.get_redis] = lambda: fakeredis.FakeAsyncRedis(server=server,
                                                                                   decode_responses=True)


def client_for(agent):
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    return TestClient(api.app)          # without "with": the lifespan (real models) does not run


def scripted(replies, **kwargs):
    agent = make_agent(replies, **kwargs)
    agent.llm = StreamingFakeLLM(replies)
    return agent


def events_of(response) -> list[tuple[str, dict]]:
    """The server-sent events of a response as (name, data) pairs."""
    events = []
    for block in response.text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != ":")
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def shown_text(events) -> str:
    """What a reader of the stream has on the screen at the end."""
    text = ""
    for name, data in events:
        text = "" if name == "reset" else text + data["text"] if name == "token" else text
    return text


# ---------------------------------------------------------------- the key and the request

@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_a_request_without_a_valid_key_is_refused(headers):
    client = client_for(scripted([]))
    for path in ("/ask", "/ask/stream", "/actions/abc/confirm"):
        assert client.post(path, json={"question": "q", "approve": True}, headers=headers).status_code == 401


def test_without_configured_keys_nobody_gets_in(monkeypatch):
    monkeypatch.setenv("API_KEYS", "")
    assert client_for(scripted([])).post("/ask", json={"question": "q"}, headers={"X-API-Key": ""}).status_code == 401


@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": 5},
    {"question": "q", "groups": ["restricted"]}, {"question": "q", "user": "archivist"},
])
def test_a_bad_request_gets_422(body):
    client = client_for(scripted([]))
    for path in ("/ask", "/ask/stream"):
        assert client.post(path, json=body, headers=KEY).status_code == 422


def test_a_body_that_is_not_json_gets_422():
    response = client_for(scripted([])).post("/ask", content=b"{oops",
                                             headers={**KEY, "Content-Type": "application/json"})
    assert response.status_code == 422


# ---------------------------------------------------------------- answers

def test_ask_returns_the_answer_with_sources_and_usage():
    agent = scripted([reply(calls=[search_call()]), reply("Answer [law/a#1].")])
    body = client_for(agent).post("/ask", json={"question": "What did section 11 say?"}, headers=KEY).json()
    assert body["answer"] == "Answer [law/a#1]." and body["sources"] == ["law/a#1"]
    assert body["stop"] == "answer" and not body["partial"] and body["pending_action"] is None
    assert body["usage"]["tokens_in"] == 1000 and len(body["trace_id"]) == 32


@pytest.mark.parametrize("headers, groups", [(KEY, ["public"]), (OTHER_KEY, ["public", "restricted"])])
def test_the_key_decides_the_access_groups(headers, groups, monkeypatch):
    traces = []
    monkeypatch.setattr(api, "save_trace", traces.append)
    agent = scripted([reply("Hello")])
    agent.access = {"default": ["public"], "users": {"archivist": ["public", "restricted"]}}
    client_for(agent).post("/ask", json={"question": "Hi"}, headers=headers)
    assert traces[0]["groups"] == groups


def test_a_model_that_is_down_gives_503_not_500():
    agent = scripted([ConnectionError("down")])
    response = client_for(agent).post("/ask", json={"question": "q"}, headers=KEY)
    assert response.status_code == 503 and response.headers["Retry-After"]
    assert "try again later" in response.json()["detail"]


def test_a_model_lost_after_the_search_still_gives_the_sources():
    agent = scripted([reply(calls=[search_call()]), ConnectionError("down")])
    body = client_for(agent).post("/ask", json={"question": "q"}, headers=KEY).json()
    assert body["partial"] and body["stop"].startswith("llm_error") and "law/a#1" in body["answer"]


# ---------------------------------------------------------------- the stream

def test_stream_passes_the_tokens_of_the_model():
    agent = scripted([reply(calls=[search_call()]), reply("The Act made it a crime [law/a#1].")])
    response = client_for(agent).post("/ask/stream", json={"question": "q"}, headers=KEY)
    events = events_of(response)
    names = [name for name, _ in events]
    assert names[0] == "step" and names[-1] == "done" and names.count("token") > 1
    assert shown_text(events) == events[-1][1]["answer"] == "The Act made it a crime [law/a#1]."


def test_stream_holds_back_an_answer_that_the_critic_may_rewrite():
    acts = ToolResult("[two Acts]", ["legislation/1885_act__original#5", "legislation/1922_act__original#2"])
    first, revised = "Only 1885 [legislation/1885_act__original#5].", "Both [legislation/1885_act__original#5] " \
                     "and [legislation/1922_act__original#2]."
    agent = scripted([reply(calls=[search_call()]), reply(first), reply(revised)],
                     tools={"search_corpus": lambda args: acts})
    events = events_of(client_for(agent).post("/ask/stream", json={"question": "q"}, headers=KEY))
    tokens = [data["text"] for name, data in events if name == "token"]
    assert tokens == [revised]                       # one piece, after the check; the first answer is never shown
    assert events[-1][1]["answer"] == revised


def test_stream_drops_a_remark_written_before_a_tool_call():
    agent = scripted([reply("Let me look.", calls=[search_call()]), reply("Found it [law/a#1].")])
    events = events_of(client_for(agent).post("/ask/stream", json={"question": "q"}, headers=KEY))
    assert "reset" in [name for name, _ in events]
    assert shown_text(events) == "Found it [law/a#1]."


def test_stream_adds_the_mark_of_a_cut_answer():
    agent = scripted([reply("1. first 2. sec", finish="length")])
    events = events_of(client_for(agent).post("/ask/stream", json={"question": "q"}, headers=KEY))
    assert shown_text(events) == events[-1][1]["answer"] and "cut at the output limit" in shown_text(events)


def test_stream_reports_a_failure_as_an_event():
    agent = scripted([reply("x")])

    async def broken(*args, **kwargs):
        raise RuntimeError("secret detail")

    agent.aturn = broken
    events = events_of(client_for(agent).post("/ask/stream", json={"question": "q"}, headers=KEY))
    assert [name for name, _ in events] == ["error"] and "secret" not in events[0][1]["message"]


def test_leaving_the_stream_cancels_the_model_call():
    cancelled = []

    class Endless(FakeLLM):
        async def chat(self, messages, tools=None, on_token=None):
            await on_token("first ")
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

    agent = scripted([])
    agent.llm = Endless([])

    async def read_one_and_leave():
        request = type("Request", (), {"app": api.app})
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        admission = api.Admission(api.Caller("researcher", "id"), redis, api.ApiSettings(), "answer:k",
                                  counter="budget:id:today", reserved=0.03)
        stream = api.ask_stream(api.AskRequest(question="q"), request, admission=admission, agent=agent)
        first = await anext(stream)
        await stream.aclose()
        await asyncio.sleep(0)          # let the cancelled task finish
        return first

    assert asyncio.run(read_one_and_leave()).event == "token" and cancelled == [True]


# ---------------------------------------------------------------- an action needs a person

def agent_with_notes(tmp_path):
    note = {"title": "Sentence", "text": "Two years.", "sources": ["trove/x#3"]}
    call = ToolCall(id="s1", name="save_note", arguments=json.dumps(note))
    store = NoteStore(tmp_path)
    agent = scripted([reply(calls=[call]), reply("Please confirm.")], tools={"save_note": SaveNote(store)})
    return agent, store


def propose(client):
    return client.post("/ask", json={"question": "save this note"}, headers=KEY).json()["pending_action"]


def test_an_action_runs_only_after_the_confirmation(tmp_path):
    agent, store = agent_with_notes(tmp_path)
    client = client_for(agent)
    pending = propose(client)
    assert pending["tool"] == "save_note" and not store.notes("researcher")
    url = f"/actions/{pending['id']}/confirm"
    assert client.post(url, json={"approve": True}, headers=KEY).json()["status"] == "saved"
    assert len(store.notes("researcher")) == 1
    assert client.post(url, json={"approve": True}, headers=KEY).status_code == 404      # it ran once
    assert len(store.notes("researcher")) == 1


def test_a_refused_action_does_nothing(tmp_path):
    agent, store = agent_with_notes(tmp_path)
    client = client_for(agent)
    pending = propose(client)
    body = client.post(f"/actions/{pending['id']}/confirm", json={"approve": False}, headers=KEY).json()
    assert body["status"] == "cancelled" and not store.notes("researcher")


def test_another_user_cannot_confirm(tmp_path):
    agent, store = agent_with_notes(tmp_path)
    client = client_for(agent)
    url = f"/actions/{propose(client)['id']}/confirm"
    assert client.post(url, json={"approve": True}, headers=OTHER_KEY).status_code == 404
    assert client.post(url, json={"approve": "yes"}, headers=KEY).status_code == 422
    assert not store.notes("researcher")


# ---------------------------------------------------------------- load and start-up

def test_twenty_requests_at_once_do_not_queue():
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    agent, users = slow_agent(), 20

    async def all_at_once():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(client.post("/ask", json={"question": f"q{n}"}, headers=KEY)
                                          for n in range(users)))

    started = time.perf_counter()
    responses = asyncio.run(all_at_once())
    assert [r.status_code for r in responses] == [200] * users
    one_turn = 0.9                                  # SlowLLM: model, blocking search, model
    assert time.perf_counter() - started < users * one_turn / 3


def test_the_lifespan_builds_one_agent_and_closes_its_client(monkeypatch):
    closed = []

    class Closing(SlowLLM):
        async def close(self):
            closed.append(True)

    agent = slow_agent()
    agent.llm = Closing()
    monkeypatch.setattr(Agent, "from_config", classmethod(lambda cls: agent))
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok" and not closed
    assert closed == [True]


# ---------------------------------------------------------------- the streaming client of the model

def test_a_streamed_reply_is_assembled_from_its_pieces():
    def chunk(content=None, calls=None, finish=None, usage=None):
        delta = type("Delta", (), {"content": content, "tool_calls": calls})
        choice = type("Choice", (), {"delta": delta, "finish_reason": finish})
        return type("Chunk", (), {"choices": [] if usage else [choice], "usage": usage})

    def part(index, id=None, name=None, arguments=""):
        function = type("Function", (), {"name": name, "arguments": arguments})
        return type("Part", (), {"index": index, "id": id, "function": function})

    chunks = [chunk("Loo"), chunk("king."), chunk(calls=[part(0, "c1", "search_corpus", '{"query":')]),
              chunk(calls=[part(0, arguments=' "act"}')]), chunk(finish="tool_calls"),
              chunk(usage=type("Usage", (), {"prompt_tokens": 100, "completion_tokens": 7}))]

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *error):
            return False

        async def __aiter__(self):
            for item in chunks:
                yield item

    class Completions:
        async def create(self, **request):
            assert request["stream"] and request["stream_options"] == {"include_usage": True}
            return Stream()

    client = LLMClient(LLMConfig(model="m", base_url="http://test"))
    client._client = type("Stub", (), {"chat": type("Chat", (), {"completions": Completions()})})
    pieces = []

    async def keep(piece):
        pieces.append(piece)

    result = asyncio.run(client.chat([{"role": "user", "content": "q"}], on_token=keep))
    assert pieces == ["Loo", "king."] and result.content == "Looking."
    assert result.tool_calls == [ToolCall("c1", "search_corpus", '{"query": "act"}')]
    assert (result.finish_reason, result.input_tokens, result.output_tokens) == ("tool_calls", 100, 7)
