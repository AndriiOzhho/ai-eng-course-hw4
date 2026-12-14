"""The agent under load: many requests at once must not wait for each other. No network, no real model."""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import httpx  # noqa: E402
import openai  # noqa: E402

from agent import Agent, Limits  # noqa: E402
from llm import LLMClient, LLMConfig  # noqa: E402
from test_agent import FakeConfig, reply, search_call  # noqa: E402
from tools import ToolResult  # noqa: E402

DELAY = 0.3


class SlowLLM:
    """Stateless, so that concurrent turns can share it: asks for one search, then answers."""

    def __init__(self):
        self.config = FakeConfig()
        self.loops = []

    async def chat(self, messages, tools=None):
        self.loops.append(asyncio.get_running_loop())
        await asyncio.sleep(DELAY)
        if messages[-1]["role"] == "tool":
            return reply("Answer [law/a#1].")
        return reply(calls=[search_call()])


def blocking_search(args):
    time.sleep(DELAY)               # like the real search: it holds its thread, not the event loop
    return ToolResult("[law/a#1] text", ["law/a#1"])


def slow_agent():
    return Agent(llm=SlowLLM(), system="SYSTEM", partial_prompt="{reason}", tools={"search_corpus": blocking_search},
                 specs=[{"type": "function", "function": {"name": "search_corpus"}}], limits=Limits())


def test_concurrent_turns_do_not_queue():
    agent, users = slow_agent(), 10

    async def all_at_once():
        return await asyncio.gather(*(agent.aturn(f"u{n}", "q") for n in range(users)))

    started = time.perf_counter()
    traces = asyncio.run(all_at_once())
    elapsed = time.perf_counter() - started
    assert [t["answer"] for t in traces] == ["Answer [law/a#1]."] * users
    one_turn = 3 * DELAY                        # model, search, model
    assert elapsed < users * one_turn / 3       # one after another it would take users * one_turn


def test_turn_keeps_one_event_loop_between_calls():
    agent = slow_agent()
    agent.turn("u", "first")
    agent.turn("u", "second")
    assert len(set(map(id, agent.llm.loops))) == 1 and not agent.llm.loops[0].is_closed()


def test_model_call_is_retried_after_a_connection_error(monkeypatch):
    class Message:
        content, tool_calls = "ok", None

    class Response:
        usage = None
        choices = [type("Choice", (), {"message": Message, "finish_reason": "stop"})]

    class Completions:
        calls = 0

        async def create(self, **kwargs):
            Completions.calls += 1
            if Completions.calls == 1:
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://test"))
            return Response

    async def no_pause(seconds):
        pass

    client = LLMClient(LLMConfig(model="m", base_url="http://test"))
    client._client = type("Stub", (), {"chat": type("Chat", (), {"completions": Completions()})})
    monkeypatch.setattr(asyncio, "sleep", no_pause)
    result = asyncio.run(client.chat([{"role": "user", "content": "q"}]))
    assert (result.content, result.attempts) == ("ok", 2)
