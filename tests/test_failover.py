"""The spare model and the answer when no model is there. No network: the provider is a stub."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import httpx  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402

import api  # noqa: E402
from faults import FaultInjector  # noqa: E402
from llm import FallbackLLM, LLMClient, LLMConfig, StreamBroken, build_model, load_config  # noqa: E402
from test_api import KEY, clean, client_for, events_of, scripted  # noqa: E402,F401  (clean: the fixture)

MESSAGES = [{"role": "user", "content": "q"}]


class Provider:
    """A stub of one model at the provider: answers with its name, or raises what it is told to."""

    def __init__(self, name):
        self.name = name
        self.fail: Exception | None = None
        self.calls = 0

    async def create(self, **request):
        self.calls += 1
        if self.fail:
            raise self.fail
        message = type("Message", (), {"content": f"from {self.name}", "tool_calls": None})
        choice = type("Choice", (), {"message": message, "finish_reason": "stop"})
        return type("Response", (), {"choices": [choice], "usage": None})


def client(provider, faults=None, name="llm"):
    model = LLMClient(LLMConfig(model=provider.name, base_url="http://provider", max_retries=0), faults, name)
    model._client = type("Stub", (), {"chat": type("Chat", (), {"completions": provider})})
    return model


def down():
    return openai.InternalServerError("503", response=httpx.Response(503, request=httpx.Request("POST", "http://p")),
                                      body=None)


@pytest.fixture
def two():
    """(the model with a spare one, the main provider, the spare provider, the clock)."""
    main, spare, now = Provider("main"), Provider("spare"), [0.0]
    model = FallbackLLM(client(main), client(spare), cooldown_s=30, clock=lambda: now[0])
    return model, main, spare, now


def ask(model):
    return asyncio.run(model.chat(MESSAGES))


def agent_with(model):
    agent = scripted([])
    agent.llm = model
    return agent


# ---------------------------------------------------------------- which model answers

def test_the_main_model_answers_while_it_can(two):
    model, main, spare, _ = two
    reply = ask(model)
    assert (reply.content, reply.fallback, spare.calls) == ("from main", False, 0)


@pytest.mark.parametrize("error", [down(), openai.APITimeoutError(request=httpx.Request("POST", "http://p")),
                                   StreamBroken("cut")])
def test_the_spare_model_answers_when_the_main_one_is_unavailable(two, error):
    model, main, _, _ = two
    main.fail = error
    reply = ask(model)
    assert (reply.content, reply.fallback) == ("from spare", True)


def test_a_bad_request_is_not_sent_to_the_spare_model(two):
    model, main, spare, _ = two
    main.fail = openai.BadRequestError("bad", body=None,
                                       response=httpx.Response(400, request=httpx.Request("POST", "http://p")))
    with pytest.raises(openai.BadRequestError):
        ask(model)
    assert spare.calls == 0


def test_an_outage_is_not_waited_for_in_every_step(two):
    model, main, spare, now = two
    main.fail = down()
    ask(model)
    ask(model)
    assert (main.calls, spare.calls) == (1, 2)          # the second time the spare one is asked first
    now[0] = 31                                         # the pause is over: the main model is tried again
    main.fail = None
    assert ask(model).content == "from main"


def test_the_main_model_is_still_tried_when_the_spare_one_fails_in_the_pause(two):
    model, main, spare, _ = two
    main.fail = down()
    ask(model)
    main.fail, spare.fail = None, down()
    assert ask(model).content == "from main"


def test_no_second_model_after_a_part_of_the_answer_was_shown(two):
    model, main, spare, _ = two

    async def breaks(messages, tools=None, on_token=None):
        await on_token("Half an ")
        raise StreamBroken("cut")

    model.primary.chat = breaks

    async def keep(piece):
        pass

    with pytest.raises(StreamBroken):
        asyncio.run(model.chat(MESSAGES, on_token=keep))
    assert spare.calls == 0


# ---------------------------------------------------------------- through the API

def test_the_api_says_that_the_spare_model_answered_and_does_not_cache_it(two):
    model, main, spare, _ = two
    main.fail = down()
    client_ = client_for(agent_with(model))
    api.watch(api.app, model)
    first = client_.post("/ask", json={"question": "q"}, headers=KEY).json()
    second = client_.post("/ask", json={"question": "q"}, headers=KEY).json()
    assert first["answer"] == "from spare" and first["fallback"] and not second["cached"]
    assert "agent_fallback_turns_total 2.0" in client_.get("/metrics", headers=KEY).text


def test_when_both_models_are_down_the_api_says_come_back_later(two):
    model, main, spare, _ = two
    main.fail, spare.fail = down(), down()
    client_ = client_for(agent_with(model))
    response = client_.post("/ask", json={"question": "q"}, headers=KEY)
    assert response.status_code == 503 and response.headers["Retry-After"] == "30"
    events = events_of(client_.post("/ask/stream", json={"question": "q2"}, headers=KEY))
    assert events[-1][0] == "error" and events[-1][1]["retry_after"] == 30
    job_id = client_.post("/jobs", json={"question": "q3"}, headers=KEY).json()["job_id"]
    job = client_.get(f"/jobs/{job_id}", headers=KEY).json()
    assert job["status"] == "failed" and "try again later" in job["error"]


def test_the_alert_watches_the_main_model(two):
    """The answers of the spare model must not hide that the main one is down."""
    model, main, spare, now = two
    main.fail = down()
    api.watch(api.app, model)
    for _ in range(5):
        ask(model)
        now[0] += 31                                    # each time the main model is tried again
    assert api.app.state.alert.firing and spare.calls == 5


# ---------------------------------------------------------------- the flag that makes a model fail

def test_faults_make_the_main_model_fail_without_a_call_to_it():
    main, spare = Provider("main"), Provider("spare")
    faults = FaultInjector.parse("llm:503")
    model = FallbackLLM(client(main, faults, "llm"), client(spare, faults, "llm_fallback"))
    assert ask(model).content == "from spare" and main.calls == 0


def test_faults_can_take_down_both_models():
    faults = FaultInjector.parse("llm:timeout,llm_fallback:429")
    model = FallbackLLM(client(Provider("main"), faults, "llm"), client(Provider("spare"), faults, "llm_fallback"))
    with pytest.raises(openai.RateLimitError):
        ask(model)


def test_the_config_names_a_spare_model_of_another_vendor(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    model = build_model(load_config())
    assert isinstance(model, FallbackLLM)
    assert model.primary.config.model.split("/")[0] != model.fallback.config.model.split("/")[0]
    assert model.fallback.config.temperature is None
