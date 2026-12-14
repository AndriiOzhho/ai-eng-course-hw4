"""Cache, rate limit, daily budget and background jobs of the API, on a fake Redis and a fake model."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import fakeredis  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from redis.exceptions import ConnectionError as RedisConnectionError  # noqa: E402

import api  # noqa: E402
import cache  # noqa: E402
import jobs  # noqa: E402
from test_agent import reply, search_call  # noqa: E402
from test_api import KEY, OTHER_KEY, agent_with_notes, client_for, events_of, scripted, shown_text, use_redis  # noqa
from test_api import clean  # noqa: E402,F401  (the same fixture: keys, a fresh fake Redis, no files written)
from test_async import slow_agent  # noqa: E402
from tools import ToolResult  # noqa: E402

QUESTION = {"question": "What did section 11 say?"}


@pytest.fixture
def server():
    """A fake Redis the test can look into."""
    server = fakeredis.FakeServer()
    use_redis(server)
    return server


def look(server):
    return fakeredis.FakeRedis(server=server, decode_responses=True)


def settings(**values):
    api.app.dependency_overrides[api.get_settings] = lambda: api.ApiSettings(**{"requests_per_minute": 1000, **values})


def two_answers():
    return scripted([reply("First answer."), reply("Second answer.")])


def ask(client, question=QUESTION, headers=KEY):
    return client.post("/ask", json=question, headers=headers)


# ---------------------------------------------------------------- the cache

def test_the_same_question_is_answered_from_the_cache(server):
    agent = two_answers()
    client = client_for(agent)
    first, second = ask(client).json(), ask(client, {"question": "  what did   SECTION 11 say? "}).json()
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["answer"] == "First answer." and second["usage"]["usd"] == 0
    assert len(agent.llm.calls) == 1 and second["trace_id"] != first["trace_id"]
    assert 0 < look(server).ttl(look(server).keys("answer:*")[0]) <= 3600


@pytest.mark.parametrize("change", [
    lambda agent: setattr(agent, "system", "a new system prompt"),
    lambda agent: setattr(agent, "critic_prompt", "another rule"),
    lambda agent: agent.info.update(prompts={"system": "v6"}),
    lambda agent: setattr(agent, "access", {"default": ["public", "restricted"]}),
])
def test_what_the_answer_depends_on_is_in_the_key(server, change):
    agent = two_answers()
    client = client_for(agent)
    ask(client)
    change(agent)
    assert ask(client).json()["answer"] == "Second answer."


def test_a_new_corpus_or_code_is_a_new_key(server, monkeypatch):
    client = client_for(two_answers())
    ask(client)
    monkeypatch.setattr(cache, "files_version", lambda: "after a deploy")
    assert not ask(client).json()["cached"]


def test_users_with_other_rights_do_not_share_answers(server):
    agent = two_answers()
    agent.access = {"default": ["public"], "users": {"archivist": ["public", "restricted"]}}
    client = client_for(agent)
    ask(client)
    assert ask(client, headers=OTHER_KEY).json()["answer"] == "Second answer."


def broken_search(args):
    raise ValueError("the source is down")


@pytest.mark.parametrize("replies, tools", [
    ([ConnectionError("down")], None),                                                  # the model failed
    ([reply("cut of", finish="length")], None),                                         # a partial answer
    ([reply(calls=[search_call()]), reply("I cannot retrieve it.")], {"search_corpus": broken_search}),
])
def test_errors_and_partial_answers_are_not_cached(server, replies, tools):
    ask(client_for(scripted(replies, tools=tools)))
    assert look(server).keys("answer:*") == []


def test_a_proposed_action_is_not_cached(server, tmp_path):
    agent, _ = agent_with_notes(tmp_path)
    assert ask(client_for(agent)).json()["pending_action"]
    assert look(server).keys("answer:*") == []


def test_the_stream_serves_a_cached_answer(server):
    client = client_for(two_answers())
    ask(client)
    events = events_of(client.post("/ask/stream", json=QUESTION, headers=KEY))
    assert shown_text(events) == "First answer." and events[-1][1]["cached"]


# ---------------------------------------------------------------- requests per minute

def test_too_many_requests_get_429_with_retry_after(server):
    settings(requests_per_minute=2)
    client = client_for(scripted([reply("ok")]))
    codes = [ask(client).status_code for _ in range(2)]
    refused = ask(client)
    assert codes == [200, 200] and refused.status_code == 429
    assert 0 < int(refused.headers["Retry-After"]) <= 60
    for path in ("/ask/stream", "/jobs"):
        assert client.post(path, json=QUESTION, headers=KEY).status_code == 429
    assert ask(client, headers=OTHER_KEY).status_code == 200                # another key has its own count
    counter = look(server).keys("rate:*")[0]
    assert 0 < look(server).ttl(counter) <= 60 and "key-r" not in counter   # it expires; the key is not stored


# ---------------------------------------------------------------- money per day

def spent(server) -> float:
    return float(look(server).get(look(server).keys("budget:*")[0]))


def test_the_budget_counts_what_the_request_really_cost(server):
    client = client_for(scripted([reply("ok", tokens_in=1000, tokens_out=100)]))
    usd = ask(client).json()["usage"]["usd"]
    assert spent(server) == pytest.approx(usd) and usd < 0.001          # not the reserved 0.03
    ask(client)                                                         # from the cache: free
    assert spent(server) == pytest.approx(usd)


def test_a_used_up_budget_refuses_before_the_model_is_called(server):
    settings(daily_usd_per_key=0.01)                                    # less than one request may cost
    agent = scripted([reply("ok")])
    response = ask(client_for(agent))
    assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
    assert agent.llm.calls == [] and spent(server) == pytest.approx(0)


def test_requests_at_once_cannot_overdraw_the_budget(server):
    settings(daily_usd_per_key=0.065)                                   # room for two reservations of 0.03
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    agent = slow_agent()

    async def five_at_once():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(client.post("/ask", json={"question": f"q{n}"}, headers=KEY)
                                          for n in range(5)))

    assert sorted(r.status_code for r in asyncio.run(five_at_once())) == [200, 200, 429, 429, 429]


# ---------------------------------------------------------------- jobs

def test_a_job_is_accepted_and_its_result_can_be_asked_for(server):
    client = client_for(scripted([reply(calls=[search_call()]), reply("Found [law/a#1].")]))
    accepted = client.post("/jobs", json=QUESTION, headers=KEY)
    assert accepted.status_code == 202 and accepted.json()["status"] == "queued"
    job = client.get(f"/jobs/{accepted.json()['job_id']}", headers=KEY).json()
    assert job["status"] == "done" and job["result"]["answer"] == "Found [law/a#1]."
    assert look(server).smembers(jobs.UNFINISHED) == set()


def test_a_job_is_visible_to_its_owner_only(server):
    client = client_for(scripted([reply("ok")]))
    job_id = client.post("/jobs", json=QUESTION, headers=KEY).json()["job_id"]
    assert client.get(f"/jobs/{job_id}", headers=OTHER_KEY).status_code == 404
    assert client.get("/jobs/nothing", headers=KEY).status_code == 404
    assert client.get(f"/jobs/{job_id}").status_code == 401


def test_a_failed_job_says_so(server):
    client = client_for(scripted([ConnectionError("down")]))
    job_id = client.post("/jobs", json=QUESTION, headers=KEY).json()["job_id"]
    job = client.get(f"/jobs/{job_id}", headers=KEY).json()
    assert job["status"] == "failed" and job["error"]


def test_a_restart_marks_unfinished_jobs_as_interrupted(server):
    async def restart():
        redis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
        running = await jobs.create(redis, "researcher", 60)
        await jobs.update(redis, running, 60, status="running")
        done = await jobs.create(redis, "researcher", 60)
        await jobs.update(redis, done, 60, status="done")
        marked = await jobs.mark_interrupted(redis, 60)                 # what the lifespan does at start-up
        return marked, (await jobs.get(redis, running))["status"], (await jobs.get(redis, done))["status"]

    assert asyncio.run(restart()) == (1, "interrupted", "done")


# ---------------------------------------------------------------- Redis is down

def test_without_redis_the_answer_is_503_and_no_money_is_spent():
    class Down:
        def pipeline(self, **kwargs):
            raise RedisConnectionError("refused")

    api.app.dependency_overrides[api.get_redis] = lambda: Down()
    agent = scripted([reply("ok")])
    client = client_for(agent)
    for path in ("/ask", "/ask/stream", "/jobs"):
        response = client.post(path, json=QUESTION, headers=KEY)
        assert response.status_code == 503 and response.headers["Retry-After"]
    assert agent.llm.calls == []


def test_a_cached_answer_needs_no_search(server):
    searches = []

    def search(args):
        searches.append(args.query)
        return ToolResult("[law/a#1] text", ["law/a#1"])

    client = client_for(scripted([reply(calls=[search_call()]), reply("Answer [law/a#1].")],
                                 tools={"search_corpus": search}))
    ask(client)
    assert ask(client).json()["sources"] == ["law/a#1"] and len(searches) == 1
