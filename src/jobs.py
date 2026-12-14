"""Long questions answered in the background: the state of every job is in Redis.

The work itself runs inside the server process (FastAPI BackgroundTasks). A restart therefore loses the running work,
but not the job: at start-up every unfinished job is marked "interrupted", so a client never waits for a job nobody is
doing. A queue with a separate worker would survive a restart, at the price of one more process and of making every
step safe to repeat; a question of a researcher takes seconds and is cheap to ask again, so it is not worth it here.
"""

import json
import uuid

UNFINISHED = "jobs:unfinished"          # the ids of the jobs that are queued or running


async def create(redis, user: str, ttl: int) -> str:
    job_id = uuid.uuid4().hex
    job = {"job_id": job_id, "user": user, "status": "queued", "result": None, "error": None}
    await redis.set(f"job:{job_id}", json.dumps(job), ex=ttl)
    await redis.sadd(UNFINISHED, job_id)
    return job_id


async def get(redis, job_id: str) -> dict | None:
    raw = await redis.get(f"job:{job_id}")
    return json.loads(raw) if raw else None


async def update(redis, job_id: str, ttl: int, **changes) -> None:
    job = await get(redis, job_id)
    if job is None:                     # expired
        await redis.srem(UNFINISHED, job_id)
        return
    job.update(changes)
    await redis.set(f"job:{job_id}", json.dumps(job, ensure_ascii=False), ex=ttl)
    if job["status"] not in ("queued", "running"):
        await redis.srem(UNFINISHED, job_id)


async def mark_interrupted(redis, ttl: int) -> int:
    """Called at start-up: whatever is still unfinished belonged to the previous process. Assumes one server process
    per Redis. Returns how many jobs were marked."""
    left = list(await redis.smembers(UNFINISHED))
    for job_id in left:
        await update(redis, job_id, ttl, status="interrupted",
                     error="The server was restarted before the job finished. Please send the question again.")
    return len(left)
