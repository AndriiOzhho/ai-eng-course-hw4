"""Limits of one API key, counted in Redis: requests per minute and money per day.

A limit on requests protects the service; it does not protect the budget, because a short question and a long one
count the same while the money goes by tokens. Hence the second limit, in dollars.
"""

import time
from datetime import datetime, timedelta, timezone


async def take_request(redis, key_id: str, per_minute: int) -> int | None:
    """Count one request in the current minute. None if it is allowed, otherwise the seconds until the next window.

    INCR and EXPIRE go in one transaction (MULTI): with a separate EXPIRE a crash between the two would leave a counter
    that never expires, and the key would stay blocked for good."""
    now = time.time()
    counter = f"rate:{key_id}:{int(now // 60)}"
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incr(counter)
        pipe.expire(counter, 60)
        count, _ = await pipe.execute()
    return None if count <= per_minute else 60 - int(now) % 60


async def reserve(redis, key_id: str, amount: float, daily: float) -> str | None:
    """Set `amount` dollars aside from today's budget of the key, before the model is called. Returns the name of the
    day's counter for settle(), or None if the budget does not have that much left.

    The price of a request is known only after it, so the most it may cost is taken first: twenty requests at once
    cannot all pass on the strength of the same remaining cent."""
    counter = f"budget:{key_id}:{datetime.now(timezone.utc):%Y-%m-%d}"
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incrbyfloat(counter, amount)
        pipe.expire(counter, 2 * 24 * 3600)
        total, _ = await pipe.execute()
    if float(total) > daily + 1e-9:
        await redis.incrbyfloat(counter, -amount)
        return None
    return counter


async def settle(redis, counter: str, reserved: float, spent: float) -> None:
    """Replace the reserved amount with what the request really cost."""
    await redis.incrbyfloat(counter, spent - reserved)


def seconds_to_next_day() -> int:
    """For Retry-After of a spent budget: the counters are per day of UTC."""
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int((midnight - now).total_seconds()) + 1
