"""Client of the agent's model: one OpenAI-compatible interface (OpenRouter), settings from config.toml.

One call = the messages and the tool specs in, the model's message out (text and/or tool calls), with the tokens,
the price and the time. Timeouts, connection errors, 429 and 5xx of the model are retried with exponential backoff;
other errors (bad request, wrong key, unknown model) fail at once.

The client is asynchronous: while one request waits for the model, the server answers the others.
"""

import asyncio
import os
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"

RETRYABLE = (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)


def failure_kind(error: Exception) -> str:
    """A short name of a failed attempt, for the metrics."""
    kinds = ((openai.RateLimitError, "rate_limit_429"), (openai.APITimeoutError, "timeout"),
             (openai.APIConnectionError, "connection"), (openai.InternalServerError, "server_5xx"))
    return next((name for kind, name in kinds if isinstance(error, kind)), "other")


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str
    api_key_env: str | None = None
    temperature: float | None = None
    max_tokens: int = 800
    timeout_s: float = 30.0
    max_retries: int = 2
    price_in_per_1m: float = 0.0
    price_out_per_1m: float = 0.0


def load_config(path: Path = CONFIG_PATH) -> dict:
    """The whole config.toml as a dict; [llm] becomes an LLMConfig."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    data["llm"] = LLMConfig(**data["llm"])
    return data


def find_env() -> Path | None:
    """The .env of the repository, or None. Only this one: a .env outside the repository would be a hidden
    dependency on the folders around it."""
    env = ROOT / ".env"
    return env if env.exists() else None


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str          # raw JSON text, as the model wrote it: validated by the agent, not here


@dataclass(frozen=True)
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 1

    def as_message(self) -> dict:
        """The reply as an assistant message for the history of the conversation."""
        message: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls]
        return message


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.on_attempt = None          # on_attempt(failure kind or None): the server counts attempts and failures
        key = "not-needed"
        if config.api_key_env:
            env = find_env()
            if env:
                load_dotenv(env)
            key = os.getenv(config.api_key_env)
            if not key:
                raise SystemExit(f"{config.api_key_env} is missing: copy .env.example to .env and set it")
        # max_retries=0: the retries are ours, so that every attempt is counted in Reply.attempts
        self._client = AsyncOpenAI(base_url=config.base_url, api_key=key, timeout=config.timeout_s, max_retries=0)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, on_token=None) -> Reply:
        """One reply of the model. With `on_token` (an async function) the reply is streamed and every piece of its
        text is handed over as it arrives; the returned Reply is the same as without streaming."""
        c = self.config
        extra = {} if c.temperature is None else {"temperature": c.temperature}
        if tools:
            extra["tools"] = tools
        start = time.perf_counter()
        sent = False                    # once the reader has seen text, a retry would repeat it

        async def forward(piece: str) -> None:
            nonlocal sent
            sent = True
            await on_token(piece)

        request = {"model": c.model, "messages": messages, "max_tokens": c.max_tokens, **extra}
        for attempt in range(1, c.max_retries + 2):
            try:
                if on_token is None:
                    content, calls, finish, usage = await self._complete(request)
                else:
                    content, calls, finish, usage = await self._stream(request, forward)
            except RETRYABLE as e:
                self._report(failure_kind(e))
                if attempt > c.max_retries or sent:
                    raise
                await asyncio.sleep(2 ** (attempt - 1))         # 1 s, 2 s, ...
                continue
            except Exception as e:                              # a wrong key, a broken stream: not retried
                self._report(failure_kind(e))
                raise
            self._report(None)
            tokens_in = usage.prompt_tokens if usage else 0
            tokens_out = usage.completion_tokens if usage else 0
            return Reply(content=content, tool_calls=calls, finish_reason=finish,
                         input_tokens=tokens_in, output_tokens=tokens_out,
                         cost_usd=(tokens_in * c.price_in_per_1m + tokens_out * c.price_out_per_1m) / 1_000_000,
                         latency_s=time.perf_counter() - start, attempts=attempt)
        raise AssertionError("unreachable")

    def _report(self, failure: str | None) -> None:
        if self.on_attempt:
            self.on_attempt(failure)

    async def _complete(self, request: dict):
        """(text, tool calls, finish reason, usage) of a reply received in one piece."""
        r = await self._client.chat.completions.create(**request)
        message = r.choices[0].message
        calls = [ToolCall(id=t.id, name=t.function.name, arguments=t.function.arguments or "")
                 for t in (message.tool_calls or [])]
        return message.content or "", calls, r.choices[0].finish_reason, r.usage

    async def _stream(self, request: dict, on_token):
        """The same from a stream. A tool call arrives in pieces that carry its index; the usage comes in a last
        chunk without choices. Leaving the `async with` closes the connection, also when the request is cancelled."""
        stream = await self._client.chat.completions.create(**request, stream=True,
                                                            stream_options={"include_usage": True})
        content, calls, finish, usage = [], {}, None, None
        async with stream:
            async for chunk in stream:
                usage = chunk.usage or usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    content.append(choice.delta.content)
                    await on_token(choice.delta.content)
                for part in choice.delta.tool_calls or []:
                    call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                    call["id"] = part.id or call["id"]
                    if part.function:
                        call["name"] = part.function.name or call["name"]
                        call["arguments"] += part.function.arguments or ""
                finish = choice.finish_reason or finish
        if finish in (None, "error"):
            raise RuntimeError(f"the stream of the model broke off (finish_reason={finish})")
        return "".join(content), [ToolCall(**calls[i]) for i in sorted(calls)], finish, usage

    async def close(self) -> None:
        """Close the HTTP connections (the server calls it on shutdown)."""
        await self._client.close()


def describe(config: LLMConfig) -> str:
    """One line for the console before a paid run: which model, where, with which key variable."""
    return f"model {config.model} | {config.base_url} | key from {config.api_key_env}"
