from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, overload

from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage as HaystackChatMessage
from haystack.dataclasses import ChatRole, ImageContent
from haystack.hooks.structured_output import StructuredOutputHook

from django_ai_sdk.generators import schema_kwargs
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

    from pydantic import BaseModel

    from django_ai_sdk.adapters.interfaces import T
    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.oversight.guard.request import TurnRequest

logger = get_logger(__name__)

ATTACHMENT_CONTEXT_META_KEY = "django_ai_sdk.attachment_context_at"
STRUCTURED_OUTPUT_KEY = "structured_output"

_native_schema_withheld: ContextVar[bool] = ContextVar(
    "django_ai_sdk.native_schema_withheld", default=False
)


@contextmanager
def withhold_native_schema() -> Generator[None]:
    """Runs inside the block keep the schema out of the generator's kwargs, for a provider that
    rejects it. StructuredOutputHook still checks the reply.
    """
    token = _native_schema_withheld.set(True)
    try:
        yield
    finally:
        _native_schema_withheld.reset(token)


def get_user_text(message: ChatMessage) -> str:
    hints = [a.context for a in message.attachments if a.context]
    return "\n\n".join([message.content, *hints]) if hints else message.content


def user_content(message: ChatMessage, text: str) -> str | None:
    hints = [a for a in message.attachments if a.context]
    parts = text.rsplit("\n\n", len(hints)) if hints else [text]
    return parts[0] if len(parts) == len(hints) + 1 else None


def get_user_message(message: ChatMessage) -> HaystackChatMessage:
    text = get_user_text(message)
    meta = {ATTACHMENT_CONTEXT_META_KEY: len(message.content)} if text != message.content else None
    images = [
        ImageContent(base64_image=a.data, mime_type=a.media_type)
        for a in message.attachments
        if a.data
    ]
    if not images:
        return HaystackChatMessage.from_user(text, meta=meta)
    return HaystackChatMessage.from_user(
        meta=meta, content_parts=[text, *images] if text else images
    )


def final_reply_text(produced: list[HaystackChatMessage]) -> str:
    """Correction turns leave earlier replies behind; only the last one is the answer."""
    texts = [m.text for m in produced if m.is_from(ChatRole.ASSISTANT) and m.text]
    return texts[-1] if texts else ""


def with_structured_output(
    hooks: dict[str, list[Any]] | None, schema: type[BaseModel]
) -> dict[str, list[Any]]:
    """Last on exit, so another on_exit hook that keeps the run going is heard first."""
    hooks = hooks or {}
    on_exit = [
        *hooks.get("on_exit", []),
        StructuredOutputHook(schema=schema, state_key=STRUCTURED_OUTPUT_KEY),
    ]
    return {**hooks, "on_exit": on_exit}


# Runs using a generator, by id: (how many, whether they opened its client).
_open_runs: dict[int, tuple[int, bool]] = {}


@asynccontextmanager
async def closing_opened_client(generator: Any) -> AsyncGenerator[None]:
    """A client opened here would outlive its loop under async_to_sync; one open before stays."""
    key = id(generator)
    runs, opened = _open_runs.get(key, (0, getattr(generator, "async_client", False) is None))
    _open_runs[key] = (runs + 1, opened)
    try:
        yield
    finally:
        runs, opened = _open_runs.pop(key)
        if runs > 1:
            _open_runs[key] = (runs - 1, opened)
        elif opened and getattr(generator, "async_client", None) is not None:
            await generator.close_async()


class Run:
    model: str | None = None
    instructions: str | None = None

    def __init__(
        self,
        generator: Any,
        *,
        model: str | None = None,
        instructions: str | None = None,
    ) -> None:
        self.generator = generator
        self.model = model
        self.instructions = instructions

    def get_messages(self, messages: list[ChatMessage]) -> list[HaystackChatMessage]:
        conversation = [m for m in messages if m.role in ("user", "assistant")]
        converted: list[HaystackChatMessage] = []
        for msg in conversation:
            if msg.role == "user":
                converted.append(get_user_message(msg))
            elif msg.role == "assistant":
                converted.append(HaystackChatMessage.from_assistant(msg.content))
        return converted

    @overload
    async def run(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        *,
        response_format: None = None,
        tools: list[Any] | None = None,
        max_agent_steps: int | None = None,
        hooks: dict[str, list[Any]] | None = None,
        request: TurnRequest | None = None,
    ) -> str | None: ...
    @overload
    async def run(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        *,
        response_format: type[T],
        tools: list[Any] | None = None,
        max_agent_steps: int | None = None,
        hooks: dict[str, list[Any]] | None = None,
        request: TurnRequest | None = None,
    ) -> T | None: ...

    async def run(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
        response_format: type[T] | None = None,
        *,
        tools: list[Any] | None = None,
        max_agent_steps: int | None = None,
        hooks: dict[str, list[Any]] | None = None,
        request: TurnRequest | None = None,
    ) -> T | str | None:
        """With `response_format`, a reply that does not fit gets two correction turns.

        Raises `Blocked` when the gate blocked the question or finish withheld the answer,
        and pydantic's `ValidationError` when the last reply still does not fit.
        """
        from django_ai_sdk.oversight.guard.request import TurnRequest
        from django_ai_sdk.oversight.plugin import run_with_oversight

        request = request or TurnRequest()
        request.answer_schema = response_format
        options: dict[str, Any] = {"hooks": hooks}
        if max_agent_steps is not None:
            options["max_agent_steps"] = max_agent_steps
        if response_format:
            options["hooks"] = with_structured_output(hooks, response_format)
            options["state_schema"] = {STRUCTURED_OUTPUT_KEY: {"type": dict}}
            request = replace(request, read_answer=request.read_answer or final_reply_text)
        agent = Agent(chat_generator=self.generator, tools=tools, **options)
        converted = self.get_messages(messages)
        if system_prompt:
            # A message, not the Agent's system_prompt, which Haystack renders as a template.
            converted = [HaystackChatMessage.from_system(system_prompt), *converted]
        native = (
            schema_kwargs(self.generator, response_format)
            if response_format and not _native_schema_withheld.get()
            else {}
        )
        schema = {"generation_kwargs": native} if native else {}
        async with closing_opened_client(self.generator):
            result = await run_with_oversight(agent, converted, turn=request, **schema)
        request.raise_if_blocked()
        replies = result.get("messages") or []
        if not response_format:
            return replies[-1].text if replies else None
        finished = request.finish_result
        if finished is not None and finished.changed:
            return response_format.model_validate_json(finished.text)
        structured = result.get(STRUCTURED_OUTPUT_KEY)
        if structured is not None:
            return response_format.model_validate(structured)
        text = replies[-1].text if replies else None
        if not text:
            logger.warning(
                "No %s in the reply (finish_reason=%s)",
                response_format.__name__,
                replies[-1].meta.get("finish_reason") if replies else None,
            )
            return None
        return response_format.model_validate_json(text)


__all__ = ["Run", "get_user_message", "get_user_text", "user_content"]
