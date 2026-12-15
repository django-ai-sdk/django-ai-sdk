from __future__ import annotations

import contextvars
import dataclasses
import inspect
import re
from typing import TYPE_CHECKING, Any

from django.utils.text import slugify
from django.utils.translation import gettext_lazy
from haystack import component
from haystack.components.agents.state.state import replace_values
from haystack.components.agents.utils import _record_llm_usage
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    StreamingCallbackT,
    StreamingChunk,
)
from haystack.tracing import tracer as haystack_tracer

from django_ai_sdk.agents.registry import registered_agent_classes, registry
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.common import prompt
from django_ai_sdk.errors import NotFound
from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

from .tool_agent import (
    SKIPPED_META_KEY,
    STREAMED_META_KEY,
    ToolAgent,
    default_hooks,
)

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from haystack.components.agents import Agent as HaystackAgent
    from haystack.components.agents.state.state import State

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.oversight.guard.request import TurnRequest

logger = get_logger(__name__)

UNGUARDABLE = gettext_lazy(
    "This task cannot be delegated here: it could not be checked. Answer without it."
)

SUBAGENT_CHANNEL = "subagent"

SUBAGENT_META_KEY = "django_ai_sdk.subagent"
SUBAGENT_NAME_TAG = "django_ai_sdk.subagent.name"
SUBAGENT_ID_TAG = "django_ai_sdk.subagent.id"

_build_chain: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "_subagent_build_chain",
    default=(),
)


def subagent_key(agent: type[Agent] | Agent) -> str:
    """A class by its path, an instance by its agent_id (a RuntimeAgent: its row)."""
    if isinstance(agent, type):
        return f"{agent.__module__}.{agent.__qualname__}"
    return agent.agent_id


def find_registered_agent(name_or_id: str) -> type[Agent] | None:
    if (registered := registry.get(name_or_id)) is not None:
        return type(registered)
    return next((cls for cls in registered_agent_classes() if cls.name == name_or_id), None)


async def resolve_subagent(agent: str | type[Agent] | Agent) -> type[Agent] | Agent | None:
    """None for a string that names no agent, or an inactive runtime agent."""
    if not isinstance(agent, str):
        if isinstance(agent, type) or agent.config is None or agent.config.active:
            return agent
        logger.info("Skipping subagent %r: it is not active", agent.agent_id)
        return None
    if (registered := find_registered_agent(agent)) is not None:
        return registered
    try:
        return await AgentService.get(agent)
    except NotFound:
        logger.warning("Skipping subagent %r: no agent has this id or name", agent)
        return None


def subagent_tool_name(agent: type[Agent] | Agent) -> str:
    base = getattr(agent, "name", "") or ""
    slug = slugify(base).replace("-", "_")
    if slug:
        return slug
    cls = agent if isinstance(agent, type) else type(agent)
    return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()


FINAL_PROMPT = prompt("""\
    You are not able to continue due to agent limitations. 
    Write your final response now, from what you have already gathered above. 
    Do not ask for more tools.
""")

_PARTIAL_HEADER = "The run was cut short before a response was finished."


def _is_usable_final_response(message: Any) -> bool:
    return (
        message is not None
        and message.is_from(ChatRole.ASSISTANT)
        and bool(getattr(message, "text", None))
        and not message.tool_calls
    )


def _final_response(messages: list[ChatMessage]) -> str:
    last = messages[-1] if messages else None
    return last.text or "" if last is not None and _is_usable_final_response(last) else ""


def _tool_line(tool_call: Any) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in (tool_call.arguments or {}).items())
    return f"{tool_call.tool_name}({args})"


def _digest(messages: list[ChatMessage]) -> str:
    limit = resolve_setting("AI_SDK_SUBAGENT_DIGEST_LIMIT", 6000)
    budget = limit if isinstance(limit, int) and limit > 0 else None

    results = {
        result.origin.id: result
        for message in messages
        for result in (message.tool_call_results or [])
        if not message.meta.get(SKIPPED_META_KEY)
    }

    blocks: list[str] = []
    for message in messages:
        for call in message.tool_calls or []:
            result = results.get(call.id)
            if result is None:
                continue
            body = result.result if isinstance(result.result, str) else str(result.result)
            if budget is not None:
                if budget <= 0:
                    break
                if len(body) > budget:
                    body = body[:budget] + " …"
                budget -= len(body)
            blocks.append(f"{_tool_line(call)}\n→ {body}")

    if not blocks:
        return ""
    return "\n\n".join([_PARTIAL_HEADER, *blocks])


def subagent_response(messages: list[ChatMessage] | None) -> str:
    """The subagent's written response, or else what its tools found."""
    messages = messages or []
    return (
        _final_response(messages)
        or _digest(messages)
        or (
            "The sub-task could not be completed and produced no usable findings. "
            "Tell the user the work is unfinished."
        )
    )


def _answered(text: str) -> dict[str, Any]:
    reply = ChatMessage.from_assistant(text)
    return {"messages": [reply], "last_message": reply}


def _tag_subagent(chunk: StreamingChunk, name: str) -> StreamingChunk:
    return dataclasses.replace(chunk, meta={**chunk.meta, SUBAGENT_META_KEY: name})


def _tool_chunks_only(
    callback: StreamingCallbackT | None,
    *,
    name: str = "",
    async_sink: bool = True,
    seen: set[str] | None = None,
) -> StreamingCallbackT | None:
    """Haystack streams a result before after_tool hooks mask it, so the subagent's own guard
    masks it here.
    """
    if callback is None:
        return None

    def record(chunk: StreamingChunk) -> None:
        if seen is not None and chunk.tool_call_result:
            seen.add(chunk.tool_call_result.origin.id or "")

    if async_sink:
        from django_ai_sdk.oversight.plugin import mask_streamed_result

        async def filtered(chunk: StreamingChunk) -> None:
            if chunk.tool_calls:
                calls = [
                    dataclasses.replace(c, arguments=None) for c in chunk.tool_calls if c.tool_name
                ]
                if not calls:
                    return
                chunk = dataclasses.replace(chunk, tool_calls=calls)
            elif not chunk.tool_call_result:
                return
            record(chunk)
            result = callback(_tag_subagent(await mask_streamed_result(chunk), name))
            if inspect.isawaitable(result):
                await result

    else:

        def filtered(chunk: StreamingChunk) -> None:
            if chunk.tool_calls or chunk.tool_call_result:
                record(chunk)
                callback(_tag_subagent(chunk, name))

    return filtered


def get_answered_ids(messages: list[ChatMessage]) -> set[str]:
    return {result.origin.id or "" for m in messages for result in m.tool_call_results or []}


def _handoff_context(messages: list[ChatMessage]) -> list[ChatMessage]:
    answered = get_answered_ids(messages)
    return [
        message
        for message in messages
        if not message.is_from(ChatRole.SYSTEM)
        and all(call.id in answered for call in message.tool_calls or [])
    ]


def _unstreamed_results(result: dict[str, Any], seen: set[str]) -> list[StreamingChunk]:
    chunks = []
    for message in result.get("messages") or []:
        if message.meta.get(STREAMED_META_KEY):
            continue
        for tool_result in message.tool_call_results or []:
            origin_id = tool_result.origin.id or ""
            if origin_id in seen:
                continue
            seen.add(origin_id)
            chunks.append(StreamingChunk(content="", index=0, tool_call_result=tool_result))
    return chunks


class FinalResponseHook:
    allowed_hook_points = ["after_run"]

    def __init__(self, generator: Any) -> None:
        self.generator = generator

    def _pending(self, state: State) -> list[ChatMessage] | None:
        messages = list(state.data.get("messages") or [])
        last = messages[-1] if messages else None
        return None if _is_usable_final_response(last) else messages

    def _accept(
        self, state: State, messages: list[ChatMessage], replies: list[ChatMessage]
    ) -> None:
        _record_llm_usage(state=state, llm_messages=replies)
        if replies and _is_usable_final_response(replies[0]):
            state.set("messages", [*messages, replies[0]], handler_override=replace_values)

    def run(self, state: State) -> None:
        if (messages := self._pending(state)) is None:
            return
        try:
            replies = self.generator.run(messages=[*messages, ChatMessage.from_user(FINAL_PROMPT)])
            self._accept(state, messages, replies.get("replies") or [])
        except Exception as exc:
            logger.warning("Subagent could not synthesize a final response: %s", exc)

    async def run_async(self, state: State) -> None:
        if (messages := self._pending(state)) is None:
            return
        try:
            replies = await self.generator.run_async(
                messages=[*messages, ChatMessage.from_user(FINAL_PROMPT)]
            )
            self._accept(state, messages, replies.get("replies") or [])
        except Exception as exc:
            logger.warning("Subagent could not reach a final response: %s", exc)


def _with_final_response(hooks: dict[str, list[Any]], generator: Any) -> dict[str, list[Any]]:
    return {**hooks, "after_run": [*hooks.get("after_run", []), FinalResponseHook(generator)]}


@component
class SubagentStreamFilter:
    def __init__(
        self,
        agent: Any,
        name: str = "",
        *,
        subagent: Agent | None = None,
        thread_id: str = "",
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> None:
        self._agent = agent
        self.name = name
        self.agent_id = subagent.agent_id if subagent is not None else ""
        self._subagent = subagent
        self._thread_id = thread_id
        self._user = user

    def receipt_keys(self) -> dict[str, tuple[str, ...]]:
        from django_ai_sdk.receipts import receipt_keys

        return receipt_keys(getattr(self._agent, "tools", None))

    def _build_turn(self) -> TurnRequest:
        from django_ai_sdk.oversight.guard import current_guard
        from django_ai_sdk.oversight.guard.request import TurnRequest

        outer = current_guard()
        return TurnRequest(
            agent=self._subagent,
            channel=outer.channel if outer is not None else SUBAGENT_CHANNEL,
            user=self._user,
            thread_id=self._thread_id or None,
            read_answer=subagent_response,
            on_tool_results=outer.on_tool_results if outer is not None else None,
        )

    def _span(self) -> Any:
        return haystack_tracer.trace(
            "django_ai_sdk.subagent.run",
            tags={SUBAGENT_NAME_TAG: self.name, SUBAGENT_ID_TAG: self.agent_id},
        )

    @component.output_types(messages=list[ChatMessage], last_message=ChatMessage)
    def run(
        self,
        messages: list[ChatMessage],
        streaming_callback: StreamingCallbackT | None = None,
        task: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        from django_ai_sdk.oversight.plugin import needs_own_turn_sync, run_without_own_turn_sync

        turn = self._build_turn()
        if needs_own_turn_sync(turn):
            return _answered(str(UNGUARDABLE))
        context = _handoff_context(messages)
        seen = get_answered_ids(context)
        with self._span():
            result = run_without_own_turn_sync(
                self._agent,
                context,
                turn=turn,
                streaming_callback=_tool_chunks_only(
                    streaming_callback, name=self.name, async_sink=False, seen=seen
                ),
                task=task,
                **kwargs,
            )
        self._flush(result, seen, streaming_callback)
        return result

    def _flush(
        self,
        result: dict[str, Any],
        seen: set[str],
        callback: StreamingCallbackT | None,
    ) -> None:
        if callback is None:
            return
        for chunk in _unstreamed_results(result, seen):
            callback(_tag_subagent(chunk, self.name))

    @component.output_types(messages=list[ChatMessage], last_message=ChatMessage)
    async def run_async(
        self,
        messages: list[ChatMessage],
        streaming_callback: StreamingCallbackT | None = None,
        task: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        from django_ai_sdk.oversight.plugin import needs_own_turn, run_with_oversight

        turn = self._build_turn()
        context = _handoff_context([] if await needs_own_turn(turn) else messages)
        seen = get_answered_ids(context)
        with self._span():
            result = await run_with_oversight(
                self._agent,
                context,
                turn=turn,
                streaming_callback=_tool_chunks_only(streaming_callback, name=self.name, seen=seen),
                task=task,
                **kwargs,
            )
        await self._aflush(result, seen, streaming_callback)
        return result

    async def _aflush(
        self,
        result: dict[str, Any],
        seen: set[str],
        callback: StreamingCallbackT | None,
    ) -> None:
        if callback is None:
            return
        for chunk in _unstreamed_results(result, seen):
            sent = callback(_tag_subagent(chunk, self.name))
            if inspect.isawaitable(sent):
                await sent


async def build_subagent(
    entry: type[Agent] | Agent,
    thread_id: str = "",
    user: AbstractBaseUser | AnonymousUser | None = None,
    *,
    max_tool_calls: int | None = None,
) -> tuple[HaystackAgent, Agent] | None:
    """Build a bare Haystack Agent from an SDK Agent class or instance, and return both.

    None for a cyclic graph.
    """
    path = subagent_key(entry)
    chain = _build_chain.get()
    if path in chain:
        logger.error(
            f"Cyclic subagent delegation detected: {' -> '.join(chain)} -> {path}. "
            f"Skipping {subagent_tool_name(entry)!r}."
        )
        return None

    token = _build_chain.set((*chain, path))
    try:
        subagent = entry() if isinstance(entry, type) else entry
        tools = await subagent.get_tools(thread_id=thread_id, user=user)
        llm = subagent.get_llm()
        agent = ToolAgent.build_agent(
            llm,
            tools,
            await subagent.get_turn_prompt(thread_id or "", user),
            user_prompt=prompt("""\
                This is a task delegated to you by your coordinator.
                Complete it to the best of your ability using your tools,
                then reply with a concise summary.
                
                Task: {{task}}
            """),
            required_variables=["task"],
            max_agent_steps=subagent.max_agent_steps,
            hooks=_with_final_response(default_hooks(subagent, max_tool_calls=max_tool_calls), llm),
            stream_subagent_tools=True,
        )
        return agent, subagent
    finally:
        _build_chain.reset(token)
