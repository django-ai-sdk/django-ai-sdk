from __future__ import annotations

import asyncio
import contextlib
import contextvars
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from asgiref.sync import sync_to_async
from django.utils import timezone

from django_ai_sdk.common import last_user_message, last_user_text
from django_ai_sdk.errors import Blocked
from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.agents import agent_key, declared_policy, fingerprint, turn_channel
from django_ai_sdk.oversight.calls import settled
from django_ai_sdk.oversight.conf import is_enabled, setting, validate_retention
from django_ai_sdk.oversight.content import as_source
from django_ai_sdk.oversight.guard import stages
from django_ai_sdk.oversight.guard.judging import Answered, Matched
from django_ai_sdk.oversight.guard.masking import TurnMasks
from django_ai_sdk.oversight.guard.notices import TurnNotices, merge_restrict
from django_ai_sdk.oversight.policy import Policy, ResolvedPolicy, default_fail_mode
from django_ai_sdk.oversight.recording import record_turn
from django_ai_sdk.oversight.registry import get_resolved_policy, policy_name
from django_ai_sdk.oversight.types import (
    Capture,
    HistoryItem,
    Outcome,
    Stage,
    ToolCall,
    TurnContext,
    join_error,
    worst_outcome,
)
from django_ai_sdk.utils import scoped

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterable

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from pydantic import BaseModel

    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.oversight.guard.stages import StageResult

logger = get_logger(__name__)

_unguarded: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "django_ai_sdk_oversight_unguarded", default=False
)
_current: contextvars.ContextVar[TurnGuard | None] = contextvars.ContextVar(
    "django_ai_sdk_oversight_guard", default=None
)
_watched: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "django_ai_sdk_oversight_watched", default=None
)


def unguarded() -> contextlib.AbstractContextManager[None]:
    return scoped(_unguarded, True)


def is_unguarded() -> bool:
    return _unguarded.get()


@contextlib.contextmanager
def watching_turns() -> Generator[list[str]]:
    opened: list[str] = []
    with scoped(_watched, opened):
        yield opened


def note_opened(guard: TurnGuard) -> None:
    if (opened := _watched.get()) is not None:
        opened.append(guard.id)


def guarding(guard: TurnGuard | None) -> contextlib.AbstractContextManager[None]:
    """Make `guard` current for tool hooks and get_tools(). Tasks inherit it."""
    return scoped(_current, guard if guard is not None and guard.active else None)


@contextlib.asynccontextmanager
async def closing_turn(guard: TurnGuard, *, keep_open: bool = False) -> AsyncGenerator[None]:
    """A disconnect is recorded as "disconnected"; `Blocked` is not an error. With
    `keep_open` the guard closes only on an exception.
    """
    try:
        yield
    except BaseException as exc:
        if isinstance(exc, Blocked):
            await guard.close()
        elif isinstance(exc, GeneratorExit | asyncio.CancelledError):
            await guard.close(error="disconnected")
        else:
            await guard.close(error=type(exc).__name__)
        raise
    if not keep_open:
        await guard.close()


@contextlib.asynccontextmanager
async def guard_turn(
    agent: Any,
    *,
    channel: str | None,
    user: AbstractBaseUser | AnonymousUser | None = None,
    thread_id: str | None = None,
    messages: list[ChatMessage] | None = None,
    input: str | None = None,
    oversight: type[Policy] | str | Literal[False] | None = None,
    keep_open: bool = False,
) -> AsyncGenerator[TurnGuard | None]:
    """Run the block under a turn of `agent`, current for its tool hooks, closed when it ends.

    Yields the turn's guard, or None without a turn of its own: no `agent`, oversight off, no
    policy, or an outer turn with the same policy, which the block then joins.
    """
    if oversight is False:
        with guarding(None), settled():
            yield None
        return
    guard = await _open_own_guard(
        agent,
        channel=channel,
        user=user,
        thread_id=thread_id,
        messages=messages,
        input=input,
        oversight=oversight,
    )
    if guard is None:
        with settled_outside_a_turn():
            yield None
        return
    async with closing_turn(guard, keep_open=keep_open):
        with guarding(guard):
            yield guard


async def _open_own_guard(agent: Any, **opening: Any) -> TurnGuard | None:
    if agent is None:
        return None
    outer = current_guard()
    guard = await TurnGuard._start(agent, **opening)
    if not guard.active or joins_turn(outer, guard.resolved.name):
        return None
    if outer is not None:
        guard.parent_turn_id = outer.id
        guard.actor_id = guard.actor_id or outer.actor_id
        if outer.restrict is not None:
            guard.restrict = merge_restrict(guard.restrict, outer.restrict)
    note_opened(guard)
    return guard


def joins_turn(outer: TurnGuard | None, policy_name: str) -> bool:
    return outer is not None and outer.policy is not None and outer.policy.name == policy_name


def settled_outside_a_turn() -> contextlib.AbstractContextManager[None]:
    return settled() if current_guard() is None else contextlib.nullcontext()


def current_guard() -> TurnGuard | None:
    """The open guard this code runs under. A task that outlived its turn gets None."""
    guard = _current.get()
    return guard if guard is not None and not guard._closed else None


def outlived_turn() -> bool:
    """True under a closed guard; its tool calls are blocked."""
    guard = _current.get()
    return guard is not None and guard._closed


HISTORY_TURNS = 12


@dataclass
class Usage:
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def add(self, model: str | None, prompt: int | None, completion: int | None) -> None:
        self.model = self.model or (model or "")
        if prompt is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + prompt
        if completion is not None:
            self.completion_tokens = (self.completion_tokens or 0) + completion


@dataclass
class TurnRecordState:
    row_written: bool = False
    answer_ids: list[str] = field(default_factory=list)
    matches_saved: int = 0


@dataclass
class TurnGuard:
    """Opened by `open_turn`; inert unless `active`."""

    active: bool = False
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    policy: ResolvedPolicy | None = None
    channel: str = ""
    context: TurnContext = field(default_factory=TurnContext)
    agent_fingerprint: str = ""
    thread_id: str = ""
    user_message_id: str = ""
    message_id: str = ""
    actor_id: str = ""
    answered: list[Answered] = field(default_factory=list)
    matched: list[Matched] = field(default_factory=list)
    restrict: list[str] | None = None
    blocked_calls: dict[str, str] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    created_at: Any = None
    error: str = ""
    run_error: str = ""
    recording: bool = True
    too_long: bool = False
    blocked: bool = False
    gated: bool = False
    original_input: str = ""
    original_output: str = ""
    finish_result: StageResult | None = None
    parent_turn_id: str = ""
    on_tool_results: Callable[[list[Any]], Awaitable[None]] | None = None
    started_at: float = field(default_factory=time.perf_counter)
    _closed: bool = False
    _lens_errored: dict[str, bool] = field(default_factory=dict)
    policy_unloaded: bool = False
    record: TurnRecordState = field(default_factory=TurnRecordState)
    masks: TurnMasks = field(init=False, repr=False)
    notices: TurnNotices = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.masks = TurnMasks(self)
        self.notices = TurnNotices(self)

    @property
    def resolved(self) -> ResolvedPolicy:
        """The policy; read it only when `active`."""
        assert self.policy is not None
        return self.policy

    def note_error(self, error: str) -> None:
        """Add `error` to the turn's errors. Never put content in it."""
        self.error = join_error(self.error, error)

    def block(self, error: str = "") -> None:
        if not self.active:
            return
        self.blocked = True
        self.note_error(error)

    def set_history(self, earlier: list[ChatMessage]) -> None:
        self.context.history = [
            HistoryItem(role=m.role, content=m.content or "")
            for m in earlier
            if m.role in {"user", "assistant"} and m.content
        ][-HISTORY_TURNS:]

    def set_sources(self, sources: Iterable[Any], *, seeded: Iterable[Any] = ()) -> None:
        if not self.active:
            return
        seeded_keys = {s if isinstance(s, str) else as_source(s).key for s in seeded}
        fresh = [as_source(s) for s in sources]
        for source in fresh:
            source.seeded = source.seeded or (bool(source.key) and source.key in seeded_keys)
        self.context.sources = fresh

    def allows_tool(self, name: str) -> bool:
        """`restrict` None keeps all tools, [] removes all."""
        return self.restrict is None or (bool(self.restrict) and name not in self.restrict)

    def add_tool_call(self, call: ToolCall | dict[str, Any]) -> None:
        if not self.active:
            return
        call = call if isinstance(call, ToolCall) else ToolCall.model_validate(call)
        for index, existing in enumerate(self.context.tool_calls):
            if call.id and existing.id == call.id:
                update = {k: v for k, v in call.model_dump().items() if v is not None and v != ""}
                update["error"] = existing.error or call.error
                self.context.tool_calls[index] = existing.model_copy(update=update)
                return
        self.context.tool_calls.append(call)

    def add_usage(self, model: str | None, prompt: int | None, completion: int | None) -> None:
        if self.active:
            self.usage.add(model, prompt, completion)

    def add_text(self, chunk: str) -> None:
        if self.active and chunk:
            self.context.output += chunk

    def keep_answers(self, answered: list[Answered]) -> None:
        for item in answered:
            self.answered.append(item)
            if item.about_turn:
                self._lens_errored[item.lens.name] = item.errored
                self.context.answers[item.lens.name] = item.answer

    @property
    def fails_closed(self) -> bool:
        return self.policy is None or self.policy.fails_closed

    def record_stage_error(self, error: str, *, block_turn: bool) -> bool:
        """True when failing closed; `block_turn` then blocks the turn."""
        logger.exception("Oversight: {} in turn {}", error, self.id)
        self.note_error(error)
        if self.fails_closed and block_turn:
            self.blocked = True
        return self.fails_closed

    def errored_lenses(self) -> set[str]:
        return {name for name, errored in self._lens_errored.items() if errored}

    def record_other_text_findings(
        self, stage: Stage, answered: list[Answered], matched: list[Matched]
    ) -> list[Matched]:
        seen = {(o.lens.name, o.stage) for o in self.answered if o.on_other_text}
        for item in answered:
            found = (item.answer.ok and item.answer.value) or item.errored
            if found and (item.lens.name, stage) not in seen:
                seen.add((item.lens.name, stage))
                answer = item.answer.model_copy(update={"spans": []})
                self.answered.append(
                    Answered(item.lens, stage, answer, item.failed, on_other_text=True)
                )
        recorded = {(m.rule.name, m.stage) for m in self.matched if m.on_other_text}
        added: list[Matched] = []
        for match in matched:
            if (match.rule.name, stage) not in recorded:
                recorded.add((match.rule.name, stage))
                added.append(
                    Matched(match.rule, stage, match.acted, on_other_text=True, failed=match.failed)
                )
        self.matched.extend(added)
        return added

    @property
    def outcome(self) -> Outcome:
        blocked = [Outcome.BLOCKED] if self.too_long or self.blocked else []
        return worst_outcome(*blocked, *(m.outcome() for m in self.matched))

    @property
    def report_outcome(self) -> Outcome:
        """The outcome had every matched rule been enforced."""
        blocked = [Outcome.BLOCKED] if self.too_long or self.blocked else []
        return worst_outcome(*blocked, *(m.outcome(report=True) for m in self.matched))

    async def write_ahead(self) -> None:
        """Runs once and never raises; if it fails, close writes the whole turn."""
        if not self.active or self._closed or self.record.row_written or not self.recording:
            return
        try:
            await sync_to_async(record_turn)(self, closing=False)
        except Exception:
            logger.exception("Oversight could not write turn {} ahead; close writes it", self.id)

    @classmethod
    async def _start(
        cls,
        agent: Any,
        *,
        channel: str | None = None,
        user: AbstractBaseUser | AnonymousUser | None = None,
        thread_id: str | None = None,
        messages: list[ChatMessage] | None = None,
        input: str | None = None,
        oversight: type[Policy] | str | Literal[False] | None = None,
    ) -> TurnGuard:
        """`oversight` overrides the agent's policy; False or "" opens no turn. A policy that
        fails to load blocks every stage, or under FAIL_MODE "open" runs unguarded.
        """
        if input is None:
            input = last_user_text(messages or [])
        inert = cls(context=TurnContext(input=input))
        if oversight in (False, "") or is_unguarded() or not is_enabled():
            return inert

        opening = {
            "agent": agent,
            "channel": turn_channel(channel),
            "user": user,
            "thread_id": thread_id,
            "messages": messages,
            "input": input,
        }
        name = ""
        try:
            name = policy_name(oversight) if oversight else ""
            if not name:
                name = (await declared_policy(agent, channel=channel, user=user))[0]
        except Exception:
            logger.exception("Oversight could not choose a policy for {!r}", agent_key(agent))
            return cls.blocking_all(name="", error="policy could not be chosen", **opening)
        if not name:
            return inert
        try:
            resolved = await get_resolved_policy(name)
        except Exception:
            logger.exception("Oversight policy {!r} could not be loaded", name)
            resolved = None
        if resolved is None:
            return cls.blocking_all(name=name, error="policy could not be loaded", **opening)
        return cls.under_policy(resolved, **opening)

    @classmethod
    def under_policy(
        cls,
        policy: ResolvedPolicy,
        *,
        agent: Any,
        channel: str,
        user: Any,
        thread_id: str | None,
        messages: list[ChatMessage] | None,
        input: str,
    ) -> TurnGuard:
        messages = messages or []
        user_pk = getattr(user, "pk", None)
        guard = cls(
            active=True,
            policy=policy,
            channel=channel,
            thread_id=str(thread_id or ""),
            actor_id="" if user_pk is None else str(user_pk),
            created_at=timezone.now(),
            original_input=input,
        )
        guard.context = TurnContext(
            turn_id=guard.id,
            thread_id=guard.thread_id,
            channel=channel,
            agent_id=agent_key(agent),
            agent_name=str(getattr(agent, "name", "") or type(agent).__name__),
            input=input,
        )
        guard.set_history(messages[:-1])
        guard.agent_fingerprint = fingerprint(agent)
        return guard

    @classmethod
    def blocking_all(cls, *, name: str, error: str, **opening: Any) -> TurnGuard:
        if default_fail_mode() == "open":
            logger.error(
                "Oversight runs a turn of {!r} unguarded: its {} (FAIL_MODE is open)",
                agent_key(opening["agent"]),
                error,
            )
            return cls(context=TurnContext(input=opening["input"]))
        try:
            guard = cls.under_policy(_blocking_policy(name), **opening)
        except Exception:
            logger.exception("Oversight could not open a blocking turn")
            guard = cls(active=True, policy=_blocking_policy(name), _closed=True)
        guard.policy_unloaded = True
        guard.blocked = True
        guard.note_error(error)
        logger.error(
            "Oversight blocks a turn of {!r}: its {}",
            agent_key(opening["agent"]),
            error,
        )
        return guard

    async def gate(
        self, messages: list[ChatMessage] | None = None, *, history: bool = True
    ) -> StageResult:
        """Judge the question before the model sees it, then write the turn ahead.

        With `messages`, first the history before their last user message, as `gate_history`
        does; a masked question is written back into that message.
        """
        question = None
        if messages is not None:
            question = last_user_message(messages)
            earlier = [m for m in messages if m is not question]
            checked = await self.gate_history(earlier, question, history=history)
            if checked.blocked:
                return checked
        result = await stages.judge_question(self)
        self.gated = True
        await self.write_ahead()
        if result.changed and question is not None:
            question.content = result.text
        return result

    async def gate_history(
        self,
        earlier: list[ChatMessage],
        question: ChatMessage | None = None,
        *,
        history: bool = True,
    ) -> StageResult:
        """Judge history the server did not store itself. Call before `gate()`."""
        return await stages.judge_history(self, earlier, question, history=history)

    async def tool_call(self, call: ToolCall) -> str | None:
        """Judge one tool call. Returns the block message, or None."""
        return await stages.judge_tool_call(self, call)

    async def finish(
        self, output: str | None = None, *, schema: type[BaseModel] | None = None
    ) -> StageResult:
        """Judge the finished answer once; later calls return the same result.

        With `schema`, a masked answer that no longer fits it is blocked.
        """
        if self.finish_result is not None:
            return self.finish_result
        result = await stages.judge_answer(self, output)
        if schema is not None:
            stages.withhold_unfit(self, result, schema)
        if self.active:
            self.finish_result = result
        return result

    async def mask_text(self, text: str) -> str:
        return await self.masks.mask_text(text)

    async def mask_result(self, call_id: str, text: str) -> str:
        return await self.masks.mask_result(call_id, text)

    async def close(self, *, error: str = "") -> str | None:
        """Record the turn and queue the background stages. Never raises.

        Returns the turn id, or None (inert or failed write).
        """
        if not self.active or self._closed:
            return None
        self._closed = True
        await self.masks.cancel()
        self.note_error(error)
        self.run_error = error
        if not self.recording:
            return None
        try:
            turn_id = await sync_to_async(record_turn)(self)
        except Exception:
            logger.exception(
                "Oversight could not record turn {}: outcome {}, acted {}, errors {}",
                self.id,
                self.outcome,
                sorted({m.rule.name for m in self.matched if m.acted}),
                self.error or "none",
            )
            return None
        return turn_id


def _blocking_policy(name: str) -> ResolvedPolicy:
    return ResolvedPolicy(
        name=name,
        capture=Capture(setting("CAPTURE")),
        retention=validate_retention(setting("RETENTION")),
        origin="unloaded",
    )
