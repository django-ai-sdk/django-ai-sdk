from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from django_ai_sdk.common import last_user_message, last_user_text
from django_ai_sdk.errors import Blocked
from django_ai_sdk.oversight.agents import refuse_policy_name
from django_ai_sdk.oversight.guard import current_guard, guard_turn
from django_ai_sdk.oversight.guard.request import TurnRequest
from django_ai_sdk.oversight.types import Stage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.oversight.guard import TurnGuard
    from django_ai_sdk.oversight.policy import Policy


class OpenedTurn:
    """Without a turn of its own (no policy, oversight off, or joined), `guard` is None and
    `gate()`/`finish()` return their input; otherwise report findings via `guard`.
    """

    def __init__(
        self,
        guard: TurnGuard | None,
        *,
        messages: list[ChatMessage] | None,
        input: str | None,
    ) -> None:
        self.guard = guard
        self.messages: list[ChatMessage] = list(messages or [])
        self.input = input if input is not None else last_user_text(self.messages)
        self._gated = False

    async def gate(self) -> str:
        """Returns the question, masked if a rule said so. `messages` then holds the
        history and question to send. Raises `Blocked`.
        """
        guard = self.guard
        if self._gated:
            return self.input
        self._gated = True
        if guard is None:
            if (outer := current_guard()) is not None and self.input:
                masked = await outer.mask_joined_question(self.input)
                if masked != self.input and (asked := last_user_message(self.messages)):
                    asked.content = masked
                self.input = masked
            return self.input
        if self.messages:
            question = last_user_message(self.messages)
            self.messages = [m if m is question else m.model_copy(deep=True) for m in self.messages]
        gate = await guard.gate(self.messages or None)
        if gate.blocked:
            raise _blocked(guard, Stage.GATE, gate.message)
        self.input = gate.text
        return self.input

    async def finish(self, result: Any) -> Any:
        """The answer as the policy allows it; raises `Blocked`.

        A Pydantic model comes back as the same model, rebuilt from its masked JSON.
        """
        guard = self.guard
        if guard is None:
            return result
        if not self._gated:
            await self.gate()
        schema = type(result) if isinstance(result, BaseModel) else None
        finished = await guard.finish(
            result.model_dump_json() if schema else str(result), schema=schema
        )
        if finished.blocked:
            raise _blocked(guard, Stage.FINISH, finished.message)
        if not finished.changed:
            return result
        return schema.model_validate_json(finished.text) if schema else finished.text


@contextlib.asynccontextmanager
async def open_turn(
    agent: Any,
    *,
    channel: str,
    user: AbstractBaseUser | AnonymousUser | None = None,
    thread_id: str | None = None,
    messages: list[ChatMessage] | None = None,
    input: str | None = None,
    oversight: type[Policy] | Literal[False] | None = None,
) -> AsyncGenerator[OpenedTurn]:
    """Open a turn of `agent` around your own model calls. It closes when the block ends.

    Inside an outer turn with the same policy it joins that turn. An exception other than
    `Blocked` is recorded as the run's error.
    """
    refuse_policy_name(oversight, "oversight=")
    turn = TurnRequest(
        agent=agent, channel=channel, user=user, thread_id=thread_id, oversight=oversight
    )
    async with guard_turn(turn, messages=messages, input=input) as guard:
        yield OpenedTurn(guard, messages=messages, input=input)


async def run_side_task(runner: Any, messages: list[ChatMessage], **kwargs: Any) -> Any:
    from django_ai_sdk.agents.base import Agent

    if isinstance(runner, Agent):
        kwargs["oversight"] = False
    else:
        kwargs["request"] = TurnRequest(oversight=False)
    return await runner.run(messages, **kwargs)


def _blocked(guard: TurnGuard, stage: Stage, message: str) -> Blocked:
    return Blocked(message, stage=str(stage), turn_id=guard.id)


__all__ = ["open_turn"]
