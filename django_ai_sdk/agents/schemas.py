from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from pydantic import (
    ConfigDict,
    Field,
    TypeAdapter,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic.dataclasses import dataclass

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class SubAgent:
    agent: Annotated[Any, WithJsonSchema({"type": "string", "minLength": 1})]
    description: str = ""
    max_tool_calls: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def accept_plain_id(cls, value: Any) -> Any:
        return {"agent": value} if isinstance(value, str) else value

    @field_validator("agent")
    @classmethod
    def check_agent(cls, value: Any) -> Any:
        if isinstance(value, str):
            if not value:
                raise ValueError("agent cannot be empty")
        elif not hasattr(value, "agent_id"):
            raise ValueError("agent must be an agent id, a name, or an Agent")
        return value


SUBAGENTS = TypeAdapter(list[SubAgent])


def as_subagent(entry: Any) -> SubAgent:
    return entry if isinstance(entry, SubAgent) else SubAgent(agent=entry)


def dump_subagents(entries: Iterable[Any] | None) -> list[dict[str, Any]]:
    return SUBAGENTS.dump_python(SUBAGENTS.validate_python(list(entries or [])))
