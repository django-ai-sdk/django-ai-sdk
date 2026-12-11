from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from django_ai_sdk.agents.base import Agent


@dataclasses.dataclass(frozen=True)
class SubAgent:
    agent: str | type[Agent] | Agent
    description: str = ""
    max_tool_calls: int | None = None

    def __post_init__(self) -> None:
        if self.max_tool_calls is not None and self.max_tool_calls < 1:
            raise ValueError("SubAgent.max_tool_calls must be at least 1, or None.")


class SubAgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str = Field(min_length=1)
    description: str = ""
    max_tool_calls: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def accept_plain_id(cls, value: Any) -> Any:
        return {"agent": value} if isinstance(value, str) else value


def as_subagent(entry: SubAgent | SubAgentConfig | str | type[Agent] | Agent) -> SubAgent:
    if isinstance(entry, SubAgent):
        return entry
    if isinstance(entry, SubAgentConfig):
        return SubAgent(**entry.model_dump())
    return SubAgent(agent=entry)


def normalize_subagent_configs(
    entries: Iterable[SubAgentConfig | Mapping[str, Any] | str] | None,
) -> list[dict[str, Any]]:
    return [SubAgentConfig.model_validate(entry).model_dump() for entry in entries or []]
