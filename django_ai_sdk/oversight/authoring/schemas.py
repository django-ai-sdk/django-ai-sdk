from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from django_ai_sdk.oversight.types import Mode


class PolicyIn(BaseModel):
    """A policy definition. Saving it replaces the policy's definition.

    An empty `rule_mode`, `capture`, `stream_mode` or `fail_mode` is left unset.
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field("", max_length=200)
    description: str = Field("", max_length=5_000)
    extends: list[str] = Field(default_factory=list)
    lenses: list[dict[str, Any]] = Field(default_factory=list)
    rules: list[dict[str, Any]] = Field(default_factory=list)
    rule_mode: str = Field("", max_length=20)
    capture: str = Field("", max_length=20)
    stream_mode: str = Field("", max_length=20)
    fail_mode: str = Field("", max_length=20)
    retention: dict[str, Any] = Field(default_factory=dict)


class ActiveIn(BaseModel):
    """Turn the policy's own lenses and rules on or off. Its parents always run."""

    is_active: bool


class RuleModeIn(BaseModel):
    """Set the mode of one of the policy's own rules."""

    mode: Mode


class LensEnabledIn(BaseModel):
    """Turn one of the policy's own lenses on or off."""

    enabled: bool


class TryIn(BaseModel):
    """One exchange for a dry run of a definition. Nothing is recorded."""

    definition: PolicyIn | None = None
    question: str = Field(..., max_length=100_000)
    answer: str = Field("", max_length=100_000)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list, max_length=20)


class PolicyOut(PolicyIn):
    """An authored policy, and whether this process has it loaded."""

    model_config = ConfigDict(extra="ignore", json_schema_serialization_defaults_required=True)

    name: str
    is_active: bool
    loaded: bool
    error: str = ""
    updated_by: str = ""
    updated_at: datetime | None = None


class StageOut(BaseModel):
    stage: str
    blocked: bool = False
    message: str = ""
    text: str | None = None
    tool: str = ""
    answers: dict[str, Any] = Field(default_factory=dict)
    rules: list[str] = Field(default_factory=list)


class TryOut(BaseModel):
    outcome: str
    report_outcome: str
    ended_stage: str
    stages: list[StageOut]


class CatalogOut(BaseModel):
    """The building blocks a definition may use, for an editor UI."""

    presets: dict[str, list[str]]
    answers: dict[str, list[str]]
    judges: list[str]
    judge_kinds: dict[str, list[str]]
    actions: list[str]
    modes: list[str]
    operators: list[str]
    stages: list[str]
    subjects: list[str]
    policies: list[dict[str, str]]
    must_extend: list[str]


class ResolvedLensOut(BaseModel):
    name: str
    label: str
    question: str
    subject: str
    stages: list[str]
    answer: str
    answer_options: dict[str, Any] = Field(default_factory=dict)
    judges: list[str]
    min_confidence: float
    enabled: bool
    #: The policy that declares it.
    source: str


class ResolvedRuleOut(BaseModel):
    name: str
    description: str
    when: dict[str, Any]
    then: list[dict[str, Any]]
    mode: str
    notice: str = ""
    #: The policy that declares it.
    source: str


class ResolvedPolicyOut(BaseModel):
    """A policy as it runs: its own parts and every part it inherits, for an editor."""

    name: str
    label: str
    description: str
    origin: str
    extends: list[str]
    lenses: list[ResolvedLensOut]
    rules: list[ResolvedRuleOut]


__all__ = [
    "ActiveIn",
    "CatalogOut",
    "LensEnabledIn",
    "PolicyIn",
    "PolicyOut",
    "ResolvedLensOut",
    "ResolvedPolicyOut",
    "ResolvedRuleOut",
    "RuleModeIn",
    "StageOut",
    "TryIn",
    "TryOut",
]
