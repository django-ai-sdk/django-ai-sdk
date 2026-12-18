from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from ninja import Schema

from django_ai_sdk.agents.schemas import SubAgent
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.memories.schemas import MemoryOut
from django_ai_sdk.permissions import ObjectPermissions
from django_ai_sdk.storage.schemas import ThreadInfo
from django_ai_sdk.tracing.schemas import TraceOut


class Success(Schema):
    success: bool
    message: str | None = None


class ThreadListItem(Schema):
    id: str
    title: str
    agent_id: str
    created_at: str
    updated_at: str
    message_count: int
    source: str = ""


class ThreadListResponse(Schema):
    threads: list[ThreadListItem]


class CreateThreadResponse(Schema):
    thread_id: str | None = None


class FeedbackResponse(Schema):
    id: str
    user_id: str | None = None
    rating: int
    feedback: str
    created_at: str | None = None


class ThreadMessage(Schema):
    id: str
    role: str
    parts: list = []
    finish_reason: str | None = None
    tool_calls: list = []
    processing_time_ms: int | None = None
    has_errors: bool = False
    usage: dict | None = None
    feedback: FeedbackResponse | None = None
    created_at: str | None = None


class ThreadDetailResponse(Schema):
    thread: ThreadInfo
    messages: list[ThreadMessage]
    permissions: ObjectPermissions = ObjectPermissions()


class ThreadFileMeta(Schema):
    file_count: int = 0
    file_memory_id: str | None = None


class ThreadSourcesResponse(Schema):
    sources: list[dict[str, Any]] = []


class DeleteAllThreadsResponse(Schema):
    success: bool
    deleted_count: int


class MessageResponse(Schema):
    id: str
    is_deleted: bool = False
    feedback: FeedbackResponse | None = None


class RunResponse(Schema):
    result: str | None = None
    thread_id: str
    blocked: bool = False


class ThreadTracesResponse(Schema):
    traces: list[TraceOut]


class AgentItem(Schema):
    id: str
    name: str | None = None
    description: str
    model: str | None = None
    file_upload: bool = False
    rag: bool = False
    vision: bool = False


class AgentsListResponse(Schema):
    agents: list[AgentItem]


class AgentInfoResponse(Schema):
    id: str
    name: str | None = None
    model: str | None = None
    class_name: str
    description: str | None = None
    instructions: str | None = None
    file_upload: bool = False
    rag: bool = False
    vision: bool = False
    permissions: ObjectPermissions = ObjectPermissions()


class Tool(Schema):
    label: str
    description: str | None = None
    children: list[Tool] = []


class IntegrationStatusOut(Schema):
    server_name: str
    label: str
    type: str
    status: str
    tool_names: list[str]


class SkillOut(Schema):
    name: str
    description: str


class SkillsResponse(Schema):
    skills: list[SkillOut]


class ToolsResponse(Schema):
    tools: list[Tool]
    integrations: list[IntegrationStatusOut] = []


class AgentSettingsOut(Schema):
    id: UUID
    name: str
    slug: str
    agent: str
    model: str
    system_prompt: str
    tools: list[str]
    integrations: list[str]
    skills: list[str] = []
    memories: list[str]
    suggestion_enabled: bool
    title_generation: bool
    max_history: int | None
    compaction: bool | None
    max_total_tokens: int | None
    remind_within_steps: int | None
    backup_answer: bool
    compaction_default: bool
    max_agent_steps: int
    file_upload: bool
    vision: bool
    required_tools: list[str]
    subagents: list[SubAgent] = []
    hidden: bool = False
    oversight_policy: str = ""
    active: bool
    created_at: datetime
    updated_at: datetime
    permissions: ObjectPermissions = ObjectPermissions()


class RuntimeAgentBaseItem(Schema):
    path: str
    name: str
    base_system_prompt: str | None = None


class RuntimeAgentToolItem(Schema):
    key: str
    path: str


class StoredSkillOut(Schema):
    id: int
    name: str
    description: str
    instructions: str
    # The paths of the files the skill reads once loaded.
    files: list[str]
    enabled: bool
    # Everyone's; else the caller's own.
    shared: bool

    @staticmethod
    def resolve_shared(obj: Any) -> bool:
        return obj.owner_id is None

    @staticmethod
    def resolve_files(obj: Any) -> list[str]:
        return sorted(obj.files)


class StoredSkillIn(Schema):
    name: str = ""
    description: str = ""
    instructions: str = ""
    # SKILL.md text: its frontmatter and body fill the fields left empty.
    markdown: str = ""
    # Path to text, e.g. {"references/prompts.md": "…"}.
    files: dict[str, str] = {}
    enabled: bool = True
    shared: bool = False


class StoredSkillPatch(Schema):
    name: str | None = None
    description: str | None = None
    instructions: str | None = None
    markdown: str = ""
    # Replaces the stored files; leave out to keep them.
    files: dict[str, str] | None = None
    enabled: bool | None = None


class AgentUserOut(Schema):
    user_id: str
    email: str = ""
    first_name: str = ""
    last_name: str = ""
    can_manage: bool
    created_at: str


class AgentGroupOut(Schema):
    group_id: int
    group_name: str
    can_manage: bool
    created_at: str


class MemoryOutResponse(MemoryOut):
    permissions: ObjectPermissions = ObjectPermissions()


class SourceContentOut(Schema):
    content: str


class SourceDocumentOut(Schema):
    """The original file of a cited source; for a PDF, ``page_url`` opens it on the
    cited page."""

    id: str
    name: str
    url: str
    page: int | None = None
    page_url: str | None = None


class UploadSettingsOut(Schema):
    max_upload_size: int
    allowed_mime_types: list[str]


class WorkflowRunResponse(Schema):
    run_id: str
    status: str


class WorkflowStepTestOut(Schema):
    status: Literal["completed", "failed", "skipped"]
    output: Any = None
    detail: str = ""
    duration_ms: int


class WorkflowListenerItem(Schema):
    key: str
    description: str


class StepRunOut(Schema):
    id: str
    sequence: int
    step_name: str
    output: Any = None
    status: str
    error: str
    detail: str = ""
    turn_id: str = ""
    started_at: str | None = None
    completed_at: str | None = None


class WorkflowRunOut(Schema):
    id: str
    workflow_id: str | None = None
    workflow_key: str
    status: str
    attempt: int
    trigger: str = "manual"
    outputs: dict | None = None
    error: str
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class WorkflowRunDetailOut(WorkflowRunOut):
    steps: list[StepRunOut] = []


class WorkflowDecisionIn(Schema):
    approved: bool
    note: str = ""


class WorkflowTriggerPauseIn(Schema):
    paused: bool


class WorkflowTriggerItem(Schema):
    workflow: str
    workflow_id: str | None = None
    name: str
    kind: str
    cron: str = ""
    timezone: str = ""
    event: str = ""
    run_as: str = ""
    enabled: bool
    paused: bool = False
    next_run_at: str | None = None
    last_fired_at: str | None = None
    last_run: WorkflowRunOut | None = None


class WorkflowSetupIssueOut(Schema):
    step: str = ""
    field: str
    code: str
    message: str


class WorkflowItem(Schema):
    id: str
    name: str
    slug: str
    title: str = ""
    definition: dict
    active: bool
    ready: bool = True
    issues: list[WorkflowSetupIssueOut] = []


class WorkflowApprovalEarlierStep(Schema):
    step: str
    title: str = ""
    output: Any = None


class WorkflowApprovalItem(Schema):
    run_id: str
    workflow_id: str | None = None
    workflow_key: str
    workflow_title: str = ""
    step: str
    step_title: str = ""
    question: str = ""
    inputs: dict = {}
    earlier_steps: list[WorkflowApprovalEarlierStep] = []
    trigger: str = "manual"
    started_by: str = ""
    acts_as: str = ""
    started_at: str
    waiting_since: str | None = None
    deadline: str | None = None


class DetailOut(Schema):
    detail: str


class ConnectOut(Schema):
    """Where the client should go to complete a connection (e.g. an OAuth redirect)."""

    redirect_url: str


class StatusOut(Schema):
    status: IntegrationStatus
