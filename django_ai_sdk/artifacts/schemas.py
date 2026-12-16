from __future__ import annotations

import json
import re
from contextvars import ContextVar
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast
from uuid import uuid4

from haystack.tools import Tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from django_ai_sdk.common import prompt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.artifacts.tool_artifacts import ArtifactFileContent


def _to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


turn_artifacts: ContextVar[list[str] | None] = ContextVar(
    "django_ai_sdk_turn_artifacts", default=None
)


class ArtifactType(StrEnum):
    DATA_TABLE = "data_table"
    OPTION_LIST = "option_list"
    QUESTION_FLOW = "question_flow"
    APPROVAL = "approval"
    PLAN = "plan"
    PROGRESS_TRACKER = "progress_tracker"
    TERMINAL = "terminal"
    CONFIRMATION = "confirmation"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    CODE_BLOCK = "code_block"
    SNIPPET = "snippet"
    STACK_TRACE = "stack_trace"
    SCHEMA_DISPLAY = "schema_display"
    TEST_RESULTS = "test_results"
    IMAGE = "image"
    TASK = "task"
    FILE = "file"
    CITATIONS = "citations"


class ArtifactModel(BaseModel):
    """Allows construction by both snake_case field names and camelCase aliases."""

    model_config = ConfigDict(populate_by_name=True)


class ArtifactSchema(ArtifactModel):
    artifact_type: ClassVar[ArtifactType]
    system_prompt_hint: ClassVar[str] = ""
    reply_hint: ClassVar[str] = (
        "Once it returns artifact_id, respond with exactly one sentence that briefly "
        "describes what the data shows, do NOT repeat the data as text or markdown."
    )
    hidden_fields: ClassVar[tuple[str, ...]] = ()
    data: Any

    @classmethod
    async def resolve(cls, data: dict[str, Any], thread_id: str) -> dict[str, Any]:
        """Raise ValueError to hand the model an error to fix and retry."""
        return data

    @classmethod
    def tool_name(cls) -> str:
        return f"artifact_{_to_snake(cls.__name__)}"

    @classmethod
    def to_client_data(
        cls, data: dict[str, Any], thread_id: str, artifact_id: str
    ) -> dict[str, Any]:
        return data

    @classmethod
    async def store(
        cls,
        data: dict[str, Any],
        thread_id: str,
        user: AbstractBaseUser | AnonymousUser | None = None,
        files: Sequence[ArtifactFileContent] = (),
    ) -> dict[str, Any]:
        """Validate, resolve and save `data`; returns the tool result payload.

        Raises ValidationError or ValueError for data the model must fix.
        """
        from django_ai_sdk.artifacts.models import asave_artifact  # noqa: PLC0415

        cast("type[BaseModel]", cls.model_fields["data"].annotation).model_validate(data)
        data = await cls.resolve(data, thread_id)
        artifact = await asave_artifact(
            files,
            thread_id=thread_id,
            schema_name=cls.__name__,
            artifact_type=str(cls.artifact_type),
            data=data,
            created_by=user if (user and not getattr(user, "is_anonymous", True)) else None,
        )
        return {
            "artifact_id": str(artifact.id),
            **cls.to_client_data(data, thread_id, str(artifact.id)),
        }

    @classmethod
    def as_tool(
        cls,
        thread_id: str,
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> Tool:

        schema = cast("type[BaseModel]", cls.model_fields["data"].annotation).model_json_schema()
        hidden = cls.hidden_fields
        for key in hidden:
            schema.get("properties", {}).pop(key, None)

        async def submit(**kwargs: Any) -> str:
            data = {key: value for key, value in kwargs.items() if key not in hidden}
            try:
                payload = await cls.store(data, thread_id, user)
            except (ValidationError, ValueError) as e:
                return json.dumps({"error": str(e)})
            if (written := turn_artifacts.get()) is not None:
                written.append(str(payload["artifact_id"]))
            return json.dumps(payload)

        hint = f" {cls.system_prompt_hint}" if cls.system_prompt_hint else ""
        return Tool(
            name=cls.tool_name(),
            description=(
                "# Information"
                f"{hint}"
                f"Submit a structured {cls.__name__} when you have gathered "
                "enough information to fill all fields. "
                "If the tool returns an error, fix the data and retry. "
                f"{cls.reply_hint}"
            ),
            parameters=schema,
            async_function=submit,
        )


class QuestionFlowOption(ArtifactModel):
    label: str
    value: str


class QuestionFlowStep(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    description: str | None = None
    options: list[QuestionFlowOption] = Field(default_factory=list)
    selection_mode: Literal["single", "multi"] | None = Field(default=None, alias="selectionMode")


class QuestionFlowData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    steps: list[QuestionFlowStep]


class QuestionFlowArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.QUESTION_FLOW
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_question_flow_artifact() when you need to guide the user through
        a multi-step questionnaire or decision tree.
        Provide a unique `id` slug (e.g. 'onboarding-flow').
        Each step needs its own `id`, `title`, optional `description`,
        a list of options (each with unique `id` and `label`, optional `description`/`disabled`),
        and optional `selectionMode` ('single' or 'multi', default single).
        Call it once you have all steps ready.
    """)
    data: QuestionFlowData


class OptionListOption(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str
    description: str = ""
    disabled: bool | None = None


class OptionListData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    options: list[OptionListOption]
    selection_mode: Literal["multi", "single"] | None = Field(default=None, alias="selectionMode")
    min_selections: int | None = Field(default=None, alias="minSelections")
    max_selections: int | None = Field(default=None, alias="maxSelections")


class OptionListArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.OPTION_LIST
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_option_list_artifact() to present a list of choices to the user.
        Provide a unique `id` slug (e.g. 'deploy-target').
        Each option needs a unique `id`, a `label`, optional `description` and `disabled`.
        Set `selectionMode` to 'single' or 'multi' (default multi).
        Use `minSelections`/`maxSelections` to constrain picks.
        Call it when the user needs to pick from a set of alternatives.
    """)
    data: OptionListData


class DataTableColumn(ArtifactModel):
    key: str
    label: str


class DataTableData(ArtifactModel):
    columns: list[DataTableColumn]
    rows: list[dict[str, str]]


class DataTableArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.DATA_TABLE
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_data_table_artifact() to present structured tabular data.
        Define columns with key and label, and rows as dicts keyed by column key.
        All row values must be strings.
        Call it when the user requests a table, comparison, or ranked list.
    """)
    data: DataTableData


class ApprovalCardMetadataItem(ArtifactModel):
    label: str
    value: str


class ApprovalCardData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str | None = None
    icon: str | None = None
    metadata: list[ApprovalCardMetadataItem] = Field(default_factory=list)
    variant: Literal["default", "destructive"] | None = None
    confirm_label: str | None = Field(default=None, alias="confirmLabel")
    cancel_label: str | None = Field(default=None, alias="cancelLabel")


class ApprovalCardArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.APPROVAL
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_approval_card_artifact() when an action requires explicit user confirmation.
        Provide a unique `id` slug (e.g. 'delete-account'), a `title`,
        optional `description`, optional `icon` (lucide icon name in kebab-case e.g. 'trash-2'),
        optional `metadata` items as `key`/`value` pairs for context,
        optional `variant` ('destructive' for dangerous actions, else 'default'),
        and optional `confirmLabel`/`cancelLabel` to override button text.
    """)
    data: ApprovalCardData


class PlanTodo(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str
    status: Literal["pending", "in_progress", "completed", "cancelled"]
    description: str | None = None


class PlanData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str | None = None
    description: str | None = None
    todos: list[PlanTodo]


class PlanArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.PLAN
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_plan_artifact() to show a structured task plan with progress tracking.
        Provide a unique `id` slug (e.g. 'migration-plan'), optional `title` and `description`.
        Each todo needs a unique `id`, a `label`, and a `status`:
        'pending' — not started,
        'in_progress' — currently active (use for at most one item at a time),
        'completed' — done,
        'cancelled' — skipped/abandoned.
        Add optional `description` to a todo for extra context shown on expand.
        Call it to present a plan before execution, or to show final state after.
    """)
    data: PlanData


class ProgressStep(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str
    status: Literal["pending", "in-progress", "completed", "failed"]
    description: str | None = None


class ProgressTrackerChoice(ArtifactModel):
    outcome: Literal["success", "partial", "failed", "cancelled"]
    summary: str


class ProgressTrackerData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    steps: list[ProgressStep]
    elapsed_time: int | None = Field(default=None, alias="elapsedTime")
    choice: ProgressTrackerChoice | None = None


class ProgressTrackerArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.PROGRESS_TRACKER
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_progress_tracker_artifact() to show a live or completed multi-step process.
        Provide a unique `id` slug (e.g. 'deploy-pipeline').
        Each step needs a unique `id`, a `label`, a `status`:
        'pending' — not yet started,
        'in-progress' — currently running (at most one at a time),
        'completed' — succeeded,
        'failed' — errored.
        Add optional `description` to a step for detail shown while active or failed.
        Set `elapsedTime` in milliseconds if duration is known.
        Once the process finishes, set `choice` with `outcome`
        ('success', 'partial', 'failed', or 'cancelled') and a short `summary` string.
        Call it once after the process completes to show the full receipt.
    """)
    data: ProgressTrackerData


class TerminalData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    command: str
    stdout: str | None = None
    stderr: str | None = None
    exit_code: int | None = Field(default=None, alias="exitCode")
    duration_ms: int | None = Field(default=None, alias="durationMs")
    cwd: str | None = None
    truncated: bool | None = None
    max_collapsed_lines: int | None = Field(default=None, alias="maxCollapsedLines")


class TerminalArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.TERMINAL
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_terminal_artifact() to display command output to the user.
        Provide a unique `id` slug (e.g. 'build-output'), the `command` string that was run,
        optional `stdout` and `stderr` output as strings,
        optional `exitCode` (0 = success), optional `durationMs` for elapsed time,
        optional `cwd` for the working directory shown in the header,
        optional `truncated` true if output was cut, and optional `maxCollapsedLines`
        to collapse long output (default shows all).
        Call it after executing a shell command to show its result.
    """)
    data: TerminalData


class ConfirmationData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    message: str
    detail: str | None = None


class ConfirmationArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.CONFIRMATION
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_confirmation_artifact() to ask the user to confirm an action before proceeding.
        Provide a unique `id` slug (e.g. 'confirm-delete'), a `message` describing what will happen,
        and an optional `detail` for additional context.
        Use this for lightweight yes/no prompts; for complex approvals with metadata use ApprovalCard.
    """)
    data: ConfirmationData


class ChainOfThoughtStep(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str
    description: str | None = None
    status: Literal["complete", "active", "pending"] | None = None


class ChainOfThoughtData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    steps: list[ChainOfThoughtStep]


class ChainOfThoughtArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.CHAIN_OF_THOUGHT
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_chain_of_thought_artifact() to surface your reasoning steps to the user.
        Provide a unique `id` slug (e.g. 'analysis-steps').
        Each step needs a unique `id`, a `label` (short title),
        optional `description` (expanded detail), and optional `status`:
        'pending' — not yet reached, 'active' — currently being processed, 'complete' — done.
        Call it to make multi-step reasoning visible and inspectable.
    """)
    data: ChainOfThoughtData


class CodeBlockData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    code: str
    language: str
    filename: str | None = None
    show_line_numbers: bool | None = Field(default=None, alias="showLineNumbers")


class CodeBlockArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.CODE_BLOCK
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_code_block_artifact() to display a syntax-highlighted code sample.
        Provide a unique `id` slug (e.g. 'example-handler'), the full `code` string,
        the `language` identifier (e.g. 'python', 'typescript', 'bash'),
        optional `filename` shown in the header, and optional `showLineNumbers` boolean.
        Call it when presenting a self-contained code example that benefits from
        syntax highlighting and a copy button.
    """)
    data: CodeBlockData


class SnippetData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    code: str
    label: str | None = None


class SnippetArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.SNIPPET
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_snippet_artifact() to present a short inline copyable string
        such as a token, command, URL, or key.
        Provide a unique `id` slug (e.g. 'api-key'), the `code` string to copy,
        and an optional `label` displayed as a prefix badge.
        For multi-line or syntax-highlighted code use CodeBlock instead.
    """)
    data: SnippetData


class StackTraceData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    trace: str
    open: bool | None = None


class StackTraceArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.STACK_TRACE
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_stack_trace_artifact() to display a parsed exception stack trace.
        Provide a unique `id` slug (e.g. 'runtime-error'), the full `trace` string
        (the component auto-parses error type, message, and frames),
        and optional `open` boolean to expand the frame list by default.
        Call it when showing an error or exception that the user needs to inspect.
    """)
    data: StackTraceData


class SchemaParameter(ArtifactModel):
    name: str
    type: str
    required: bool | None = None
    description: str | None = None
    location: Literal["path", "query", "header", "cookie"] | None = None


class SchemaProperty(ArtifactModel):
    name: str
    type: str
    required: bool | None = None
    description: str | None = None
    example: str | None = None
    properties: list[SchemaProperty] | None = None


SchemaProperty.model_rebuild()


class SchemaDisplayData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
    path: str
    description: str | None = None
    parameters: list[SchemaParameter] | None = None
    request_body: list[SchemaProperty] | None = Field(default=None, alias="requestBody")
    response_body: list[SchemaProperty] | None = Field(default=None, alias="responseBody")


class SchemaDisplayArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.SCHEMA_DISPLAY
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_schema_display_artifact() to render an API endpoint specification.
        Provide a unique `id` slug (e.g. 'create-user-endpoint'),
        the HTTP `method` (GET/POST/PUT/PATCH/DELETE/HEAD/OPTIONS), the `path` string,
        optional `description` of the endpoint,
        optional `parameters` list (each with `name`, `type`, optional `required`,
        `description`, `location` — path/query/header/cookie),
        optional `requestBody` and `responseBody` as lists of SchemaProperty
        (each with `name`, `type`, optional `required`, `description`, `example`,
        and nested `properties`).
        Call it when documenting or explaining an API endpoint.
    """)
    data: SchemaDisplayData


class TestCase(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    status: Literal["passed", "failed", "skipped"]
    duration: float | None = None
    error_message: str | None = Field(default=None, alias="errorMessage")
    error_stack: str | None = Field(default=None, alias="errorStack")


class TestSuite(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    status: Literal["passed", "failed", "skipped"]
    tests: list[TestCase]
    passed: int | None = None
    failed: int | None = None
    skipped: int | None = None


class TestResultsSummary(ArtifactModel):
    passed: int
    failed: int
    skipped: int
    total: int
    duration: float | None = None


class TestResultsData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    suites: list[TestSuite]
    summary: TestResultsSummary | None = None


class TestResultsArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.TEST_RESULTS
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_test_results_artifact() to display structured test run output.
        Provide a unique `id` slug (e.g. 'unit-tests-run').
        Each suite needs a unique `id`, `name`, overall `status`
        ('passed'/'failed'/'skipped'), and a list of `tests`.
        Each test needs `id`, `name`, `status`, optional `duration` (seconds),
        and on failure: `errorMessage` and optional `errorStack`.
        Optionally set suite `passed`/`failed`/`skipped` counts and a top-level
        `summary` with totals and optional `duration`.
        Call it after running a test suite to show results.
    """)
    data: TestResultsData


class TaskItem(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    files: list[str] | None = None


class TaskData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    items: list[TaskItem]
    default_open: bool | None = Field(default=None, alias="defaultOpen")


class TaskArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.TASK
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_task_artifact() to show a collapsible task group with a list of work items.
        Provide a unique `id` slug (e.g. 'search-files'), a `title` shown in the header,
        and `items` — each with a unique `id`, a `text` description,
        and optional `files` list of filename strings displayed as inline chips.
        Set `defaultOpen` to false to render collapsed initially (default open).
        Use this for agent sub-tasks, search results, or file operations
        where the detail can be collapsed after review.
    """)
    data: TaskData


class ImageData(ArtifactModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    url: str | None = None
    file_id: str | None = Field(default=None, alias="fileId")
    alt: str | None = None
    mime_type: str | None = Field(default=None, alias="mimeType")
    width: int | None = None
    height: int | None = None

    @model_validator(mode="after")
    def validate_source(self) -> ImageData:
        if not (self.url or self.file_id):
            raise ValueError("An image needs a url or a fileId")
        return self


class ImageArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.IMAGE
    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_image_artifact() to display a generated or retrieved image.
        Provide a unique `id` slug (e.g. 'generated-chart'), the image `url`,
        optional `alt` text for accessibility, optional `mimeType` (e.g. 'image/png'),
        and optional `width`/`height` in pixels.
        Call it when presenting an image result to the user.
    """)
    hidden_fields: ClassVar[tuple[str, ...]] = ("fileId", "file_id")
    data: ImageData

    @classmethod
    def to_client_data(
        cls, data: dict[str, Any], thread_id: str, artifact_id: str
    ) -> dict[str, Any]:
        from django_ai_sdk.artifacts.models import get_artifact_file_url  # noqa: PLC0415

        file_id = data.get("fileId")
        if not file_id or data.get("url"):
            return data
        url = get_artifact_file_url(thread_id, artifact_id, file_id)
        return {**data, "url": url} if url else data


class FileItem(ArtifactModel):
    document_id: str = Field(alias="documentId")
    filename: str | None = None
    media_type: str | None = Field(default=None, alias="mediaType")
    url: str | None = None


class FileData(ArtifactModel):
    files: list[FileItem] = Field(min_length=1)


class FileArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.FILE

    system_prompt_hint: ClassVar[str] = prompt("""
        Use artifact_file_artifact() to show the user the uploaded files or images
        your answer is about, e.g. when you refer to a file.
        Call it at most once per answer, with all files in that one call.
    """)

    reply_hint: ClassVar[str] = (
        "Once it returns artifact_id, the files are shown to the user: continue your "
        "answer as normal, without repeating file names or links."
    )
    data: FileData


class CitedSource(ArtifactModel):
    """A source an answer may cite; `key` is stable across a thread's turns."""

    key: str
    number: int = 0
    title: str
    kind: Literal["document", "web"] = "document"
    content: str = ""
    url: str | None = None
    document_id: str | None = Field(default=None, alias="documentId")
    chunk_id: str | None = Field(default=None, alias="chunkId")
    cited: bool = False


class Evidence(ArtifactModel):
    key: str
    start: int | None = None
    end: int | None = None
    text: str = ""
    matcher: Literal["exact", "normalized", "fuzzy", "partial"] | None = None


class Citation(ArtifactModel):
    start: int
    end: int
    quote: str
    evidence: list[Evidence]


class CitationsData(ArtifactModel):
    citations: list[Citation] = Field(default_factory=list)
    sources: list[CitedSource] = Field(default_factory=list)


class CitationsArtifact(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.CITATIONS
    data: CitationsData
