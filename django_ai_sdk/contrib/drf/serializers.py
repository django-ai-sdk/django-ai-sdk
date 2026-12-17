from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError
from rest_framework import serializers

from django_ai_sdk.agents.models import AgentSettings
from django_ai_sdk.agents.schemas import dump_subagents
from django_ai_sdk.integrations.openapi.spec import MAX_SPEC_LENGTH
from django_ai_sdk.workflows.models import StepRun, Workflow, WorkflowRun
from django_ai_sdk.workflows.registry import get_stored_workflow_issues
from django_ai_sdk.workflows.schemas import WorkflowDefinition


class PydanticField(serializers.Field):
    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("read_only", True)
        super().__init__(**kwargs)

    def to_representation(self, value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {k: self.to_representation(v) for k, v in value.items()}
        return value


class MessagePartSerializer(serializers.Serializer):
    WIRE_NAMES: ClassVar[dict[str, str]] = {
        "media_type": "mediaType",
        "provider_metadata": "providerMetadata",
    }

    type = serializers.CharField()
    text = serializers.CharField(required=False, allow_null=True, allow_blank=True)
    url = serializers.CharField(required=False, allow_null=True)
    media_type = serializers.CharField(required=False, allow_null=True)
    filename = serializers.CharField(required=False, allow_null=True)
    provider_metadata = serializers.DictField(required=False, allow_null=True)

    def to_internal_value(self, data: Any) -> Any:
        if isinstance(data, dict):
            to_field = {wire: field for field, wire in self.WIRE_NAMES.items()}
            data = {to_field.get(key, key): value for key, value in data.items()}
        try:
            return super().to_internal_value(data)
        except serializers.ValidationError as exc:
            if isinstance(exc.detail, dict):
                exc.detail = {self.WIRE_NAMES.get(k, k): v for k, v in exc.detail.items()}
            raise

    def to_representation(self, instance: Any) -> Any:
        data = super().to_representation(instance)
        return {self.WIRE_NAMES.get(key, key): value for key, value in data.items()}


class MessageSerializer(serializers.Serializer):
    role = serializers.CharField()
    parts = MessagePartSerializer(many=True)
    id = serializers.CharField(required=False, allow_null=True)


class ChatRequestSerializer(serializers.Serializer):
    messages = MessageSerializer(many=True)
    agent_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)
    id = serializers.CharField(required=False, allow_null=True)
    trigger = serializers.CharField(required=False, allow_null=True)


class RateMessageSerializer(serializers.Serializer):
    rating = serializers.IntegerField(
        required=False, allow_null=True, help_text="1 good, -1 bad, null to unrate"
    )
    feedback = serializers.CharField(required=False, allow_blank=True, default="")


class ThreadUpdateSerializer(serializers.Serializer):
    agent_id = serializers.CharField(required=False)
    title = serializers.CharField(required=False)


class MemorySerializer(serializers.Serializer):
    name = serializers.CharField()
    slug = serializers.CharField(required=False, allow_blank=True, default="")
    description = serializers.CharField(required=False, allow_blank=True, default="")
    is_public = serializers.BooleanField(required=False, default=True)


class BulkConnectSerializer(serializers.Serializer):
    memory_ids = serializers.ListField(child=serializers.CharField())


class IntegrationConnectSerializer(serializers.Serializer):
    return_url = serializers.CharField(required=False, default="")
    key = serializers.CharField(required=False, trim_whitespace=False)


class IntegrationCompleteSerializer(serializers.Serializer):
    code = serializers.CharField()
    state = serializers.CharField()


class ToggleActiveSerializer(serializers.Serializer):
    active = serializers.BooleanField()


class AddUserSerializer(serializers.Serializer):
    user_id = serializers.CharField()
    can_manage = serializers.BooleanField(required=False, default=False)


class UpdateUserSerializer(serializers.Serializer):
    can_manage = serializers.BooleanField()


class AddGroupSerializer(serializers.Serializer):
    group_id = serializers.IntegerField()
    can_manage = serializers.BooleanField(required=False, default=False)


class SubAgentsField(serializers.JSONField):
    def to_internal_value(self, data: Any) -> list[dict[str, Any]]:
        value = super().to_internal_value(data)
        if not isinstance(value, list):
            raise serializers.ValidationError("Expected a list of subagents.")
        try:
            return dump_subagents(value)
        except PydanticValidationError as exc:
            raise serializers.ValidationError(
                [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            ) from None

    def to_representation(self, value: Any) -> list[dict[str, Any]]:
        return dump_subagents(value)


class RuntimeAgentCreateSerializer(serializers.Serializer):
    name = serializers.CharField()
    slug = serializers.CharField(required=False, allow_blank=True, default="")
    agent = serializers.CharField(required=False, allow_blank=True, default="")
    model = serializers.CharField(required=False, default="gpt-4o")
    system_prompt = serializers.CharField(required=False, allow_blank=True, default="")
    tools = serializers.ListField(child=serializers.CharField(), required=False, default=list)
    integrations = serializers.ListField(
        child=serializers.CharField(), required=False, default=list
    )
    memories = serializers.ListField(child=serializers.CharField(), required=False, default=list)
    users = AddUserSerializer(many=True, required=False, default=list)
    groups = AddGroupSerializer(many=True, required=False, default=list)
    suggestion_enabled = serializers.BooleanField(required=False, default=False)
    title_generation = serializers.BooleanField(required=False, default=True)
    max_history = serializers.IntegerField(required=False, allow_null=True, default=None)
    compaction = serializers.BooleanField(required=False, allow_null=True, default=None)
    max_total_tokens = serializers.IntegerField(
        required=False, allow_null=True, default=None, min_value=1
    )
    remind_within_steps = serializers.IntegerField(
        required=False, allow_null=True, default=None, min_value=1
    )
    backup_answer = serializers.BooleanField(required=False, default=False)
    file_upload = serializers.BooleanField(required=False, default=False)
    vision = serializers.BooleanField(required=False, default=False)
    required_tools = serializers.ListField(
        child=serializers.CharField(), required=False, default=list
    )
    subagents = SubAgentsField(required=False, default=list)
    hidden = serializers.BooleanField(required=False, default=False)
    oversight_policy = serializers.CharField(required=False, allow_blank=True, default="")


class RuntimeAgentUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(required=False)
    agent = serializers.CharField(required=False, allow_blank=True)
    model = serializers.CharField(required=False)
    system_prompt = serializers.CharField(required=False, allow_blank=True)
    tools = serializers.ListField(child=serializers.CharField(), required=False)
    integrations = serializers.ListField(child=serializers.CharField(), required=False)
    memories = serializers.ListField(child=serializers.CharField(), required=False)
    suggestion_enabled = serializers.BooleanField(required=False)
    title_generation = serializers.BooleanField(required=False)
    max_history = serializers.IntegerField(required=False, allow_null=True)
    compaction = serializers.BooleanField(required=False, allow_null=True)
    max_total_tokens = serializers.IntegerField(required=False, allow_null=True, min_value=1)
    remind_within_steps = serializers.IntegerField(required=False, allow_null=True, min_value=1)
    backup_answer = serializers.BooleanField(required=False)
    file_upload = serializers.BooleanField(required=False)
    vision = serializers.BooleanField(required=False)
    required_tools = serializers.ListField(child=serializers.CharField(), required=False)
    subagents = SubAgentsField(required=False)
    hidden = serializers.BooleanField(required=False)
    oversight_policy = serializers.CharField(required=False, allow_blank=True)
    active = serializers.BooleanField(required=False)


class MCPServerUpdateSerializer(serializers.Serializer):
    label = serializers.CharField(required=False, allow_blank=True, max_length=200)
    hint = serializers.CharField(required=False, allow_blank=True)
    url = serializers.URLField(required=False, max_length=200)
    auth = serializers.ChoiceField(choices=["static", "token", "oauth"], required=False)
    token = serializers.CharField(required=False, allow_blank=True, trim_whitespace=False)
    client_id = serializers.CharField(required=False, allow_blank=True, max_length=500)
    client_secret = serializers.CharField(required=False, allow_blank=True, trim_whitespace=False)
    scope = serializers.CharField(required=False, allow_blank=True, max_length=500)
    tools = serializers.ListField(child=serializers.CharField(), required=False)
    enabled = serializers.BooleanField(required=False)
    shared = serializers.BooleanField(required=False)


class MCPServerCreateSerializer(MCPServerUpdateSerializer):
    name = serializers.SlugField(max_length=50)
    url = serializers.URLField(max_length=200)


class OpenAPIIntegrationUpdateSerializer(serializers.Serializer):
    label = serializers.CharField(required=False, allow_blank=True, max_length=200)
    hint = serializers.CharField(required=False, allow_blank=True)
    spec = serializers.CharField(
        required=False, allow_blank=True, trim_whitespace=False, max_length=MAX_SPEC_LENGTH
    )
    base_url = serializers.URLField(required=False, allow_blank=True, max_length=200)
    operations = serializers.ListField(child=serializers.CharField(), required=False)
    key = serializers.CharField(required=False, allow_blank=True, trim_whitespace=False)
    enabled = serializers.BooleanField(required=False)
    shared = serializers.BooleanField(required=False)


class OpenAPIIntegrationCreateSerializer(OpenAPIIntegrationUpdateSerializer):
    name = serializers.SlugField(max_length=50)
    spec = serializers.CharField(trim_whitespace=False, max_length=MAX_SPEC_LENGTH)


class OpenAPISpecSerializer(serializers.Serializer):
    spec = serializers.CharField(trim_whitespace=False, max_length=MAX_SPEC_LENGTH)


class WorkflowDefinitionField(serializers.JSONField):
    def to_internal_value(self, data: Any) -> WorkflowDefinition:
        try:
            return WorkflowDefinition.model_validate(super().to_internal_value(data))
        except PydanticValidationError as exc:
            raise serializers.ValidationError(
                [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            ) from None


class WorkflowCreateSerializer(serializers.Serializer):
    name = serializers.CharField()
    workflow = WorkflowDefinitionField()
    active = serializers.BooleanField(required=False, allow_null=True, default=None)


class WorkflowUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(required=False)
    workflow = WorkflowDefinitionField(required=False)
    active = serializers.BooleanField(required=False)


class WorkflowStartSerializer(serializers.Serializer):
    inputs = serializers.DictField(required=False, default=dict)


class WorkflowStepTestSerializer(serializers.Serializer):
    definition = WorkflowDefinitionField(required=False, allow_null=True, default=None)
    inputs = serializers.DictField(required=False, default=dict)
    earlier = serializers.DictField(required=False, default=dict)


class WorkflowDecisionSerializer(serializers.Serializer):
    approved = serializers.BooleanField()
    note = serializers.CharField(required=False, default="", allow_blank=True, max_length=1000)


class WorkflowTriggerPauseSerializer(serializers.Serializer):
    paused = serializers.BooleanField()


class TraceQuerySerializer(serializers.Serializer):
    message_id = serializers.CharField(required=False, allow_null=True, default=None)
    operation_name = serializers.CharField(required=False, allow_null=True, default=None)


class ReindexQuerySerializer(serializers.Serializer):
    memory_id = serializers.CharField(required=False, allow_null=True, default=None)
    force_rebuild = serializers.BooleanField(required=False, default=False)


class ObjectPermissionsSerializer(serializers.Serializer):
    can_read = serializers.BooleanField()
    can_write = serializers.BooleanField()
    can_manage = serializers.BooleanField()
    can_delete = serializers.BooleanField()


class ThreadSerializer(serializers.Serializer):
    id = serializers.CharField()
    title = serializers.CharField()
    agent_id = serializers.CharField()
    model = serializers.CharField()
    user_id = serializers.CharField(allow_null=True)
    created_at = serializers.DateTimeField()
    updated_at = serializers.DateTimeField()
    metadata = serializers.DictField()
    message_count = serializers.IntegerField()
    file_memory_id = serializers.CharField(allow_null=True)


class ThreadListSerializer(ThreadSerializer):
    source = serializers.CharField()


class ThreadDetailSerializer(serializers.Serializer):
    thread = ThreadSerializer()
    messages = serializers.ListField(child=serializers.DictField())
    permissions = ObjectPermissionsSerializer()


class ThreadFileMetaSerializer(serializers.Serializer):
    file_count = serializers.IntegerField()
    file_memory_id = serializers.CharField(allow_null=True)


class MessageStateSerializer(serializers.Serializer):
    id = serializers.CharField()
    is_deleted = serializers.BooleanField()


class TraceSerializer(serializers.Serializer):
    id = serializers.UUIDField()
    operation_name = serializers.CharField()
    started_at = serializers.DateTimeField()
    ended_at = serializers.DateTimeField(allow_null=True)
    duration_ms = serializers.FloatField(allow_null=True)
    parent_id = serializers.UUIDField(allow_null=True)
    thread_id = serializers.UUIDField(allow_null=True)
    message_id = serializers.UUIDField(allow_null=True)
    agent_id = serializers.UUIDField(allow_null=True)
    agent_name = serializers.CharField()
    model_name = serializers.CharField()
    prompt_tokens = serializers.IntegerField(allow_null=True)
    completion_tokens = serializers.IntegerField(allow_null=True)
    total_tokens = serializers.IntegerField(allow_null=True)
    tags = serializers.DictField()


class TokenUsageSerializer(serializers.Serializer):
    prompt_tokens = serializers.IntegerField()
    completion_tokens = serializers.IntegerField()
    total_tokens = serializers.IntegerField()
    agent_name = serializers.CharField()
    by_subagent = PydanticField()


class AgentSummarySerializer(serializers.Serializer):
    id = serializers.CharField()
    name = serializers.CharField(allow_null=True)
    description = serializers.CharField(allow_blank=True)
    model = serializers.CharField(allow_null=True)
    file_upload = serializers.BooleanField()
    rag = serializers.BooleanField()
    vision = serializers.BooleanField()


class AgentInfoSerializer(serializers.Serializer):
    id = serializers.CharField()
    name = serializers.CharField(allow_null=True)
    model = serializers.CharField(allow_null=True)
    class_name = serializers.CharField()
    description = serializers.CharField(allow_null=True)
    file_upload = serializers.BooleanField()
    rag = serializers.BooleanField()
    vision = serializers.BooleanField()
    instructions = serializers.CharField(allow_null=True)
    permissions = ObjectPermissionsSerializer()


class ToolSerializer(serializers.Serializer):
    label = serializers.CharField()
    description = serializers.CharField(allow_blank=True)


class AgentIntegrationStatusSerializer(serializers.Serializer):
    server_name = serializers.CharField()
    label = serializers.CharField()
    type = serializers.CharField()
    status = serializers.CharField()
    tool_names = serializers.ListField(child=serializers.CharField())


class AgentToolsSerializer(serializers.Serializer):
    tools = ToolSerializer(many=True)
    integrations = AgentIntegrationStatusSerializer(many=True)


class AgentSettingsSerializer(serializers.ModelSerializer):
    subagents = SubAgentsField(read_only=True)

    class Meta:
        model = AgentSettings
        fields = [
            "id",
            "name",
            "slug",
            "agent",
            "model",
            "system_prompt",
            "tools",
            "integrations",
            "memories",
            "suggestion_enabled",
            "title_generation",
            "max_history",
            "compaction",
            "max_total_tokens",
            "remind_within_steps",
            "backup_answer",
            "compaction_default",
            "max_agent_steps",
            "file_upload",
            "vision",
            "required_tools",
            "subagents",
            "hidden",
            "oversight_policy",
            "active",
            "created_at",
            "updated_at",
        ]


class AgentMemberSerializer(serializers.Serializer):
    user_id = serializers.CharField()
    email = serializers.SerializerMethodField()
    first_name = serializers.SerializerMethodField()
    last_name = serializers.SerializerMethodField()
    can_manage = serializers.BooleanField()
    created_at = serializers.DateTimeField()

    def get_email(self, obj: Any) -> str:
        return getattr(obj.user, "email", "") or ""

    def get_first_name(self, obj: Any) -> str:
        return getattr(obj.user, "first_name", "") or ""

    def get_last_name(self, obj: Any) -> str:
        return getattr(obj.user, "last_name", "") or ""


class AgentGroupMemberSerializer(serializers.Serializer):
    group_id = serializers.IntegerField()
    group_name = serializers.CharField(source="group.name")
    can_manage = serializers.BooleanField()
    created_at = serializers.DateTimeField()


class MemoryOutSerializer(serializers.Serializer):
    id = serializers.CharField()
    name = serializers.CharField()
    slug = serializers.CharField()
    description = serializers.CharField(allow_blank=True)
    is_public = serializers.BooleanField()
    document_count = serializers.IntegerField()
    created_at = serializers.CharField()
    updated_at = serializers.CharField()


class MemoryWithPermissionsSerializer(MemoryOutSerializer):
    permissions = ObjectPermissionsSerializer()


class DocumentSerializer(serializers.Serializer):
    id = serializers.CharField()
    file = serializers.CharField(allow_blank=True)
    content = serializers.CharField(allow_blank=True)
    extraction = PydanticField(allow_null=True)
    file_name = serializers.CharField(allow_blank=True)
    data = serializers.DictField()
    file_size = serializers.IntegerField()
    content_type = serializers.CharField(allow_blank=True)
    file_extension = serializers.CharField(allow_blank=True)
    status = serializers.CharField()
    error = serializers.CharField(allow_blank=True)
    error_code = serializers.CharField(allow_blank=True)
    processing_step = serializers.CharField(allow_null=True)
    created_at = serializers.CharField()
    updated_at = serializers.CharField()


class DocumentStatusSerializer(serializers.Serializer):
    id = serializers.CharField()
    status = serializers.CharField()
    error = serializers.CharField(allow_blank=True)
    error_code = serializers.CharField(allow_blank=True)
    processing_step = serializers.CharField(allow_null=True)
    task = PydanticField(allow_null=True)


class UploadResultSerializer(serializers.Serializer):
    id = serializers.CharField()
    status = serializers.CharField()
    processing_step = serializers.CharField(allow_null=True)
    task_id = serializers.CharField(allow_null=True)


class ThreadMemorySerializer(serializers.Serializer):
    id = serializers.CharField()
    name = serializers.CharField()
    description = serializers.CharField(allow_blank=True)
    document_count = serializers.IntegerField()
    active = serializers.BooleanField()
    created_at = serializers.CharField()


class MemoryMemberSerializer(serializers.Serializer):
    user_id = serializers.CharField()
    email = serializers.CharField()
    first_name = serializers.CharField()
    last_name = serializers.CharField()
    can_manage = serializers.BooleanField()
    created_at = serializers.CharField()


class MemoryGroupMemberSerializer(serializers.Serializer):
    group_id = serializers.IntegerField()
    group_name = serializers.CharField()
    can_manage = serializers.BooleanField()
    created_at = serializers.CharField()


class UploadSettingsSerializer(serializers.Serializer):
    max_upload_size = serializers.IntegerField()
    allowed_mime_types = serializers.ListField(child=serializers.CharField())


class IntegrationSerializer(serializers.Serializer):
    name = serializers.CharField()
    label = serializers.CharField()
    hint = serializers.CharField(allow_blank=True)
    kind = serializers.CharField()
    status = serializers.CharField()
    supports_connect = serializers.BooleanField()
    supports_test = serializers.BooleanField()
    connect_kind = serializers.CharField(allow_null=True)
    detail = serializers.CharField(allow_null=True)
    connected = serializers.BooleanField(allow_null=True)
    tool_names = serializers.ListField(child=serializers.CharField())
    can_choose_tools = serializers.BooleanField()
    available_tool_names = serializers.ListField(child=serializers.CharField())
    category = serializers.CharField(allow_blank=True)
    description = serializers.CharField(allow_blank=True)
    homepage = serializers.CharField(allow_blank=True)
    icon_url = serializers.CharField(allow_blank=True)


class IntegrationToolsSerializer(serializers.Serializer):
    tools = serializers.ListField(child=serializers.CharField(), allow_empty=True)


class WorkflowSerializer(serializers.ModelSerializer):
    title = serializers.SerializerMethodField()
    ready = serializers.SerializerMethodField()
    issues = serializers.SerializerMethodField()

    class Meta:
        model = Workflow
        fields = ["id", "name", "slug", "title", "definition", "active", "ready", "issues"]

    def get_title(self, record: Workflow) -> str:
        return str(record.definition.get("title") or "")

    def get_issues(self, record: Workflow) -> list[dict[str, str]]:
        return [issue.model_dump() for issue in get_stored_workflow_issues(record)]

    def get_ready(self, record: Workflow) -> bool:
        return not get_stored_workflow_issues(record)


class StepRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = StepRun
        fields = [
            "id",
            "sequence",
            "step_name",
            "output",
            "status",
            "error",
            "detail",
            "turn_id",
            "started_at",
            "completed_at",
        ]


class WorkflowRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = WorkflowRun
        fields = [
            "id",
            "workflow_id",
            "workflow_key",
            "status",
            "attempt",
            "trigger",
            "outputs",
            "error",
            "created_at",
            "started_at",
            "completed_at",
        ]


class WorkflowRunDetailSerializer(WorkflowRunSerializer):
    steps = StepRunSerializer(many=True, read_only=True)

    class Meta(WorkflowRunSerializer.Meta):
        fields = [*WorkflowRunSerializer.Meta.fields, "steps"]


class WorkflowTriggerSerializer(serializers.Serializer):
    workflow = serializers.CharField()
    workflow_id = serializers.CharField(allow_null=True)
    name = serializers.CharField()
    kind = serializers.CharField()
    cron = serializers.CharField(allow_blank=True)
    timezone = serializers.CharField(allow_blank=True)
    event = serializers.CharField(allow_blank=True)
    run_as = serializers.CharField(allow_blank=True)
    enabled = serializers.BooleanField()
    paused = serializers.BooleanField()
    next_run_at = serializers.CharField(allow_null=True)
    last_fired_at = serializers.CharField(allow_null=True)
    last_run = WorkflowRunSerializer(allow_null=True)
