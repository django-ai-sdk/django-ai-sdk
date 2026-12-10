from __future__ import annotations

from typing import Any

from django import forms
from django.contrib import admin

from django_ai_sdk.conversation.models import Message, MessageFeedback, Thread
from django_ai_sdk.integrations.models import IntegrationAccount, LinkedAccount


class MessageFeedbackInline(admin.TabularInline):
    model = MessageFeedback
    extra = 1
    readonly_fields = ("id", "created_at")
    fields = ("user", "rating", "feedback", "created_at")


@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ("id", "thread", "get_role", "created_at")
    search_fields = ("result",)
    readonly_fields = ("id", "thread", "result", "created_at")
    fields = ("id", "thread", "result", "is_deleted", "created_at")
    inlines = (MessageFeedbackInline,)

    def get_role(self, obj: Message) -> str:
        return obj.result.get("role", "")


@admin.register(MessageFeedback)
class MessageFeedbackAdmin(admin.ModelAdmin):
    list_display = ("id", "message", "user", "rating", "feedback_preview", "created_at")
    list_filter = ("rating", "created_at")
    search_fields = ("feedback",)
    readonly_fields = ("id", "message", "created_at")
    fields = ("id", "message", "user", "rating", "feedback", "created_at")

    @admin.display(description="Feedback")
    def feedback_preview(self, obj: MessageFeedback) -> str:
        if len(obj.feedback) > 60:
            return obj.feedback[:60] + "..."
        return obj.feedback


@admin.register(Thread)
class ThreadAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "user", "message_count", "created_at")
    search_fields = ("title",)
    readonly_fields = ("id", "created_at", "updated_at")


class IntegrationAccountForm(forms.ModelForm):
    new_secrets = forms.JSONField(
        required=False,
        label="Secrets",
        widget=forms.Textarea(attrs={"rows": 6}),
        help_text=(
            'Keys of an AI_SDK_INTEGRATIONS entry, e.g. {"BOT_TOKEN": "...", "ALLOW_FROM": "*"}. '
            "Stored encrypted and never shown again; leave blank to keep the current ones, "
            "or enter {} to clear them."
        ),
    )

    class Meta:
        model = IntegrationAccount
        exclude = ("secrets",)

    def clean_new_secrets(self) -> dict[str, Any] | None:
        value = self.cleaned_data.get("new_secrets")
        if value is not None and not isinstance(value, dict):
            raise forms.ValidationError("Enter a JSON object.")
        return value

    def save(self, commit: bool = True) -> IntegrationAccount:
        instance = super().save(commit=False)
        new_secrets = self.cleaned_data.get("new_secrets")
        if new_secrets is not None:
            instance.set_secrets(new_secrets)
        if commit:
            instance.save()
        return instance


@admin.register(IntegrationAccount)
class IntegrationAccountAdmin(admin.ModelAdmin):
    form = IntegrationAccountForm
    list_display = ("name", "integration_type", "label", "owner", "enabled", "updated_at")
    list_filter = ("integration_type", "enabled")
    list_select_related = ("owner",)
    search_fields = ("name", "label", "integration_type")
    readonly_fields = ("stored_secret_keys", "created_at", "updated_at")
    fields = (
        "integration_type",
        "name",
        "label",
        "stored_secret_keys",
        "new_secrets",
        "enabled",
        "owner",
        "created_at",
        "updated_at",
    )

    @admin.display(description="Stored keys")
    def stored_secret_keys(self, obj: IntegrationAccount) -> str:
        return ", ".join(sorted(obj.get_secrets())) or "-"


@admin.register(LinkedAccount)
class LinkedAccountAdmin(admin.ModelAdmin):
    list_display = ("user", "integration_name", "external_user_id", "created_at")
    list_filter = ("integration_name",)
    list_select_related = ("user",)
    search_fields = ("integration_name", "external_user_id", "display_name")
    raw_id_fields = ("user",)
    readonly_fields = ("created_at",)
