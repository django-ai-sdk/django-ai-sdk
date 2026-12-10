from __future__ import annotations

from django import forms
from django.contrib import admin

from django_ai_sdk.integrations.openapi.models import OpenAPICredential, OpenAPIIntegrationConfig


class OpenAPIIntegrationConfigForm(forms.ModelForm):
    shared_key = forms.CharField(
        required=False,
        widget=forms.PasswordInput(render_value=False),
        help_text="Leave blank to keep the existing key. Only used when key_mode='shared'.",
    )

    class Meta:
        model = OpenAPIIntegrationConfig
        fields = "__all__"

    def save(self, commit: bool = True) -> OpenAPIIntegrationConfig:
        instance = super().save(commit=False)
        if key := self.cleaned_data.get("shared_key"):
            instance.set_shared_key(key)
        elif instance.pk:
            # The form field is write-only: an empty one keeps the stored key.
            instance.shared_key = (
                OpenAPIIntegrationConfig.objects.filter(pk=instance.pk)
                .values_list("shared_key", flat=True)
                .first()
                or ""
            )
        if commit:
            instance.save()
        return instance


@admin.register(OpenAPIIntegrationConfig)
class OpenAPIIntegrationConfigAdmin(admin.ModelAdmin):
    form = OpenAPIIntegrationConfigForm
    list_display = ("name", "label", "key_mode", "enabled", "updated_at")
    list_filter = ("key_mode", "enabled")
    search_fields = ("name", "label")
    readonly_fields = ("server", "tools")


@admin.register(OpenAPICredential)
class OpenAPICredentialAdmin(admin.ModelAdmin):
    list_display = ("integration_name", "user", "updated_at")
    search_fields = ("integration_name",)
    exclude = ("key",)
    readonly_fields = ("user", "integration_name", "created_at", "updated_at")
