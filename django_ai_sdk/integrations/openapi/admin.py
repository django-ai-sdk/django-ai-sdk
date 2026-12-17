from __future__ import annotations

from django import forms
from django.contrib import admin

from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig


class OpenAPIIntegrationConfigForm(forms.ModelForm):
    new_key = forms.CharField(
        label="Key",
        required=False,
        widget=forms.PasswordInput(render_value=False),
        help_text="Leave blank to keep the existing key.",
    )

    class Meta:
        model = OpenAPIIntegrationConfig
        exclude = ("key",)

    def save(self, commit: bool = True) -> OpenAPIIntegrationConfig:
        instance = super().save(commit=False)
        if key := self.cleaned_data.get("new_key"):
            instance.set_key(key)
        if commit:
            instance.save()
        return instance


@admin.register(OpenAPIIntegrationConfig)
class OpenAPIIntegrationConfigAdmin(admin.ModelAdmin):
    form = OpenAPIIntegrationConfigForm
    list_display = ("name", "label", "enabled", "updated_at")
    list_filter = ("enabled",)
    search_fields = ("name", "label")
