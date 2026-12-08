from __future__ import annotations

from uuid import uuid4

import pytest
from django.test.utils import override_settings
from django_ai_sdk.agents.models import AgentSettings
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.errors import UserError
from django_ai_sdk.memories.services import MemoryService
from django_ai_sdk.permissions import (
    AgentDefaultPermission,
    Operation,
    PermissionDenied,
)
from tests.factories.db import UserFactory


@pytest.mark.django_db
def test_runtime_agents_order_by_position_then_name():
    for name, position in [("b", None), ("a", None), ("c", 2), ("d", 1)]:
        AgentSettings.objects.create(name=name, slug=str(uuid4()), position=position)
    assert list(AgentSettings.objects.values_list("name", flat=True)) == ["d", "c", "a", "b"]


def test_reindex_is_a_manage_operation():
    assert Operation.REINDEX in AgentDefaultPermission.MANAGE


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
@override_settings(AI_SDK_ALLOWED_MODELS=["good"])
async def test_allowed_models_gate_runtime_agents():
    user = await UserFactory.acreate()
    with pytest.raises(UserError):
        await AgentService.create_runtime_agent({"name": "x", "model": "bad"}, user=user)
    config = await AgentService.create_runtime_agent({"name": "x", "model": "good"}, user=user)
    with pytest.raises(UserError):
        await AgentService.update_runtime_agent(str(config.id), {"model": "bad"}, user=user)


@pytest.mark.asyncio
@override_settings(AI_SDK_SOURCE_FILE_DOWNLOAD=False)
async def test_source_file_download_can_be_turned_off():
    with pytest.raises(PermissionDenied):
        await MemoryService.get_source_file(str(uuid4()), user=None)
