from __future__ import annotations

import pytest
from django_ai_sdk.agents.config import get_runtime_agent_class
from django_ai_sdk.agents.models import AgentUser
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.errors import UserError
from django_ai_sdk.oversight.authoring.schemas import PolicyIn
from django_ai_sdk.oversight.authoring.services import AuthoringService
from django_ai_sdk.permissions import PermissionDenied

from tests.factories.db import UserFactory
from tests.oversight.authoring.helpers import AUTHOR, VIEW, refunds
from tests.oversight.review.helpers import reader


@pytest.mark.django_db(transaction=True)
class TestAPolicyPerRuntimeAgent:
    async def test_the_agent_runs_the_policy_its_settings_name(self):
        user = await reader(AUTHOR)
        config = await AgentService.create_runtime_agent(
            {"name": "Desk", "oversight_policy": "au-base"}, user=user
        )

        policy = await get_runtime_agent_class(config.agent)(config).get_oversight()

        assert policy.name == "au-base"

    async def test_empty_leaves_the_choice_to_the_class(self):
        user = await UserFactory.acreate()
        config = await AgentService.create_runtime_agent({"name": "Desk"}, user=user)
        assert await get_runtime_agent_class(config.agent)(config).get_oversight() is None

    async def test_an_unknown_policy_is_refused(self):
        user = await reader(AUTHOR)
        with pytest.raises(UserError, match="Unknown oversight policy"):
            await AgentService.create_runtime_agent(
                {"name": "Desk", "oversight_policy": "nope"}, user=user
            )
        config = await AgentService.create_runtime_agent({"name": "Desk"}, user=user)
        with pytest.raises(UserError, match="Unknown oversight policy"):
            await AgentService.update_runtime_agent(
                str(config.id), {"oversight_policy": "nope"}, user=user
            )

    async def test_an_authored_policy_an_agent_runs_is_not_deleted_or_turned_off(self):
        author = await reader(AUTHOR, VIEW)
        await AuthoringService.save_policy("refunds", PolicyIn(**refunds()), user=author)
        await AgentService.create_runtime_agent(
            {"name": "Desk", "oversight_policy": "refunds"}, user=author
        )

        with pytest.raises(UserError, match="run it"):
            await AuthoringService.delete_policy("refunds", user=author)
        with pytest.raises(UserError, match="run it"):
            await AuthoringService.set_active("refunds", False, user=author)
        policy = await AuthoringService.get_policy("refunds", user=author)
        assert policy is not None and policy.is_active
        assert await AuthoringService.set_active("refunds", True, user=author)

    async def test_only_an_author_picks_or_clears_a_policy(self):
        author = await reader(AUTHOR)
        config = await AgentService.create_runtime_agent(
            {"name": "Desk", "oversight_policy": "au-base"}, user=author
        )
        manager = await UserFactory.acreate()
        await AgentUser.objects.acreate(agent=config, user=manager, can_manage=True)

        for policy in ("default", ""):
            with pytest.raises(PermissionDenied):
                await AgentService.update_runtime_agent(
                    str(config.id), {"oversight_policy": policy}, user=manager
                )
        await AgentService.update_runtime_agent(
            str(config.id), {"oversight_policy": "au-base", "name": "Desk 2"}, user=manager
        )
        with pytest.raises(PermissionDenied):
            await AgentService.create_runtime_agent(
                {"name": "Mine", "oversight_policy": "au-base"}, user=manager
            )

    async def test_under_must_extend_a_policy_builds_on_it(self, settings):
        settings.AI_SDK_OVERSIGHT_AUTHORING = {"MUST_EXTEND": ["au-base"]}
        author = await reader(AUTHOR)
        with pytest.raises(UserError, match="must extend"):
            await AgentService.create_runtime_agent(
                {"name": "Desk", "oversight_policy": "security"}, user=author
            )
        config = await AgentService.create_runtime_agent(
            {"name": "Desk", "oversight_policy": "au-base"}, user=author
        )
        assert config.oversight_policy == "au-base"
