from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import pytest
from django.core.cache import cache
from django.db import IntegrityError
from django.test import override_settings
from django_ai_sdk import models as sdk_models
from django_ai_sdk.integrations.messaging import (
    NotDelivered,
    Recipient,
    link_account,
    get_linked_user,
    send_to_user,
)
from django_ai_sdk.integrations.models import LinkedAccount
from django_ai_sdk.integrations.registry import register, reset_registry
from django_ai_sdk.integrations.slack.integration import SlackIntegration
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration
from django_ai_sdk.integrations.webhooks.base import InboundEvent
from django_ai_sdk.integrations.webhooks.tasks import run_inbound
from django_ai_sdk.storage.memory import MemoryStorageAdapter, MemoryStore
from slack_sdk.web.async_client import AsyncWebClient

from tests.factories.db import UserFactory

pytestmark = pytest.mark.django_db(transaction=True)

CONFIG = {
    "telegram": {"BOT_TOKEN": "1:t", "WEBHOOK_SECRET": "s", "ALLOW_FROM": "*"},
    "slack": {"BOT_TOKEN": "xoxb-t", "SIGNING_SECRET": "s", "ALLOW_FROM": "*"},
}


@pytest.fixture(autouse=True)
def registered_messengers():
    reset_registry()
    cache.clear()
    register(TelegramIntegration())
    register(SlackIntegration())
    with override_settings(AI_SDK_INTEGRATIONS=CONFIG):
        yield
    reset_registry()
    cache.clear()


def build_event(integration="telegram", sender="848151", conversation="848151", **fields):
    return InboundEvent(
        integration=integration,
        event_id="1",
        text="hi",
        conversation_id=conversation,
        external_user_id=sender,
        **fields,
    )


def ok_response():
    return AsyncMock(return_value=Mock(json=Mock(return_value={"ok": True})))


class TestLinkAccount:
    async def test_a_private_chat_links_the_sender_and_their_chat(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        link = await link_account(ada, build_event(), display_name="Ada")
        assert (link.user_id, link.external_user_id, link.conversation_id) == (
            ada.pk,
            "848151",
            "848151",
        )
        assert link.display_name == "Ada"

    async def test_a_group_message_links_the_sender_without_the_group(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        link = await link_account(ada, build_event(conversation="-100200"))
        assert link.conversation_id == ""

    async def test_a_slack_direct_message_is_their_chat(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        link = await link_account(ada, build_event("slack", sender="U1", conversation="D9"))
        assert link.conversation_id == "D9"

    async def test_linking_again_moves_the_sender_and_keeps_their_chat(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        bob = await UserFactory.acreate(email="bob@example.com")
        await link_account(ada, build_event())
        link = await link_account(bob, build_event(conversation="-100200"))
        assert link.user_id == bob.pk
        assert link.conversation_id == "848151"
        assert await LinkedAccount.objects.acount() == 1

    async def test_an_event_without_a_sender_cannot_be_linked(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        with pytest.raises(ValueError):
            await link_account(ada, build_event(sender=""))

    async def test_one_sender_has_one_link_per_integration(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await LinkedAccount.objects.acreate(
            user=ada, integration_name="telegram", external_user_id="1"
        )
        with pytest.raises(IntegrityError):
            await LinkedAccount.objects.acreate(
                user=ada, integration_name="telegram", external_user_id="1"
            )

    def test_the_core_models_module_exports_it(self):
        assert sdk_models.LinkedAccount is LinkedAccount


class TestGetLinkedUser:
    async def test_a_linked_sender_is_their_user(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        assert await get_linked_user(build_event()) == ada

    async def test_the_same_id_on_another_integration_is_nobody(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        assert await get_linked_user(build_event("telegram-support")) is None

    async def test_an_inactive_user_is_nobody(self):
        ada = await UserFactory.acreate(email="ada@example.com", is_active=False)
        await link_account(ada, build_event())
        assert await get_linked_user(build_event()) is None

    async def test_an_unlinked_sender_is_nobody(self):
        assert await get_linked_user(build_event()) is None


class TestSendToUser:
    async def test_it_reaches_their_newest_link(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        await link_account(ada, build_event("slack", sender="U1", conversation="D9"))
        with patch.object(
            AsyncWebClient, "chat_postMessage", autospec=True, return_value={"ok": True}
        ) as post:
            to = await send_to_user(ada, "Your report is ready.")
        assert to == Recipient(integration="slack", conversation_id="D9")
        assert post.await_args.kwargs["channel"] == "D9"

    async def test_via_picks_the_integration(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        await link_account(ada, build_event("slack", sender="U1", conversation="D9"))
        post = ok_response()
        with patch("httpx2.AsyncClient.post", post):
            to = await send_to_user(ada, "**Ready.**", via="telegram")
        assert to == Recipient(integration="telegram", conversation_id="848151")
        assert post.await_args.kwargs["json"]["text"] == "Ready."
        assert post.await_args.kwargs["json"]["entities"] == [
            {"type": "bold", "offset": 0, "length": 6}
        ]

    async def test_a_link_without_their_chat_messages_their_id(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event("slack", sender="U1", conversation="C5"))
        opened = {"ok": True, "channel": {"id": "D9"}}
        with (
            patch.object(AsyncWebClient, "conversations_open", autospec=True, return_value=opened),
            patch.object(
                AsyncWebClient, "chat_postMessage", autospec=True, return_value={"ok": True}
            ) as post,
        ):
            to = await send_to_user(ada, "hi")
        assert to.conversation_id == "U1"
        assert post.await_args.kwargs["channel"] == "D9"

    async def test_no_link_raises(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        with pytest.raises(NotDelivered):
            await send_to_user(ada, "hi")

    async def test_no_link_on_via_raises(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        with pytest.raises(NotDelivered):
            await send_to_user(ada, "hi", via="slack")

    async def test_a_refused_message_raises(self):
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        refusal = AsyncMock(return_value=Mock(json=Mock(return_value={"ok": False})))
        with patch("httpx2.AsyncClient.post", refusal), pytest.raises(NotDelivered):
            await send_to_user(ada, "hi")


class TestInboundRunsAsTheLinkedUser:
    async def run_and_get_user(self, config=None):
        agent = Mock(name="agent", run=AsyncMock(return_value="ahoy"), storage_adapter=None)
        settings = {**CONFIG, "telegram": {**CONFIG["telegram"], **(config or {})}}
        with (
            override_settings(AI_SDK_INTEGRATIONS=settings),
            patch.object(TelegramIntegration, "resolve_agent", return_value=agent),
            patch("httpx2.AsyncClient.post", ok_response()),
        ):
            await run_inbound(build_event().model_dump())
        return agent.run.await_args.kwargs["user"]

    async def test_a_linked_sender_is_answered_as_their_user(self):
        await UserFactory.acreate(email="bot@example.com")
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())
        assert await self.run_and_get_user({"RUN_AS": "bot@example.com"}) == ada

    async def test_an_unlinked_sender_is_answered_as_run_as(self):
        bot = await UserFactory.acreate(email="bot@example.com")
        assert await self.run_and_get_user({"RUN_AS": "bot@example.com"}) == bot

    async def test_an_inactive_linked_user_falls_back_to_run_as(self):
        bot = await UserFactory.acreate(email="bot@example.com")
        ada = await UserFactory.acreate(email="ada@example.com", is_active=False)
        await link_account(ada, build_event())
        assert await self.run_and_get_user({"RUN_AS": "bot@example.com"}) == bot


class TestGroupThreadsPerLinkedUser:
    @pytest.fixture(autouse=True)
    def memory_store(self):
        MemoryStore.clear()
        yield
        MemoryStore.clear()

    async def run_and_get_thread(self, event):
        cache.clear()
        agent = Mock(
            name="agent",
            model="test-model",
            max_history=40,
            storage_adapter=MemoryStorageAdapter,
            run=AsyncMock(return_value="ahoy"),
        )
        agent.agent_id = "agent-demo"
        settings = {**CONFIG, "telegram": {**CONFIG["telegram"], "RUN_AS": "bot@example.com"}}
        with (
            override_settings(AI_SDK_INTEGRATIONS=settings),
            patch.object(TelegramIntegration, "resolve_agent", return_value=agent),
            patch("django_ai_sdk.memories.services.MemoryService.link_memories", AsyncMock()),
            patch("httpx2.AsyncClient.post", ok_response()),
        ):
            await run_inbound(event.model_dump())
        return await MemoryStorageAdapter.get_thread(agent.run.await_args.kwargs["thread_id"])

    async def test_linked_users_in_a_group_get_their_own_threads(self):
        await UserFactory.acreate(email="bot@example.com")
        ada = await UserFactory.acreate(email="ada@example.com")
        bob = await UserFactory.acreate(email="bob@example.com")
        await link_account(ada, build_event(sender="1"))
        await link_account(bob, build_event(sender="2"))

        ada_thread = await self.run_and_get_thread(build_event(sender="1", conversation="-100"))
        bob_thread = await self.run_and_get_thread(build_event(sender="2", conversation="-100"))

        assert ada_thread.id != bob_thread.id
        assert ada_thread.user_id == str(ada.pk)
        assert bob_thread.user_id == str(bob.pk)

    async def test_unlinked_senders_in_a_group_share_the_conversation_thread(self):
        bot = await UserFactory.acreate(email="bot@example.com")

        first = await self.run_and_get_thread(build_event(sender="1", conversation="-100"))
        second = await self.run_and_get_thread(build_event(sender="2", conversation="-100"))

        assert first.id == second.id
        assert first.user_id == str(bot.pk)
        assert first.metadata["webhook_scope"] == "ai-sdk:webhook:telegram:-100"

    async def test_a_direct_message_keeps_the_conversation_thread(self):
        await UserFactory.acreate(email="bot@example.com")
        ada = await UserFactory.acreate(email="ada@example.com")
        await link_account(ada, build_event())

        thread = await self.run_and_get_thread(build_event())

        assert thread.user_id == str(ada.pk)
        assert thread.metadata["webhook_scope"] == "ai-sdk:webhook:telegram:848151"
