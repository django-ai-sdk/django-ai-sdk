from __future__ import annotations

import pytest
from django_ai_sdk.integrations.base import IntegrationStatus
from django_ai_sdk.integrations.messaging import (
    MessengerIntegration,
    NotDelivered,
    Recipient,
    send,
    split_text,
)
from django_ai_sdk.integrations.registry import register, reset_registry
from django_ai_sdk.integrations.webhooks.base import InboundEvent, WebhookIntegration
from django_ai_sdk.integrations.weather.integration import WeatherIntegration


class EchoIntegration(WebhookIntegration, MessengerIntegration):
    name = "echo"
    label = "Echo"

    def __init__(self) -> None:
        self.sent: list[tuple[Recipient, str]] = []
        self.accepts = True

    def verify(self, request):
        return True

    def parse(self, request):
        return None

    async def reply(self, event, text):
        pass

    async def send(self, to, text):
        self.sent.append((to, text))
        return self.accepts

    async def get_status(self, user=None, agent=None):
        return IntegrationStatus.ACTIVE


class SilentIntegration(MessengerIntegration):
    pass


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def build_event(**overrides):
    fields = {
        "integration": "echo",
        "event_id": "1",
        "text": "hi",
        "conversation_id": "C1",
        "thread_ref": "T1",
    }
    return InboundEvent(**{**fields, **overrides})


class TestRecipient:
    def test_a_recipient_survives_a_round_trip_through_json(self):
        to = Recipient(integration="slack", conversation_id="C0123", thread_ref="17.5")
        assert Recipient.model_validate_json(to.model_dump_json()) == to

    def test_the_thread_is_optional(self):
        assert Recipient(integration="slack", conversation_id="C0123").thread_ref == ""


class TestMixinDefaults:
    def test_a_reply_goes_where_the_event_came_from(self):
        to = EchoIntegration().get_recipient(build_event())
        assert to == Recipient(integration="echo", conversation_id="C1", thread_ref="T1")

    async def test_send_without_an_implementation_reports_failure(self, caplog):
        to = Recipient(integration="silent", conversation_id="C1")
        assert await SilentIntegration().send(to, "hi") is False
        assert "SilentIntegration" in caplog.text

    async def test_ask_without_buttons_sends_the_text(self):
        integration = EchoIntegration()
        to = Recipient(integration="echo", conversation_id="C1")
        assert await integration.ask(to, "Go?", [("Yes", "y"), ("No", "n")]) is True
        assert integration.sent == [(to, "Go?")]

    def test_the_chunk_length_splits_with_split_text(self):
        integration = EchoIntegration()
        integration.max_chunk_length = 10
        assert split_text("aaaa bbbb cccc", max_length=integration.max_chunk_length) == [
            "aaaa bbbb",
            "cccc",
        ]


class TestSend:
    async def test_it_goes_through_the_named_integration(self):
        integration = EchoIntegration()
        register(integration)
        to = Recipient(integration="echo", conversation_id="C1")
        await send(to, "**Deploy done.**")
        assert integration.sent == [(to, "**Deploy done.**")]

    async def test_a_refused_message_raises(self):
        integration = EchoIntegration()
        integration.accepts = False
        register(integration)
        with pytest.raises(NotDelivered):
            await send(Recipient(integration="echo", conversation_id="C1"), "hi")

    async def test_an_unknown_integration_raises(self):
        with pytest.raises(NotDelivered):
            await send(Recipient(integration="nope", conversation_id="C1"), "hi")

    async def test_an_integration_that_cannot_message_raises(self):
        register(WeatherIntegration())
        with pytest.raises(NotDelivered):
            await send(Recipient(integration="weather", conversation_id="C1"), "hi")

    def test_not_delivered_is_a_user_error(self):
        from django_ai_sdk.errors import UserError

        assert issubclass(NotDelivered, UserError)


class TestSplitText:
    def test_short_text_is_one_piece(self):
        assert split_text("hello", max_length=100) == ["hello"]

    def test_empty_text_is_one_empty_piece(self):
        assert split_text("", max_length=100) == [""]

    def test_it_prefers_a_paragraph_break(self):
        text = "a" * 60 + "\n\n" + "b" * 60
        assert split_text(text, max_length=100) == ["a" * 60, "b" * 60]

    def test_it_falls_back_to_a_line_break(self):
        text = "a" * 60 + "\n" + "b" * 60
        assert split_text(text, max_length=100) == ["a" * 60, "b" * 60]

    def test_it_falls_back_to_a_space(self):
        text = "a" * 60 + " " + "b" * 60
        assert split_text(text, max_length=100) == ["a" * 60, "b" * 60]

    def test_a_word_longer_than_the_limit_is_cut(self):
        assert split_text("x" * 250, max_length=100) == ["x" * 100, "x" * 100, "x" * 50]

    def test_every_piece_fits(self):
        text = " ".join(["word"] * 2000)
        assert all(len(piece) <= 100 for piece in split_text(text, max_length=100))

