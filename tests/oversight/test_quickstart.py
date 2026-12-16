from __future__ import annotations

import asyncio
import contextlib
import re
import sys
import textwrap
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from django.test import override_settings

from django_ai_sdk.oversight.models import ReviewItem, Turn
from tests.oversight.helpers import chat, oversight_parts, text_of

GUIDE = Path(__file__).resolve().parents[2] / "docs/content/oversight/oversight.md"
QUESTION = "My key sk-proj-abcdefghijklmnopqrstuvwxyz0123 stopped working. My lawyer will hear of this."


def quickstart_blocks() -> dict[str, str]:
    text = GUIDE.read_text(encoding="utf-8")
    section = text.split("\n## Quickstart\n", 1)[1].split("\n## ", 1)[0]
    blocks = {}
    for part in re.split(r"(?m)^### ", section)[1:]:
        heading, body = part.split("\n", 1)
        blocks[heading.strip()] = re.findall(r"```(?:python|json)\n(.*?)```", body, re.S)
    return blocks


@pytest.fixture
def only_the_quickstart(registry_snapshot):
    """Only the quickstart's policy and the pack it extends."""
    from django_ai_sdk.oversight.packs.security import SecurityPack

    registry_snapshot.reset_registry()
    registry_snapshot.register_policy(SecurityPack)


@pytest.fixture
def agents(monkeypatch):
    """The model is never called, but the run warms its generator before the gate hook,
    so the generator needs a key to build its client.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-used")
    from django_ai_sdk.agents.registry import registry

    module = types.ModuleType("myapp.agents")
    with (
        patch.object(registry, "register", side_effect=lambda cls: cls),
        patch.dict(sys.modules, {"myapp": types.ModuleType("myapp"), "myapp.agents": module}),
    ):
        exec(compile(quickstart_blocks()["Declare a guard"][0], str(GUIDE), "exec"), vars(module))
        yield module


@contextlib.contextmanager
def answering(agent: type, seen: list[str]):
    """The model answers "On its way." and `seen` gets each question it was sent."""
    from django_ai_sdk.testing import FakeLLM

    fake = FakeLLM("On its way.")
    with patch.object(agent, "llm", fake):
        yield
    seen.extend(next(m.text for m in reversed(call) if m.role.value == "user") for call in fake.calls)


async def run_block(code: str, namespace: dict) -> dict:
    source = "async def _block():\n" + textwrap.indent(code, "    ") + "\n    return locals()\n"
    exec(compile(source, str(GUIDE), "exec"), namespace)
    return await namespace["_block"]()


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestQuickstart:
    def test_a_fresh_install_has_nothing_to_report(self, only_the_quickstart, agents):
        from django_ai_sdk.oversight.checks import check_oversight

        with (
            override_settings(AI_SDK_OVERSIGHT={}),
            patch("django_ai_sdk.agents.registry.registry.all", lambda: {"s": agents.SupportAgent}),
        ):
            assert [m.id for m in check_oversight()] == []

    async def test_running_it_masks_the_key_and_queues_the_turn(self, agents):
        import json

        code, shown = quickstart_blocks()["Run it"]
        seen = []
        with answering(agents.SupportAgent, seen):
            found = await run_block(code, {"SupportAgent": agents.SupportAgent})
        assert found["question"] == QUESTION
        assert seen == [json.loads(shown)["input"]]
        turn = await Turn.objects.aget()
        assert turn.outcome == "masked"
        review = await ReviewItem.objects.aget()
        assert (review.turn_id, review.queue) == (turn.id, "legal")

    async def test_chat_tells_the_client_what_the_model_saw(self, agents):
        import json

        shown = json.loads(quickstart_blocks()["Run it"][1])
        with answering(agents.SupportAgent, []):
            parts = await chat(agents.SupportAgent(), QUESTION)
        told = oversight_parts(parts)
        assert len(told) == 1
        assert set(told[0]) == set(shown)
        assert {k: told[0][k] for k in ("stage", "outcome", "input")} == {
            k: shown[k] for k in ("stage", "outcome", "input")
        }
        assert text_of(parts) == "On its way."

    async def test_its_tests_pass(self, agents):
        namespace: dict = {}
        exec(compile(quickstart_blocks()["Test it"][0], str(GUIDE), "exec"), namespace)
        tests = [fn for name, fn in namespace.items() if name.startswith("test_")]
        assert len(tests) == 3
        for test in tests:
            await test()

    async def test_an_ordinary_question_reaches_the_model(self, agents):
        from django_ai_sdk.common import ChatMessage

        with answering(agents.SupportAgent, []):
            answer = await agents.SupportAgent().run(
                [ChatMessage(role="user", content="Where is my refund?")]
            )
        assert answer == "On its way."
        assert (await Turn.objects.aget()).outcome == "allowed"


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestQuickstartWithAModelJudge:
    def test_check_deploy_has_nothing_to_report_for_a_queue(self, only_the_quickstart, agents):
        from django_ai_sdk.oversight.checks import check_oversight_deploy

        judge = {"JUDGES": {"classifier": {"kind": "llm", "model": "m"}}}
        with (
            override_settings(AI_SDK_OVERSIGHT=judge),
            patch(
                "django_ai_sdk.agents.registry.registry.all", lambda: {"s": agents.SupportAgent()}
            ),
        ):
            assert "ai_sdk.oversight.E013" not in [m.id for m in check_oversight_deploy()]

    async def test_a_slow_judge_leaves_the_turn_unqueued(self, agents):
        from django_ai_sdk.oversight import register_judge
        from django_ai_sdk.oversight.judges.base import Judge
        from tests.oversight.helpers import gate

        class Slow(Judge):
            async def answer(self, lens, context):
                await asyncio.sleep(5)

        register_judge("classifier", Slow())
        with override_settings(AI_SDK_OVERSIGHT={"DEADLINE_MS": {"gate": 200}}):
            result = await gate("guard", "I'll take this to court.")
        assert not result.blocked and result.rules == []
