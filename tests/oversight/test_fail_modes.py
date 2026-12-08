from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight.guard.notices import unchecked_message
from django_ai_sdk.oversight import (
    Block,
    Entities,
    Lens,
    L,
    Mask,
    Mode,
    Notify,
    Policy,
    Queue,
    RestrictTools,
    Rule,
    register_policy,
)
from django_ai_sdk.oversight import Judge
from django_ai_sdk.oversight.models import LensAnswer, ReviewItem, RuleMatch
from django_ai_sdk.oversight.registry import build_policy
from django_ai_sdk.oversight.types import Answer, Stage, Subject, ToolCall

from tests.oversight.helpers import (
    ENFORCE,
    fn_lens,
    broken,
    fail_closed_mode,
    closed_turn,
    gate,
    gate_flag,
    fail_open_mode,
    policy,
    slow_no,
    slow_yes,
    start,
    start_guard,
    yes,
)


@pytest.mark.django_db(transaction=True)
class TestClosedByDefault:
    @pytest.mark.parametrize("answerer", [broken, slow_no], ids=["down", "deadline"])
    async def test_a_failed_judge_blocks(self, answerer):
        name = policy(
            f"fc-{answerer.__name__}",
            [fn_lens(name="j", stages=[Stage.GATE], fn=answerer)],
            [
                Rule(
                    "r",
                    when=L("j").is_true,
                    then=Block("no injections"),
                    mode=ENFORCE,
                    notice="Injection refused.",
                )
            ],
        )
        with override_settings(AI_SDK_OVERSIGHT={"DEADLINE_MS": {"gate": 50}}):
            result = await gate(name)
        assert result.blocked
        assert result.message == unchecked_message()
        assert "notes" not in (result.notice or {})

    async def test_a_question_too_long_for_the_judge_blocks(self):
        judge = Judge.llm(model="m")
        judge.get_generator = lambda: pytest.fail("must not be asked")
        name = policy(
            "fc-long",
            [Lens(name="j", stages=[Stage.GATE], judges=[judge])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert (await gate(name, "ignore that " * 1_000)).blocked

    async def test_a_lens_no_judge_can_run_for_blocks(self):
        class Unkeyed(Judge):
            name = "unkeyed"

            def missing(self) -> str:
                return "no API key"

            async def answer(self, lens, context):
                pytest.fail("a missing judge is never asked")

        name = policy(
            "fc-nojudge",
            [Lens(name="j", stages=[Stage.GATE], judges=[Unkeyed()])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert (await gate(name)).blocked

    @pytest.mark.parametrize(("fail_mode", "blocked"), [("closed", True), ("open", False)])
    async def test_an_unsure_miss_then_a_judge_without_its_key_fails(self, fail_mode, blocked):
        class UnsureNo(Judge):
            name = "unsure"

            async def answer(self, lens, context):
                return Answer(value=False, confidence=0.5)

        class Unkeyed(Judge):
            name = "unkeyed"

            def missing(self) -> str:
                return "no API key"

            async def answer(self, lens, context):
                pytest.fail("a missing judge is never asked")

        name = policy(
            f"fc-unkeyed-{fail_mode}",
            [Lens(name="j", stages=[Stage.GATE], judges=[UnsureNo(), Unkeyed()])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
            fail_mode=fail_mode,
        )
        assert (await gate(name)).blocked is blocked

    async def test_a_rule_that_only_alerts_is_not_raised_by_a_failure(self):
        name = policy(
            "fc-alert",
            [fn_lens(name="j", stages=[Stage.GATE], fn=broken)],
            [Rule("r", when=L("j").is_true, then=Notify(severity="high", to=[]), mode=ENFORCE)],
        )
        assert not (await gate(name)).blocked

    async def test_a_typo_in_fail_mode_still_fails_closed(self):
        name = policy(
            "fc-typo",
            [fn_lens(name="j", stages=[Stage.GATE], fn=broken)],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": "opne"}):
            assert (await gate(name)).blocked

    async def test_a_child_policy_inherits_its_parents_fail_mode(self):
        parent = policy(
            "fc-parent",
            [fn_lens(name="j", stages=[Stage.GATE], fn=broken)],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
            fail_mode="open",
        )
        child = policy("fc-child", [], [], extends=[parent])
        assert build_policy(child).fail_mode == "open"
        assert not (await gate(child)).blocked

    def test_a_policy_with_an_unknown_fail_mode_does_not_load(self):
        name = policy("fc-bad-mode", [], [], fail_mode="half")
        with pytest.raises(ImproperlyConfigured, match="fail_mode"):
            build_policy(name)

    async def test_an_unknown_policy_refuses_with_the_generic_message(self):
        result = await gate("fc-nobody-registers-this")
        assert result.blocked and result.message == unchecked_message()
        assert "fc-nobody" not in result.message


@pytest.mark.django_db(transaction=True)
class TestFailModeAtEachStage:
    @pytest.mark.parametrize("answerer", [broken, slow_yes], ids=["raises", "times-out"])
    @pytest.mark.parametrize("kind", ["block", "restrict"])
    async def test_closed_gate_protects_and_open_records_the_failure(self, answerer, kind):
        action = Block() if kind == "block" else RestrictTools()
        name = policy(
            f"fx-gate-{kind}-{answerer.__name__}",
            [gate_flag(answerer)],
            [Rule("r", when=L("g").is_true, then=action, mode=ENFORCE)],
        )
        refusing = await start(name)
        gate = await refusing.gate()
        assert gate.blocked if kind == "block" else refusing.restrict == []
        with fail_open_mode():
            guard = await start(name)
            passed = await guard.gate()
        assert not passed.blocked and guard.restrict is None
        row = await LensAnswer.objects.aget(turn=await closed_turn(guard), lens="g")
        assert row.error

    async def test_a_tool_removed_only_by_a_failed_lens_gets_the_generic_refusal(self):
        from django_ai_sdk.common import ChatMessage
        from django_ai_sdk.oversight.guard.notices import TOOL_UNAVAILABLE_MESSAGE

        history_rule = policy(
            "fx-history-restrict-failed",
            [gate_flag(broken)],
            [
                Rule(
                    "r",
                    when=L("g").is_true,
                    then=RestrictTools(message="Rule text."),
                    mode=ENFORCE,
                )
            ],
        )
        messages = [ChatMessage(role="user", content="earlier"), ChatMessage(role="user")]
        checked = await (await start(history_rule)).gate_history(messages[:-1], messages[-1])
        assert checked.blocked and checked.message == unchecked_message()
        tool_rule = policy(
            "fx-tool-restrict-failed",
            [fn_lens(name="t", subject=Subject.TOOL_CALL, stages=[Stage.TOOL], fn=broken)],
            [
                Rule(
                    "r",
                    when=L("t").is_true,
                    then=RestrictTools(["send"], message="Rule text."),
                    mode=ENFORCE,
                )
            ],
        )
        guard = await start(tool_rule)
        await guard.gate()
        refused = await guard.tool_call(ToolCall(name="send", arguments={}))
        assert refused == str(TOOL_UNAVAILABLE_MESSAGE)

    @pytest.mark.parametrize("action", [Queue("q"), Notify(severity="high", to=[]), Notify()], ids=str)
    async def test_a_negated_test_on_a_failed_lens_does_not_hold(self, action):
        name = policy(
            f"fx-not-{action.kind}",
            [gate_flag(broken)],
            [Rule("r", when=~L("g").is_true, then=action, mode=ENFORCE)],
        )
        guard = await start(name)
        await guard.gate()
        turn = await closed_turn(guard)
        assert not await RuleMatch.objects.filter(turn=turn, acted=True).aexists()

    async def test_a_failed_lens_under_not_blocks_closed_and_passes_open(self):
        name = policy(
            "fx-open-not-block",
            [gate_flag(broken, "safe")],
            [Rule("r", when=~L("safe").is_true, then=Block(), mode=ENFORCE)],
        )
        assert (await (await start(name)).gate()).blocked
        with fail_open_mode():
            assert not (await (await start(name)).gate()).blocked

    async def test_a_failed_lens_does_not_overturn_what_answered(self):
        name = policy(
            "fx-and-decided",
            [gate_flag(broken), gate_flag(lambda text, context: False, "other")],
            [Rule("r", when=L("g").is_true & L("other").is_true, then=Block(), mode=ENFORCE)],
        )
        assert not (await gate(name)).blocked

    async def test_a_failure_blocks_but_never_alerts_or_queues(self):
        name = policy(
            "fx-failed-quiet",
            [gate_flag(broken)],
            [
                Rule(
                    "r",
                    when=L("g").is_true,
                    then=[Block(), Notify(severity="critical", to=[]), Queue("q")],
                    mode=ENFORCE,
                )
            ],
        )
        guard = await start(name)
        assert (await guard.gate()).blocked
        turn = await closed_turn(guard)
        assert turn.severity == "high"
        assert not await ReviewItem.objects.filter(turn=turn).aexists()

    async def test_a_policy_may_opt_out_with_fail_mode_open(self):
        name = policy(
            "fx-opt-out",
            [gate_flag(broken)],
            [Rule("r", when=L("g").is_true, then=Block(), mode=ENFORCE)],
            fail_mode="open",
        )
        guard = await start(name)
        assert not (await guard.gate()).blocked
        assert guard.answered[0].errored

    async def test_a_report_rule_only_records_a_failed_lens(self):
        name = policy(
            "fx-report-fails",
            [gate_flag(broken)],
            [Rule("r", when=L("g").is_true, then=Block(), mode=Mode.REPORT)],
        )
        guard = await start(name)
        assert not (await guard.gate()).blocked
        turn = await closed_turn(guard)
        assert (turn.outcome, turn.report_outcome) == ("allowed", "allowed")
        assert (await LensAnswer.objects.aget(turn=turn, lens="g")).error

    async def test_missing_still_reads_a_failed_lens(self):
        name = policy(
            "fx-missing",
            [gate_flag(broken)],
            [Rule("r", when=L("g").missing, then=Block(), mode=ENFORCE)],
        )
        assert (await (await start(name)).gate()).blocked

    async def test_a_rule_on_missing_fires_for_a_failed_lens(self):
        alert = [Rule("judge_down", when=L("g").missing, then=Notify(severity="high", to=[]), mode=ENFORCE)]
        guard = await start(policy("fx-missing-alert", [gate_flag(broken)], alert))
        await guard.gate()
        assert [m.rule.name for m in guard.matched] == ["judge_down"]
        block = [Rule("r", when=L("g").missing, then=Block(), mode=ENFORCE)]
        name = policy("fx-missing-open", [gate_flag(broken)], block, fail_mode="open")
        assert (await gate(name)).blocked

    async def test_conditions_are_three_valued(self):
        failed = Answer(error="RuntimeError")
        answers = {"a": failed, "b": Answer(value=True)}
        assert (~L("a").is_true).matches(answers)
        assert not (~L("a").is_true).matches(answers, {"a"})
        assert not (L("a").is_true | ~L("b").is_true).matches(answers, {"a"})
        assert (L("a").is_true | L("b").is_true).matches(answers, {"a"})
        assert not (L("a").is_false & L("b").is_true).matches(answers, {"a"})
        assert L("a").missing.matches(answers, {"a"})
        assert L("a").is_true.matches({"a": Answer(value=True, confidence=0.4)}, {"a"})

    async def test_a_gate_failure_counts_at_finish(self):
        name = policy(
            "fx-cross",
            [
                gate_flag(broken),
                fn_lens(name="f", subject=Subject.ANSWER, stages=[Stage.FINISH], fn=yes),
            ],
            [Rule("r", when=L("g").is_true & L("f").is_true, then=Block("no"), mode=ENFORCE)],
        )
        with fail_closed_mode():
            guard = await start(name)
            assert not (await guard.gate()).blocked
            assert (await guard.finish("answer")).blocked

    def test_a_mask_over_a_tool_call_lens_is_not_registered(self):
        from django_ai_sdk.oversight.registry import get_invalid_policies, find_policy_class

        name = policy(
            "fx-tool-mask",
            [
                fn_lens(
                    name="t",
                    answer=Entities(),
                    subject=Subject.TOOL_CALL,
                    stages=[Stage.TOOL],
                    fn=broken,
                )
            ],
            [Rule("r", when=L("t").is_true, then=Mask(), mode=ENFORCE)],
        )
        assert find_policy_class(name) is None
        assert "tool call" in get_invalid_policies()[name]

    @pytest.mark.parametrize("answerer", [broken, slow_yes], ids=["raises", "times-out"])
    async def test_a_tool_lens_failure_follows_the_fail_mode(self, answerer):
        name = policy(
            f"fx-tool-block-{answerer.__name__}",
            [fn_lens(name="t", subject=Subject.TOOL_CALL, stages=[Stage.TOOL], fn=answerer)],
            [Rule("r", when=L("t").is_true, then=Block("no"), mode=ENFORCE)],
        )
        call = ToolCall(id="1", name="x", arguments={})
        assert await (await start(name)).tool_call(call) is not None
        with fail_open_mode():
            assert await (await start(name)).tool_call(call) is None


class Said(Judge):
    def __init__(self, fn, name: str) -> None:
        self.fn = fn
        self.name = name

    async def answer(self, lens, context):
        result = self.fn(context.text(lens.subject), context)
        return result if isinstance(result, Answer) else Answer(value=result)


@pytest.mark.django_db(transaction=True)
class TestUnsureChainsFailClosed:
    async def test_an_unsure_answer_then_an_error_lets_a_closed_gate_act(self):
        @register_policy
        class Unsure(Policy):
            name = "test-unsure-then-down"
            lenses = [
                Lens(
                    name="risky",
                    stages=[Stage.GATE],
                    judges=[
                        Said(lambda text, v: Answer(value=False, confidence=0.5), "unsure"),
                        Said(broken, "down"),
                    ],
                )
            ]
            rules = [Rule("block_risky", when=L("risky").is_true, then=Block(), mode=ENFORCE)]

        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": "open"}):
            assert not (await (await start("test-unsure-then-down")).gate()).blocked
        guard = await start("test-unsure-then-down")
        assert (await guard.gate()).blocked
        turn = await closed_turn(guard)
        row = await LensAnswer.objects.aget(turn=turn, lens="risky")
        assert (row.value, row.trail[-1]["error"]) == (False, "RuntimeError")

    async def test_an_unsure_yes_then_an_error_blocks_but_never_alerts_or_queues(self):
        name = policy(
            "fx-unsure-yes-then-down",
            [
                Lens(
                    name="risky",
                    stages=[Stage.GATE],
                    judges=[
                        Said(lambda text, v: Answer(value=True, confidence=0.5), "unsure"),
                        Said(broken, "down"),
                    ],
                )
            ],
            [
                Rule(
                    "r",
                    when=L("risky").is_true,
                    then=[Block(), Notify(severity="critical", to=[]), Queue("q")],
                    mode=ENFORCE,
                )
            ],
        )
        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": "open"}):
            assert not (await (await start(name)).gate()).blocked
        guard = await start(name)
        assert (await guard.gate()).blocked
        turn = await closed_turn(guard)
        assert turn.severity == "high"
        assert not await ReviewItem.objects.filter(turn=turn).aexists()


def raising(*args, **kwargs):
    raise RuntimeError("broken")


@pytest.mark.django_db(transaction=True)
class TestBrokenHandlers:
    @pytest.mark.parametrize("mode", ["closed", "open"])
    async def test_a_history_check_that_raises(self, mode):
        from django_ai_sdk.common import ChatMessage
        from django_ai_sdk.oversight.guard.masking import TurnMasks

        history = [
            ChatMessage(role="user", content="earlier"),
            ChatMessage(role="assistant", content="sure"),
            ChatMessage(role="user", content="now"),
        ]
        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": mode}):
            guard = await start("test-guard", "now")
            with patch.object(TurnMasks, "mask_other_text", raising):
                result = await guard.gate_history(history[:-1], history[-1])
        assert "history check failed" in guard.error
        if mode == "closed":
            assert result.blocked and result.message == unchecked_message()
        else:
            assert not result.blocked

    @pytest.mark.parametrize("mode", ["closed", "open"])
    async def test_a_tool_check_that_raises(self, mode):
        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": mode}):
            guard = await start("test-guard", "go")
            await guard.gate()
            with patch("django_ai_sdk.oversight.guard.judging.answer_lenses", raising):
                reason = await guard.tool_call(ToolCall(name="send", arguments={"x": 1}))
        assert "tool check failed" in guard.error
        assert reason == (str(Block.DEFAULT_MESSAGE) if mode == "closed" else None)

    @pytest.mark.parametrize("mode", ["closed", "open"])
    async def test_masking_a_tool_result_that_raises(self, mode):
        from django_ai_sdk.oversight.guard.masking import TurnMasks
        from django_ai_sdk.oversight.guard.notices import UNCHECKED_TEXT

        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": mode}):
            guard = await start("test-guard", "go")
            await guard.gate()
            with patch.object(TurnMasks, "mask_other_text", raising):
                text = await guard.mask_text("mail jan@example.com")
        assert "tool result masking failed" in guard.error
        assert text == (str(UNCHECKED_TEXT) if mode == "closed" else "mail jan@example.com")

    async def test_a_refusal_that_cannot_be_opened_still_refuses(self):
        from django_ai_sdk.oversight.guard import TurnGuard
        from django_ai_sdk.oversight.models import Turn

        from tests.oversight.helpers import make_agent

        with patch.object(TurnGuard, "under_policy", raising):
            guard = await start_guard(
                make_agent([], None, policy="no-such-policy"), channel="api", input="hi"
            )
            gate_result = await guard.gate()
        assert guard.active and guard.blocked
        assert gate_result.blocked
        assert await guard.close() is None
        assert await Turn.objects.acount() == 0

    async def test_a_headless_run_whose_finish_raises_is_refused_and_recorded(self):
        from django_ai_sdk.common import ChatMessage
        from django_ai_sdk.errors import Blocked
        from django_ai_sdk.oversight.models import Turn

        from tests.oversight.helpers import agent_with

        from django_ai_sdk.oversight.guard import stages

        judge_stage = stages.judge_stage

        async def finish_raising(guard, stage, **kwargs):
            if stage is Stage.FINISH:
                raise RuntimeError("boom")
            return await judge_stage(guard, stage, **kwargs)

        agent, _ = agent_with("an answer", policy="test-guard")
        with patch.object(stages, "judge_stage", finish_raising):
            with pytest.raises(Blocked):
                await agent.run([ChatMessage(role="user", content="hi")], channel="api")
        turn = await Turn.objects.aget()
        assert turn.outcome == "blocked"
        assert "finish failed" in turn.error


def notifying_policy(name: str) -> str:
    return policy(
        name,
        [
            gate_flag(yes),
            fn_lens(name="later", subject=Subject.ANSWER, stages=[Stage.REFLECT], fn=yes),
        ],
        [
            Rule(
                "refuse",
                when=L("g").is_true,
                then=[Block("No."), Notify(severity="high")],
                mode=ENFORCE,
            ),
            Rule("look_later", when=L("later").is_true, then=Notify(severity="info", to=[]), mode=ENFORCE),
        ],
    )


async def refused_turn(name: str) -> Any:
    from django_ai_sdk.oversight.models import Turn

    guard = await start(name)
    gate_result = await guard.gate()
    turn_id = await guard.close()
    assert gate_result.blocked and gate_result.message == "No."
    assert turn_id is not None
    turn = await Turn.objects.aget(id=turn_id)
    assert (turn.outcome, turn.severity) == ("blocked", "high")
    assert await RuleMatch.objects.filter(turn=turn, rule="refuse", acted=True).aexists()
    return turn


@pytest.mark.django_db(transaction=True)
class TestBrokenDelivery:
    async def test_one_notifier_raising_does_not_stop_the_others(self):
        from tests.oversight.helpers import BOOM, COLLECT, collected

        sent = collected()
        name = notifying_policy("fx-notifier-isolation")
        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": [BOOM, COLLECT]}):
            await refused_turn(name)
        assert [event["rule"] for _, event in sent] == ["refuse"]

    async def test_a_failed_enqueue_leaves_the_turn_decided_and_recorded(self):
        from django_tasks.backends.immediate import ImmediateBackend

        name = notifying_policy("fx-enqueue-fails")
        with patch.object(ImmediateBackend, "enqueue", side_effect=RuntimeError("no")) as queued:
            await refused_turn(name)
        queued_tasks = sorted(call.args[0].name for call in queued.call_args_list)
        assert queued_tasks == ["reflect_turn", "send_notifications"]

    async def test_a_webhook_answering_5xx_leaves_the_turn_decided_and_recorded(self):
        import httpx2
        from tenacity import wait_none

        from django_ai_sdk.oversight.notifiers import WebhookNotifier

        url = "https://example.test/hook"
        down = httpx2.Response(503, request=httpx2.Request("POST", url))
        name = notifying_policy("fx-webhook-5xx")
        with (
            override_settings(
                AI_SDK_OVERSIGHT={"NOTIFIERS": [{"class": "WebhookNotifier", "url": url}]}
            ),
            patch.object(WebhookNotifier, "retry_wait", wait_none()),
            patch.object(httpx2.AsyncClient, "post", AsyncMock(return_value=down)) as post,
        ):
            await refused_turn(name)
        assert post.await_count == 3

    async def test_both_record_writes_failing_still_return_the_decision(self):
        from django.db import DatabaseError

        from django_ai_sdk.oversight.models import Turn

        from tests.oversight.helpers import INJECTION, Storage, chat, make_agent, text_of

        failing = DatabaseError("x")
        with patch("django_ai_sdk.oversight.guard.record_turn", side_effect=failing) as write:
            parts = await chat(make_agent(["never"], Storage()), INJECTION)
        assert write.call_count == 2
        assert text_of(parts) == "Not like that."
        assert not await Turn.objects.aexists()
