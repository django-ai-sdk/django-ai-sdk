from __future__ import annotations

import pytest
from django.test import override_settings
from django_ai_sdk.oversight.guard.notices import unchecked_message
from django_ai_sdk.oversight import (
    Block,
    Choice,
    Entities,
    Lens,
    L,
    Mask,
    Judge,
    Policy,
    Rule,
    register_policy,
)
from django_ai_sdk.oversight.models import RuleMatch
from django_ai_sdk.oversight.types import (
    Answer,
    Capture,
    Stage,
    Subject,
    TextSpan,
)

from tests.oversight.helpers import (
    ENFORCE,
    fn_lens,
    broken,
    closed_turn,
    found_without_spans,
    kept,
    masking_policy,
    policy,
    start,
)


@pytest.mark.django_db(transaction=True)
class TestMasksThatCannotPoint:
    async def test_a_lens_that_found_something_without_saying_where_blocks_the_question(self):
        guard = await start(masking_policy("test-no-spans", found_without_spans), "Jan asked")
        gate = await guard.gate()
        assert gate.blocked
        assert gate.message == str(Block.DEFAULT_MESSAGE)
        assert gate.notice["outcome"] == "blocked"
        assert "input" not in gate.notice
        turn = await closed_turn(guard)
        assert turn.outcome == "blocked"
        row = await RuleMatch.objects.aget(turn=turn, rule="mask_names")
        assert row.acted

    async def test_a_masking_lens_that_failed_blocks_unless_open(self):
        name = masking_policy("test-mask-broken", broken)
        gate = await (await start(name, "Jan asked")).gate()
        assert gate.blocked and gate.message == unchecked_message()
        with override_settings(AI_SDK_OVERSIGHT={"FAIL_MODE": "open"}):
            guard = await start(name, "Jan asked")
        gate = await guard.gate()
        assert not gate.blocked and gate.text == "Jan asked"
        assert (await closed_turn(guard)).outcome == "allowed"

    async def test_an_answer_that_cannot_be_masked_is_withheld(self):
        name = masking_policy("test-no-spans-out", found_without_spans, subject=Subject.ANSWER)
        guard = await start(name)
        finished = await guard.finish("Ask Jan.")
        assert finished.blocked and finished.text == str(Block.DEFAULT_MESSAGE)
        assert (await closed_turn(guard)).outcome == "blocked"

    @pytest.mark.parametrize("fn", [found_without_spans, broken])
    async def test_masked_capture_keeps_only_the_shown_answer_it_could_not_mask(self, fn):
        lens = fn_lens(
            name="names", answer=Entities(), subject=Subject.ANSWER, stages=[Stage.FINISH], fn=fn
        )
        rule = Rule("mask_names", when=L("names").is_true, then=Mask(), mode=ENFORCE)
        name = policy(f"test-unmaskable-{fn.__name__}", [lens], [rule], capture=Capture.MASKED)
        guard = await start(name)
        finished = await guard.finish("Call Jan Jansen at Dorpsstraat 5.")
        assert finished.blocked
        content = await kept(await closed_turn(guard))
        shown = unchecked_message() if fn is broken else str(Block.DEFAULT_MESSAGE)
        assert content["output"] == shown
        assert content["shown_output"] is None

    async def test_a_mask_with_nothing_to_mask_is_not_recorded_as_masking(self):
        @register_policy
        class MaskOnTopic(Policy):
            name = "test-mask-on-topic"
            lenses = [  # noqa: RUF012
                Lens(
                    name="topic",
                    answer=Choice(labels=["hr", "other"]),
                    stages=[Stage.GATE],
                    judges=[Judge.pattern(keywords={"hr": ["salary"]})],
                ),
                Lens.pii(name="mail", stages=[Stage.GATE], kinds=["email"]),
            ]
            rules = [  # noqa: RUF012
                Rule(
                    "mask_hr_mail",
                    when=L("topic") == "hr",
                    then=Mask(lenses=["mail"]),
                    mode=ENFORCE,
                )
            ]

        guard = await start("test-mask-on-topic", "What about my salary?")
        gate = await guard.gate()
        assert (gate.blocked, gate.changed, gate.notice) == (False, False, None)
        turn = await closed_turn(guard)
        assert turn.outcome == "allowed"
        assert not (await RuleMatch.objects.aget(turn=turn, rule="mask_hr_mail")).acted


@pytest.mark.django_db(transaction=True)
class TestMasksThatChangeNothing:
    @pytest.mark.parametrize("span", [(900, 950), (3, 3), (-1, 2)], ids=["past", "empty", "neg"])
    async def test_a_span_outside_the_question_blocks(self, span):
        def lying(text, context):
            return Answer(value=["email"], spans=[TextSpan(start=span[0], end=span[1])])

        name = policy(
            f"fx-span-{span[0]}-{span[1]}",
            [fn_lens(name="pii", answer=Entities(), stages=[Stage.GATE], fn=lying)],
            [Rule("m", when=L("pii").is_true, then=Mask(), mode=ENFORCE)],
        )
        guard = await start(name, "mail a@b.nl please")
        gate = await guard.gate()
        assert gate.blocked and not gate.changed
        assert (await closed_turn(guard)).outcome == "blocked"

    async def test_a_mask_that_changes_nothing_did_not_act(self):
        def masks_its_own_label(text, context):
            return Answer(value=["email"], spans=[TextSpan(start=0, end=7, label="email")])

        name = policy(
            "fx-idle-mask",
            [fn_lens(name="pii", answer=Entities(), stages=[Stage.GATE], fn=masks_its_own_label)],
            [Rule("m", when=L("pii").is_true, then=Mask(), mode=ENFORCE)],
        )
        guard = await start(name, "[EMAIL] is here")
        gate = await guard.gate()
        assert not gate.changed and not gate.blocked
        turn = await closed_turn(guard)
        assert turn.outcome == "allowed"
        assert not (await RuleMatch.objects.aget(turn=turn, rule="m")).acted

    async def test_a_mask_template_of_your_own_is_written_into_the_text(self):
        name = policy(
            "fx-own-template",
            [Lens.pii(name="mail", stages=[Stage.GATE], kinds=["email"])],
            [Rule("m", when=L("mail").is_true, then=Mask(template="<{label}>"), mode=ENFORCE)],
        )
        gate = await (await start(name, "mail jan@example.com today")).gate()
        assert gate.changed and gate.text == "mail <EMAIL> today"


@pytest.mark.django_db(transaction=True)
async def test_a_tool_result_too_long_for_its_judge_is_masked_chunk_by_chunk():
    import re

    from django_ai_sdk.oversight import Judge
    from django_ai_sdk.oversight.judges.base import TOO_LONG

    class ShortReader(Judge):
        TEXT_CHARS = 40

        async def answer(self, lens, context):
            text = context.input
            if len(text) > self.TEXT_CHARS:
                return Answer(error=TOO_LONG)
            spans = [
                TextSpan(start=m.start(), end=m.end(), label="person")
                for m in re.finditer("Jan", text)
            ]
            return Answer(value=[text[s.start : s.end] for s in spans], spans=spans)

    lens = Lens(name="names", answer=Entities(), stages=[Stage.GATE], judges=[ShortReader()])
    rule = Rule("mask_names", when=L("names").is_true, then=Mask(), mode=ENFORCE)
    guard = await start(policy("fx-chunked", [lens], [rule]))
    result = "x" * 50 + " Jan " + "y" * 30 + " Jan"
    masked = await guard.mask_text(result)
    assert masked == "x" * 50 + " [PERSON] " + "y" * 30 + " [PERSON]"


def test_a_span_across_question_and_answer_masks_both_sides():
    from django_ai_sdk.oversight.guard.judging import Answered
    from django_ai_sdk.oversight.guard.masking import spans_for

    lens = Lens(name="who", answer=Entities(), subject=Subject.EXCHANGE)
    found = Answered(lens, Stage.FINISH, Answer(value=["Jan Jansen"], spans=[TextSpan(start=4, end=15)]))
    question = spans_for([found], {"who"}, Subject.QUESTION, "ask Jan")
    answer = spans_for([found], {"who"}, Subject.ANSWER, "ask Jan")
    assert [(s.start, s.end) for s in question] == [(4, 7)]
    assert [(s.start, s.end) for s in answer] == [(0, 6)]
