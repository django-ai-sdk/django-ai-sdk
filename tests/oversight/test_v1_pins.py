"""v1 outcomes that v2 must keep, one class per row of the plan's section 6.

Later steps rewrite the setup lines of a pin; the asserted values stay, except the
values marked `# changes in v2: decision N`, which that decision changes.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from django.core.checks import WARNING
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight.guard.notices import unchecked_message
from django_ai_sdk.oversight import (
    Block,
    Lens,
    L,
    Mask,
    Notify,
    Rule,
    resolve_policy,
    register_policy,
    register_judge,
)
from django_ai_sdk.oversight.judges.base import Judge, ask_judge, build_judge
from django_ai_sdk.oversight.judges.llm import LLMJudge
from django_ai_sdk.oversight.models import RuleMatch, Turn
from django_ai_sdk.oversight.patterns import PatternJudge
from django_ai_sdk.oversight.registry import build_policy
from django_ai_sdk.oversight.trial import dry_run
from django_ai_sdk.oversight.types import Answer, Stage, Subject, ToolCall, TurnContext

from tests.oversight.helpers import (
    ENFORCE,
    INJECTION,
    fn_lens,
    LenientPolicy,
    agent_with,
    broken,
    closed_turn,
    gate_flag,
    kept,
    policy,
    start,
    start_guard,
    yes,
)

pytestmark = [
    pytest.mark.django_db(transaction=True),
    pytest.mark.usefixtures("no_reflect_queue"),
]


def flag(name: str = "c", *, validators: list[Any], **attrs: Any) -> Lens:
    # v1 CheckLens(validators=[...]): one lens with Judge.all_checks (decision 1).
    judges = [Judge.all_checks(validators)]
    return Lens(name=name, stages=[Stage.GATE], judges=judges, min_confidence=0, **attrs)


def blocks(lens: str = "c") -> Rule:
    return Rule(f"block_{lens}", when=L(lens).is_true, then=Block("Blocked."), mode=ENFORCE)


async def matches(guard: Any) -> dict[str, RuleMatch]:
    turn = await closed_turn(guard)
    return {row.rule: row async for row in RuleMatch.objects.filter(turn=turn)}


async def lens_answer(lens: Any, context: TurnContext) -> Answer | None:
    [step] = lens.usable_judges()
    return await ask_judge(step, lens, context)


def says(message: str):
    def check(text: str, context: Any) -> Answer:
        return Answer(value=True, rationale=message)

    return check


def fine(text: str, context: Any) -> None:
    return None


class Unsure(Judge):
    def __init__(self, confidence: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.confidence = confidence

    async def answer(self, lens, context):
        return Answer(value=True, confidence=self.confidence)


class TestRow01ACheckLensWithSeveralValidators:
    async def test_one_answer_joins_the_rationales_and_answers_as_check(self):
        lens = flag(validators=[says("too short"), fine, says("no greeting")])
        name = policy("pin-r1", [lens], [blocks()])
        gate = (await dry_run(await resolve_policy(name), question="hi")).stage(Stage.GATE)
        answer = gate.answers["c"]
        assert (answer.value, answer.rationale, answer.answerer) == (
            True,
            "too short; no greeting",
            "check",
        )
        assert gate.blocked

    async def test_no_violation_is_a_no_without_a_rationale(self):
        name = policy("pin-r1-fine", [flag(validators=[fine, fine])], [blocks()])
        answer = (await dry_run(await resolve_policy(name), question="hi")).stage(Stage.GATE).answers["c"]
        assert (answer.value, answer.rationale, answer.answerer) == (False, "", "check")


class TestRow02RuleModesThroughExtends:
    def test_inherited_modes_stay_and_only_a_rule_pack_copy_changes_one(self):
        from django_ai_sdk.oversight.packs.security import SecurityPack

        word = Lens.pattern(name="word", stages=[Stage.GATE], keywords=["xylophone"])
        policy(
            "pin-r2-grand",
            [word],
            [
                Rule("reports", when=L("word").is_true, then=Notify(to=[])),
                Rule("enforces", when=L("word").is_true, then=Notify(to=[]), mode=ENFORCE),
            ],
        )
        policy(
            "pin-r2-parent",
            [SecurityPack.lens("secrets_question")],
            [SecurityPack.rule("secrets_in_question", mode=ENFORCE)],
            extends=["pin-r2-grand"],
        )
        policy("pin-r2-child", [], [], extends=["pin-r2-parent"])
        resolved = build_policy("pin-r2-child")
        modes = {name: str(rule.mode) for name, rule in resolved.rules.items()}
        assert modes == {
            "reports": "report",
            "enforces": "enforce",
            "secrets_in_question": "enforce",
        }
        assert str(build_policy("security").rules["secrets_in_question"].mode) == "report"


class TestRow03ANoneFromACheck:
    async def test_leaves_the_lens_a_no_and_the_turn_open(self):
        rules = [
            blocks(),
            Rule("block_missing", when=L("c").missing, then=Block("Missing."), mode=ENFORCE),
        ]
        name = policy("pin-r3", [flag(validators=[fine])], rules)
        gate = (await dry_run(await resolve_policy(name), question="hi")).stage(Stage.GATE)
        assert gate.answers["c"].ok and gate.answers["c"].value is False
        assert not gate.blocked and gate.rules == []


class TestRow04CheckFinality:
    async def test_a_check_answer_is_final_at_any_confidence(self):
        lens = gate_flag(lambda text, context: Answer(value=True, confidence=0.1), name="c")
        name = policy("pin-r4", [lens], [blocks()])
        gate = (await dry_run(await resolve_policy(name), question="hi")).stage(Stage.GATE)
        answer = gate.answers["c"]
        assert (answer.value, answer.confidence, answer.trail) == (True, 0.1, [])
        assert gate.blocked and gate.message == "Blocked."

    async def test_a_judge_lens_asks_the_next_judge_below_three_quarters(self):
        lens = Lens(
            name="j",
            stages=[Stage.GATE],
            judges=[Unsure(0.74, name="first"), Unsure(0.75, name="second")],
        )
        name = policy("pin-r4-judge", [lens], [blocks("j")])
        answer = (await dry_run(await resolve_policy(name), question="hi")).stage(Stage.GATE).answers["j"]
        assert answer.answerer == "second"
        assert [a.answerer for a in answer.trail] == ["first"]


class TestRow05CheckAnswerers:
    async def test_every_check_kind_answers_as_check(self):
        context = TurnContext(
            input="Wat is het adres van de winkel?",
            output="The shop is on the main street and it is open.",
            tool_calls=[ToolCall(name="a", error=True), ToolCall(name="b")],
        )
        lenses = [
            flag("v", validators=[says("x")]),
            fn_lens(name="f", fn=yes),
            Lens.length(max_chars=3),
            Lens.language(),
            Lens.empty_retrieval(),
            Lens.tool_errors(),
        ]
        answerers = {lens.name: (await lens_answer(lens, context)).answerer for lens in lenses}
        assert answerers == dict.fromkeys(
            ["v", "f", "length", "language", "empty_retrieval", "tool_errors"], "check"
        )

    async def test_a_judge_subclass_keeps_its_own_name(self):
        named = Lens(name="j", judges=[Unsure(1.0, name="mine")])
        unnamed = Lens(name="j", judges=[Unsure(1.0)])
        assert (await lens_answer(named, TurnContext(input="hi"))).answerer == "mine"
        assert (await lens_answer(unnamed, TurnContext(input="hi"))).answerer == "unsure"


class TestRow07LanguageAndToolErrorsAbstain:
    async def test_they_abstain_when_unsure_or_without_calls(self):
        name = policy(
            "pin-r7",
            [Lens.language(), Lens.tool_errors()],
            [
                Rule("lost", when=L("language").missing, then=Notify(to=[]), mode=ENFORCE),
                Rule("no_calls", when=L("tool_errors").missing, then=Notify(to=[]), mode=ENFORCE),
            ],
        )
        result = await dry_run(await resolve_policy(name), question="Hi", answer="Hello")
        assert result.stage(Stage.FINISH).answers == {}
        assert {m.rule.name for m in result.matched} == {"lost", "no_calls"}

    async def test_a_half_sure_language_answer_is_final(self):
        name = policy(
            "pin-r7-half",
            [Lens.language()],
            [Rule("mixed", when=L("language").is_true, then=Notify(to=[]), mode=ENFORCE)],
        )
        result = await dry_run(await resolve_policy(name), question="Wat het een", answer="the het cat")
        answer = result.stage(Stage.FINISH).answers["language"]
        assert (answer.value, answer.confidence, answer.answerer) == (True, 0.5, "check")
        assert answer.rationale == "asked in nl, answered in en"
        assert [m.rule.name for m in result.matched] == ["mixed"]


class TestRow08BlockTextInTheRecord:
    async def test_a_pack_rule_records_its_own_block_text(self):
        policy("pin-r8-pack", [], [], extends=["security"])
        guard = await start("pin-r8-pack")
        await guard.gate()
        await guard.finish("![x](https://evil.example/p.png?d=secret)")
        row = (await matches(guard))["exfiltration_in_answer"]
        assert (row.mode, row.acted) == ("report", False)
        assert row.actions == [
            {"kind": "block", "message": "The answer contained links that could leak data, so it was withheld."},
            {"kind": "notify", "to": [], "severity": "critical"},  # changes in v2: decision 5
        ]

    async def test_a_rule_message_is_shown_and_recorded_from_its_block(self):
        # v1 Rule(message="Shown.") over Block("Own text.") showed "Shown." and recorded
        # "Own text."; v2 moves the text onto the Block, which records the text shown.
        rule = Rule("own", when=L("g").is_true, then=Block("Shown."), mode=ENFORCE)
        guard = await start(policy("pin-r8-message", [gate_flag(yes)], [rule]))
        assert (await guard.gate()).message == "Shown."
        row = (await matches(guard))["own"]
        assert row.actions == [{"kind": "block", "message": "Shown."}]  # changes in v2: decision 9

    async def test_a_rule_message_alone_is_shown_and_recorded_from_its_block(self):
        # v1 Rule(message="Shown.") over Block() recorded the default text.
        rule = Rule("bare", when=L("g").is_true, then=Block("Shown."), mode=ENFORCE)
        guard = await start(policy("pin-r8-bare", [gate_flag(yes)], [rule]))
        assert (await guard.gate()).message == "Shown."
        row = (await matches(guard))["bare"]
        assert row.actions == [{"kind": "block", "message": "Shown."}]  # changes in v2: decision 9

    async def test_a_failed_match_shows_the_default_and_records_the_same_entry(self):
        rule = Rule("own", when=L("g").is_true, then=Block("Own text."), mode=ENFORCE)
        guard = await start(policy("pin-r8-failed", [gate_flag(broken)], [rule]))
        assert (await guard.gate()).message == unchecked_message()
        row = (await matches(guard))["own"]
        assert row.acted
        assert row.actions == [
            {"kind": "block", "message": str(Block.DEFAULT_MESSAGE)}  # changes in v2: decision 9
        ]


class TestRow09SampleZero:
    async def test_inline_stages_still_judge(self):
        lens = flag(validators=[says("x")], sample=0)
        lens.validate()
        gate = (await dry_run(await resolve_policy(policy("pin-r9", [lens], [blocks()])), question="hi")).stage(
            Stage.GATE
        )
        assert gate.answers["c"].value is True and gate.blocked


class TestRow10AnswerSchemaTitles:
    def test_the_title_is_the_class_name_plus_answer(self):
        from django_ai_sdk.oversight.packs.security import SecurityPack

        from tests.oversight.helpers import pack_lens

        lenses = (
            pack_lens(SecurityPack, "exfiltration_answer"),
            Lens(name="self_harm_question"),
            Lens.refusal(),
        )
        titles = [lens.answer_model().model_json_schema()["title"] for lens in lenses]
        # M14: v1 sent ExfiltrationAnswer, SelfHarmAnswer and RefusalLensAnswer.
        assert titles == ["ExfiltrationAnswerAnswer", "SelfHarmQuestionAnswer", "RefusalAnswer"]

    def test_a_plain_judge_lens(self):
        schema = Lens(name="tone", judges=["judge"]).answer_model().model_json_schema()
        assert schema["title"] == "ToneAnswer"  # v1 JudgeLensAnswer; decision 8


class TestRow11CheckLevels:
    def test_a_defined_alias_that_cannot_run_is_a_warning(self):
        from django_ai_sdk.oversight.checks import judge_checks

        judges = {"judge": {"kind": "llm", "api_key_env": "PIN_NO_SUCH_KEY"}}
        with override_settings(AI_SDK_OVERSIGHT={"JUDGES": judges}):
            [message] = judge_checks()
        assert (message.id, message.level) == ("ai_sdk.oversight.W005", WARNING)


class TestRow12OmittedJsonRuleMode:
    async def test_an_authored_rule_without_mode_records_report(self, registry_snapshot):
        from django_ai_sdk.oversight.authoring.definitions import build_policy_class

        cls = build_policy_class(
            "pin-r12",
            {
                "lenses": [
                    {"preset": "pattern", "name": "w", "stages": ["gate"], "keywords": ["xylophone"]}
                ],
                "rules": [
                    {"name": "r", "when": {"lens": "w", "op": "is_true"}, "then": [{"kind": "block"}]}
                ],
            },
        )
        register_policy(cls)
        guard = await start("pin-r12", "a xylophone")
        assert not (await guard.gate()).blocked
        row = (await matches(guard))["r"]
        assert (row.mode, row.acted) == ("report", False)


class TestRow13PatternMisses:
    async def test_a_pattern_lens_taken_with_overrides_is_sure_of_a_miss(self):
        from django_ai_sdk.oversight.packs.security import SecurityPack

        lens = SecurityPack.lens("secrets_question", label="Keys")
        answer = await lens_answer(lens, TurnContext(input="nothing secret"))
        assert (answer.value, answer.confidence) == ([], 1.0)

    async def test_a_pattern_judge_in_a_chain_is_half_sure_of_a_miss(self):
        lens = Lens(
            name="j", stages=[Stage.GATE], judges=[Judge.pattern(patterns={"x": [r"\bzzz\b"]})]
        )
        answer = await lens_answer(lens, TurnContext(input="nothing here"))
        assert (answer.value, answer.confidence) == (False, 0.5)


class TestRow14PatternTableShapes:
    async def test_a_list_labels_by_lens_name_and_says_nothing_on_a_miss(self):
        lens = Lens.pattern(name="code_word", patterns=[r"\bzzz\b"])
        hit = await lens_answer(lens, TurnContext(input="say zzz now"))
        assert ([s.label for s in hit.spans], hit.rationale) == (["code_word"], "found code word")
        miss = await lens_answer(lens, TurnContext(input="nothing"))
        assert (miss.value, miss.rationale) == ([], "")

    async def test_a_dict_labels_by_key_and_names_what_it_missed(self):
        lens = Lens.pattern(name="lens", patterns={"pass_phrase": [r"\bzzz\b"]})
        hit = await lens_answer(lens, TurnContext(input="say zzz now"))
        assert ([s.label for s in hit.spans], hit.rationale) == (
            ["pass_phrase"],
            "found pass phrase",
        )
        miss = await lens_answer(lens, TurnContext(input="nothing"))
        assert (miss.value, miss.rationale) == ([], "found none of: pass phrase")


class TestRow15SubjectsInStoredContent:
    async def test_content_keys_stay_input_and_output_and_each_subject_masks_its_text(self):
        lenses = [
            Lens.pii(name="mail_q", stages=[Stage.GATE], kinds=["email"]),
            Lens.pii(name="mail_a", subject=Subject.ANSWER, kinds=["email"]),
            Lens.pii(name="iban_both", subject=Subject.EXCHANGE, kinds=["iban"]),
        ]
        rules = [
            Rule(f"mask_{lens.name}", when=L(lens.name).is_true, then=Mask(), mode=ENFORCE)
            for lens in lenses
        ]
        name = policy("pin-r15", lenses, rules)
        guard = await start(name, "Mail a@b.nl from NL91ABNA0417164300")
        gate = await guard.gate()
        assert gate.text == "Mail [EMAIL] from NL91ABNA0417164300"
        finished = await guard.finish("Sent c@d.nl to NL91ABNA0417164300")
        assert finished.text == "Sent [EMAIL] to [IBAN]"
        content = await kept(await closed_turn(guard))
        assert (content["input"], content["output"]) == (
            "Mail [EMAIL] from [IBAN]",
            "Sent [EMAIL] to [IBAN]",
        )
        assert (content["shown_input"], content["shown_output"]) == (None, None)


class TestRow17DryRunByName:
    async def test_it_runs_the_loaders_and_uses_the_cache(self):
        from django_ai_sdk.oversight import register_policy_loader, registry

        ran: list[str] = []

        async def loader() -> None:
            ran.append("loaded")

        register_policy_loader(loader)
        try:
            with patch.object(registry, "build_policy", wraps=registry.build_policy) as built:
                await dry_run(await resolve_policy("test-lenient"), question="hi")
                await dry_run(await resolve_policy("test-lenient"), question="hi")
        finally:
            registry._loaders.remove(loader)
        assert ran == ["loaded"]
        assert built.call_count == 1

    async def test_a_policy_that_does_not_load_raises_lookup_error_with_the_reason(self):
        name = policy("pin-r17-orphan", [], [], extends=["pin-no-such-parent"])
        with pytest.raises(LookupError) as caught:
            await resolve_policy(name)
        assert str(caught.value) == "No oversight policy 'pin-no-such-parent'"


class TestRow18NotifierValueForms:
    def test_a_short_and_a_dotted_class_dict_build_the_same_notifier(self):
        from django_ai_sdk.oversight.notifiers import configured_notifiers

        built = []
        dotted = "django_ai_sdk.oversight.notifiers.LogNotifier"
        for spec in ({"class": "LogNotifier"}, {"class": dotted}):
            with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": [spec]}):
                [notifier] = configured_notifiers()
            built.append((type(notifier).__name__, notifier.name))
        assert built == [("LogNotifier", "log"), ("LogNotifier", "log")]

    def test_a_string_or_an_instance_is_left_out(self):  # gone in v2: C79, dicts only
        from django_ai_sdk.oversight.notifiers import LogNotifier, configured_notifiers

        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": ["LogNotifier", LogNotifier()]}):
            assert configured_notifiers() == []


class TestRow21ResolvedModeInRecords:
    async def test_the_record_holds_the_mode_as_a_string(self):
        rules = [
            Rule("told", when=L("g").is_true, then=Notify(to=[])),
            Rule("acted", when=L("g").is_true, then=Notify(to=[]), mode=ENFORCE),
        ]
        guard = await start(policy("pin-r21", [gate_flag(yes)], rules))
        await guard.gate()
        rows = await matches(guard)
        assert {rule: row.mode for rule, row in rows.items()} == {
            "told": "report",
            "acted": "enforce",
        }

    async def test_a_mode_from_rule_mode_is_recorded_as_a_concrete_string(self):
        rules = [Rule("raised", when=L("g").is_true, then=Notify(to=[]))]
        guard = await start(policy("pin-r21-rule-mode", [gate_flag(yes)], rules, rule_mode=ENFORCE))
        await guard.gate()
        assert (await matches(guard))["raised"].mode == "enforce"


class TestRow22SecurityPackOrder:
    async def test_pack_order_drives_mask_notice_and_record_order(self):
        name = policy(
            "pin-r22",
            [Lens.pii(name="pii_question", stages=[Stage.GATE])],
            [Rule("pii_in_question", when=L("pii_question").is_true, then=Mask())],
            extends=["security"],
            rule_mode=ENFORCE,
        )
        key = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789ABCD"
        with override_settings(AI_SDK_OVERSIGHT={"CLIENT_DETAIL": "full"}):
            guard = await start(name, f"Key {key} and mail a@b.nl")
            gate = await guard.gate()
        assert gate.text == "Key [API_KEY] and mail [EMAIL]"
        assert gate.notice["rules"] == ["secrets_in_question", "pii_in_question"]
        assert [m.rule.name for m in guard.matched] == ["secrets_in_question", "pii_in_question"]
        assert set(await matches(guard)) == {"secrets_in_question", "pii_in_question"}

    def test_a_same_name_replacement_keeps_its_place(self):
        lenses = [Lens.pattern(name=n, stages=[Stage.GATE], keywords=[n]) for n in ("a", "b")]
        rules = [Rule(f"r_{n}", when=L(n).is_true, then=Notify(to=[])) for n in ("a", "b")]
        policy("pin-r22-parent", lenses, rules)
        policy(
            "pin-r22-child",
            [Lens.pattern(name="a", stages=[Stage.GATE], keywords=["other"])],
            [Rule("r_a", when=L("a").is_true, then=Notify(to=[]), mode=ENFORCE)],
            extends=["pin-r22-parent"],
        )
        resolved = build_policy("pin-r22-child")
        assert list(resolved.lenses) == ["a", "b"]
        assert list(resolved.rules) == ["r_a", "r_b"]
        assert str(resolved.rules["r_a"].mode) == "enforce"


class TestRow25OwnPIIPatterns:
    async def test_they_stay_on_the_lens(self):
        from django_ai_sdk.oversight.patterns import PII_PATTERNS, finds_personal_or_secret

        lens = Lens.pii(name="ids", kinds=["email"], patterns={"member_id": [r"\bM-\d{6}\b"]})
        answer = await lens_answer(lens, TurnContext(input="a@b.nl is M-123456"))
        assert answer.value == ["email", "member_id"]
        assert [s.label for s in answer.spans] == ["email", "member_id"]
        assert "member_id" not in PII_PATTERNS
        assert not finds_personal_or_secret("member M-123456")


class TestRow26PresetDefaultNames:
    def test_each_preset_keeps_its_default_name(self):
        names = [
            cls().name
            for cls in (
                Lens.pii,
                Lens.secrets,
                Lens.refusal,
                Lens.length,
                Lens.language,
                Lens.empty_retrieval,
                Lens.tool_errors,
            )
        ]
        assert names == [
            "pii",
            "secrets",
            "refusal",
            "length",
            "language",
            "empty_retrieval",
            "tool_errors",
        ]

    def test_a_preset_pii_lens_saves(self, registry_snapshot):
        from django_ai_sdk.oversight.authoring.definitions import check_definition

        _, resolved = check_definition(
            "pin-r26",
            {
                "lenses": [{"preset": "pii"}],
                "rules": [
                    {"name": "r", "when": {"lens": "pii", "op": "is_true"}, "then": [{"kind": "notify", "to": []}]}
                ],
            },
        )
        assert list(resolved.lenses) == ["pii"]


class TestRow27APackLensTakenUnchanged:
    def test_it_equals_the_packs(self):
        from django_ai_sdk.oversight.packs.security import SecurityPack

        name = policy("pin-r27", [SecurityPack.lens("secrets_question")], [])
        taken = build_policy(name).lenses["secrets_question"]
        pack = build_policy("security").lenses["secrets_question"]
        assert type(taken) is type(pack)
        assert taken.describe() == pack.describe()
        assert taken.judges == pack.judges


class TestRow28HooksOutsideATurn:
    async def test_they_pass_through_even_with_a_default_policy(self):
        from django_ai_sdk.oversight.plugin import _apply_oversight
        from haystack.components.agents import Agent as HaystackAgent
        from haystack.dataclasses import ChatMessage

        from tests.oversight.helpers import Generator

        model = Generator("Mail jan@example.com")
        agent = _apply_oversight(HaystackAgent(chat_generator=model))
        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard"}):
            result = await agent.run_async(messages=[ChatMessage.from_user(INJECTION)])
        assert result["last_message"].text == "Mail jan@example.com"
        assert model.asked
        assert not await Turn.objects.aexists()


class TestRow30ASecondTurnInsideATurn:
    async def test_open_turn_joins_but_start_opens_another(self):
        from django_ai_sdk.oversight import open_turn

        agent, _ = agent_with("x", policy=LenientPolicy)
        async with open_turn(agent, channel="chat", input="hi") as outer:
            async with open_turn(agent, channel="chat", input="hi") as inner:
                opened = inner.guard is not None
            # decision 10: no public way opens it; only the private start still does
            by_hand = await start_guard(agent, channel="chat", input="hi")
        assert opened is False
        assert by_hand.active and by_hand.id != outer.guard.id  # changes in v2: decision 10


class TestRow31UnknownJudgeNames:
    def test_an_undefined_alias_is_e004(self):
        from django_ai_sdk.oversight.checks import lens_checks

        name = policy("pin-r31", [Lens(name="j", stages=[Stage.GATE], judges=["nope"])], [])
        ids = [message.id for message in lens_checks(name, build_policy(name))]
        assert "ai_sdk.oversight.E004" in ids

    async def test_an_unknown_validator_is_e004_and_errors_only_its_lens(self):
        from django_ai_sdk.oversight.checks import lens_checks
        from django_ai_sdk.oversight.registry import get_invalid_policies, find_policy_class

        lens = flag(validators=["pin_no_such_validator"])
        name = policy("pin-r31-validator", [lens], [])
        assert find_policy_class(name) is not None  # changed in v2: decision 11
        assert name not in get_invalid_policies()  # changed in v2: decision 11
        ids = [message.id for message in lens_checks(name, build_policy(name))]
        assert "ai_sdk.oversight.E004" in ids  # changed in v2: decision 11
        answer = await lens_answer(lens, TurnContext(input="x"))
        assert answer.error == "ImproperlyConfigured"  # changed in v2: decision 11


class TestRow32JudgeNamesInRecords:
    def test_each_judge_answers_under_its_default_name(self):
        names = [
            judge.display_name
            for judge in (Judge.pattern(), Judge.local(), Judge.typesafe(), Judge.llm(model="gpt-x"), Judge.llm())
        ]
        assert names == ["patterns", "local", "typesafe", "judge:gpt-x", "judge:default"]
        assert Judge.typesafe().batch_key().startswith("TypeSafe:")
        assert Judge.local().batch_key().startswith("LocalClassifier:")

    async def test_a_judges_key_renames_the_answerer(self):
        judges = {"cheap": {"kind": "pattern", "keywords": ["refund"]}}
        lens = Lens(name="j", judges=["cheap"])
        with override_settings(AI_SDK_OVERSIGHT={"JUDGES": judges}):
            answer = await ask_judge("cheap", lens, TurnContext(input="a refund"))
        assert (answer.value, answer.answerer) == (True, "cheap")
        patterns = await ask_judge(Judge.pattern(patterns=["refund"]), lens, TurnContext(input="a refund"))
        assert patterns.answerer == "patterns"


class TestRow33JudgesValueForms:
    def test_each_form_builds_the_same_judge(self):
        from django_ai_sdk.oversight.judges.typesafe import TypeSafe

        judges = {
            "short": {"kind": "llm", "model": "m", "timeout": 3.0},
            "dotted": {"class": "django_ai_sdk.oversight.judges.llm.LLMJudge", "model": "m", "timeout": 3.0},
            "other": {"kind": "llm", "model": "m", "timeout": 3.0},  # was "short" in v1
            "named": {"kind": "pattern", "keywords": ["x"], "name": "kw"},
            "safe": {"kind": "typesafe"},
        }
        register_judge("instance", Judge.llm(model="m", timeout=3.0))  # was a JUDGES value in v1
        with override_settings(AI_SDK_OVERSIGHT={"JUDGES": judges}):
            built = {key: build_judge(key) for key in [*judges, "instance"]}
        assert {key: (type(j), j.name, j.timeout) for key, j in built.items()} == {
            "short": (LLMJudge, "short", 3.0),
            "dotted": (LLMJudge, "dotted", 3.0),
            "instance": (LLMJudge, "instance", 3.0),
            "other": (LLMJudge, "other", 3.0),
            "named": (PatternJudge, "kw", 2.0),
            "safe": (TypeSafe, "safe", 20.0),
        }
        assert {built[key].model for key in ("short", "dotted", "instance", "other")} == {"m"}

    def test_a_judges_value_is_a_dict(self):
        judges = {"short": {"kind": "llm", "model": "m"}, "other": "short", "instance": Judge.llm(model="m")}
        with override_settings(AI_SDK_OVERSIGHT={"JUDGES": judges}):
            for key in ("other", "instance"):  # changed in v2: C29
                with pytest.raises(ImproperlyConfigured, match="not a dict"):
                    build_judge(key)


class TestRow34AlertMergedIntoNotify:
    async def turn(self, name: str, *then: Any) -> tuple[Turn, dict[str, Any], list[str]]:
        from django_ai_sdk.oversight import tasks

        from tests.oversight.helpers import COLLECT, collected

        sent = collected()
        rule = Rule("tell", when=L("g").is_true, then=list(then), mode=ENFORCE)
        notifiers = [{**COLLECT, "name": "a"}, {**COLLECT, "name": "b"}]
        with override_settings(AI_SDK_OVERSIGHT={"NOTIFIERS": notifiers}):
            guard = await start(policy(name, [gate_flag(yes)], [rule]))
            with patch.object(tasks, "enqueue_notifications", wraps=tasks.enqueue_notifications):
                await guard.gate()
                await guard.close()
        turn = await Turn.objects.aget(id=guard.id)
        row = await RuleMatch.objects.aget(turn=turn, rule="tell")
        return turn, row.actions, sorted(name for name, _ in sent)

    async def test_an_alert_marks_the_turn_and_tells_no_one(self):
        turn, actions, received = await self.turn("pin-r34-alert", Notify(severity="high", to=[]))
        assert (turn.severity, received) == ("high", [])
        assert actions == [{"kind": "notify", "to": [], "severity": "high"}]  # changes in v2: decision 5

    async def test_a_notify_without_to_marks_the_turn_and_tells_every_notifier(self):
        turn, actions, received = await self.turn("pin-r34-notify", Notify(severity="critical"))
        assert (turn.severity, received) == ("critical", ["a", "b"])
        assert actions == [
            {"kind": "notify", "to": None, "severity": "critical"}  # changes in v2: decision 5
        ]

    async def test_both_on_one_rule_mark_the_most_severe_and_tell_the_named(self):
        turn, actions, received = await self.turn(
            "pin-r34-both", Notify(to=["a"], severity="warning"), Notify(severity="high", to=[])
        )
        assert (turn.severity, received) == ("high", ["a"])
        assert actions == [
            {"kind": "notify", "to": ["a"], "severity": "warning"},
            {"kind": "notify", "to": [], "severity": "high"},  # changes in v2: decision 5
        ]
