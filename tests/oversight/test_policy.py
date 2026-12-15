from __future__ import annotations

from typing import Any

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings
from django_ai_sdk.oversight import (
    Block,
    Choice,
    Entities,
    Lens,
    L,
    Mask,
    Mode,
    Notify,
    Judge,
    Policy,
    RestrictTools,
    Rule,
    Score,
    register_policy,
    resolve_policy,
)
from django_ai_sdk.oversight import registry as resolution
from django_ai_sdk.oversight.rules import Condition
from django_ai_sdk.oversight.content import found_literals
from django_ai_sdk.oversight.guard.judging import Answered, match_rules
from django_ai_sdk.oversight.packs.security import SecurityPack
from django_ai_sdk.oversight.registry import build_policy
from django_ai_sdk.oversight.policy import ResolvedPolicy, validate_policy, validate_rule
from django_ai_sdk.oversight.registry import get_invalid_policies
from django_ai_sdk.oversight.registry import invalidate_policy
from django_ai_sdk.oversight.types import (
    Answer,
    Capture,
    Stage,
    Subject,
    TextSpan,
    TurnContext,
)
from tests.oversight.helpers import ask_lenses


def ans(value, confidence=1.0, error=""):
    return Answer(value=value, confidence=confidence, error=error)


@register_policy
class ParentPolicy(Policy):
    name = "test-parent"
    lenses = [Lens(name="mentions_x", question="X?", judges=[Judge.pattern(keywords={"x": ["x"]})])]
    rules = [Rule("block_x", when=L("mentions_x").is_true, then=Block("no x"))]


@register_policy
class ChildPolicy(Policy):
    name = "test-child"
    extends = ["test-parent"]  # noqa: RUF012
    capture = Capture.MASKED
    lenses = [
        Lens(
            name="topic",
            answer=Choice(labels=["a", "b"], default="b"),
            judges=[Judge.pattern(keywords={"a": ["a"]})],
        )
    ]
    rules = [Rule("note_b", when=L("topic") == "b", then=Notify(to=[]), mode=Mode.ENFORCE)]


@register_policy
class PickedPolicy(Policy):
    name = "test-picked"
    lenses = [SecurityPack.lens("secrets_tool_call"), SecurityPack.lens("secrets_question")]
    rules = [
        SecurityPack.rule("secrets_in_tool_call"),
        SecurityPack.rule("secrets_in_question", mode=Mode.ENFORCE),
    ]


@register_policy
class EvaluationPolicy(Policy):
    name = "test-evaluation"
    extends = ["security"]
    lenses = [
        Lens(
            name="groundedness",
            answer=Score(),
            subject=Subject.ANSWER,
            stages=(Stage.REFLECT,),
            judges=[Judge.maybe("classifier")],
        )
    ]
    rules = [
        Rule(
            "ungrounded_answer",
            when=(L("groundedness") < 0.5) & L("groundedness").confident(0.7),
            then=Notify(to=[]),
        )
    ]


@register_policy
class HeldParent(Policy):
    name = "test-held-parent"
    stream_mode = "live"
    retention = {"content": 7}  # noqa: RUF012


@register_policy
class HeldChild(Policy):
    name = "test-held-child"
    extends = ["test-held-parent"]  # noqa: RUF012


def down(lens, context):
    raise RuntimeError("down")


class Said(Judge):
    def __init__(self, fn, name: str = "said") -> None:
        self.fn = fn
        self.name = name

    async def answer(self, lens, context):
        import inspect

        result = self.fn(lens, context)
        if inspect.isawaitable(result):
            result = await result
        return result if result is None or isinstance(result, Answer) else Answer(value=result)


class TestConditions:
    def test_operators(self):
        answers = {"inj": ans(True, 0.95), "tox": ans(0.9), "topic": ans("hr"), "pii": ans(["email"])}
        assert (L("inj").is_true & L("inj").confident(0.9)).matches(answers)
        assert (L("tox") > 0.8).matches(answers)
        assert not (L("tox") < 0.8).matches(answers)
        assert (L("topic") == "hr").matches(answers)
        assert L("topic").in_({"hr", "legal"}).matches(answers)
        assert L("pii").contains("email").matches(answers)
        assert L("pii").is_true.matches(answers)
        assert (~(L("topic") == "billing")).matches(answers)

    def test_disputed_is_two_models_that_answered_differently(self):
        def said(value, *before, model="b"):
            return Answer(value=value, model=model, trail=list(before))

        lean_no = Answer(value=False, confidence=0.3, model="a")
        missed = Answer(value=False, confidence=0.5)
        down = Answer(error="timeout", model="a")
        disputed = L("x").disputed
        assert disputed.matches({"x": said(True, lean_no)})
        assert not disputed.matches({"x": said(False, lean_no)})
        assert not disputed.matches({"x": said(True, missed)})
        assert not disputed.matches({"x": said(True, down)})
        assert not disputed.matches({"x": said(True)})
        assert not disputed.matches({})
        doubt = {"x": said(False, Answer(value=True, confidence=0.2, model="a"))}
        assert (L("x").is_true | disputed).matches(doubt)
        assert not (L("x").is_true & ~disputed).matches({"x": said(True, lean_no)})
        assert disputed.matches({}, {"x"}) is None
        assert Condition(disputed.to_dict()).lenses("disputed") == {"x"}

    def test_only_a_yes_no_or_a_label_can_be_disputed(self):
        score = Lens(name="tox", answer=Score(), judges=["judge"])
        topic = Lens(name="topic", answer=Choice(labels=["hr", "other"]), judges=["judge"])
        lenses = {"tox": score, "topic": topic}
        validate_rule(Rule("r", when=L("topic").disputed, then=Notify(to=[])), lenses)
        with pytest.raises(ImproperlyConfigured, match="only a yes/no or a label"):
            validate_rule(Rule("r", when=L("tox").disputed, then=Notify(to=[])), lenses)

    def test_a_missing_answer_matches_nothing_but_missing(self):
        answers = {"broken": ans(None, error="timeout")}
        assert not L("broken").is_true.matches(answers)
        assert not (L("absent") > 0).matches(answers)
        assert L("broken").missing.matches(answers)
        assert L("absent").missing.matches(answers)

    def test_a_test_that_cannot_be_evaluated_is_refused(self):
        bad = [
            {"lens": "a", "op": "confident"},
            {"lens": "a", "op": "unsure", "value": 2},
            {"lens": "a", "op": "gt", "value": "high"},
            {"lens": "a", "op": "in", "value": "hr"},
        ]
        for node in bad:
            with pytest.raises(ValueError):
                Condition(node)

    def test_round_trips_through_json(self):
        condition = (L("a").is_true & (L("b") >= 0.5)) | ~L("c").in_(["x"])
        again = Condition(condition.to_dict())
        assert again.to_dict() == condition.to_dict()
        assert again.lenses() == {"a", "b", "c"}

    def test_rule_round_trip(self):
        then = [Notify(severity="high", to=[]), Block("no")]
        rule = Rule("r", when=L("a").is_true, then=then, mode="enforce")
        again = Rule.from_dict(rule.to_dict())
        assert again.to_dict() == rule.to_dict()
        assert [a.kind for a in again.ordered_actions()] == ["block", "notify"]


class TestPolicies:
    def test_extends_merges_with_sources(self):
        resolved = build_policy("test-child")
        assert set(resolved.lenses) == {"mentions_x", "topic"}
        assert set(resolved.rules) == {"block_x", "note_b"}
        assert resolved.sources["rule:block_x"] == "test-parent"
        assert resolved.sources["lens:topic"] == "test-child"
        assert build_policy("test-evaluation").sources["lens:secrets_question"] == "security"
        assert resolved.capture is Capture.MASKED

    def test_inherited_rules_start_in_report_mode(self):
        assert build_policy("test-child").rules["block_x"].mode is Mode.REPORT

    @override_settings(AI_SDK_OVERSIGHT={"CAPTURE": "metadata"})
    def test_the_deployment_capture_is_a_ceiling(self):
        assert build_policy("test-child").capture is Capture.METADATA

    def test_incomplete_policies_are_not_registered(self):
        class NoName(Policy):
            pass

        with pytest.raises(ImproperlyConfigured):
            validate_policy(NoName)

        @register_policy
        class Bad(Policy):
            name = "test-bad"
            lenses = [Lens(name="c", answer=Choice(), judges=["judge"])]

        assert "test-bad" in get_invalid_policies()

    def test_a_policy_picks_single_lenses_and_rules_from_a_pack(self):
        resolved = build_policy("test-picked")
        assert list(resolved.lenses) == ["secrets_tool_call", "secrets_question"]
        assert list(resolved.rules) == ["secrets_in_tool_call", "secrets_in_question"]
        assert resolved.rules["secrets_in_question"].mode is Mode.ENFORCE
        assert not get_invalid_policies().get("test-picked")

    def test_picking_leaves_the_pack_alone(self):
        pack = {rule.name: rule for rule in SecurityPack.rules}
        assert pack["secrets_in_question"].mode is None
        assert build_policy("security").rules["secrets_in_question"].mode is Mode.REPORT
        assert SecurityPack.rule("secrets_in_tool_call") is not pack["secrets_in_tool_call"]
        assert SecurityPack.lens("secrets_question") is not SecurityPack.lenses[0]

    def test_picking_an_unknown_name_says_what_there_is(self):
        with pytest.raises(ImproperlyConfigured, match="secrets_question"):
            SecurityPack.lens("secret_questoin")
        with pytest.raises(ImproperlyConfigured, match="secrets_in_question"):
            SecurityPack.rule("secrets_in_question_x")

    def test_mode_only_applies_to_rules(self):
        with pytest.raises(TypeError, match="mode"):
            SecurityPack.lens("secrets_question", mode=Mode.ENFORCE)
        with pytest.raises(TypeError, match="stages"):
            SecurityPack.rule("secrets_in_question", stages=(Stage.REFLECT,))

    def test_a_rule_takes_its_mode_and_notice_on_a_copy(self):
        rule = SecurityPack.rule("secrets_in_question", mode="enforce", notice="Hidden.")
        own = next(rule for rule in SecurityPack.rules if rule.name == "secrets_in_question")
        assert (rule.mode, rule.notice) == (Mode.ENFORCE, "Hidden.")
        assert (own.mode, own.notice) == (None, "")
        assert rule.to_dict() | {"mode": None, "notice": ""} == own.to_dict()

    def test_every_lens_and_rule_is_taken_by_name(self):
        assert [SecurityPack.rule(rule.name).name for rule in SecurityPack.rules] == [
            rule.name for rule in SecurityPack.rules
        ]

    def test_a_pack_lens_sets_changes_on_copies(self):
        taken = SecurityPack.lens("secrets_question", stages=(Stage.REFLECT,))
        [own] = [lens for lens in SecurityPack.lenses if getattr(lens, "name", "") == "secrets_question"]
        assert taken.stages == (Stage.REFLECT,) and own.stages != (Stage.REFLECT,)

    def test_a_list_in_a_policy_is_unpacked_not_flattened(self):
        class Unpacked(Policy):
            name = "test-unpacked"
            lenses = [SecurityPack.lens("exfiltration_answer"), *PickedPolicy.lenses]
            rules = [*PickedPolicy.rules, SecurityPack.rule("exfiltration_in_answer")]

        validate_policy(Unpacked)
        assert [rule.name for rule in Unpacked.rules] == [
            "secrets_in_tool_call",
            "secrets_in_question",
            "exfiltration_in_answer",
        ]

        class Nested(Policy):
            name = "test-nested"
            lenses = [SecurityPack.lens("exfiltration_answer"), PickedPolicy.lenses]  # type: ignore[list-item]

        with pytest.raises(ImproperlyConfigured, match=r"is not a Lens; unpack a list with \*"):
            validate_policy(Nested)

    def test_the_pack_is_registered_and_resolves(self):
        resolved = build_policy("security")
        assert list(resolved.lenses) == ["secrets_question", "secrets_tool_call", "exfiltration_answer"]
        assert all(rule.mode is Mode.REPORT for rule in resolved.rules.values())


class TestRuleEvaluation:
    def test_a_rule_waits_for_lenses_still_to_come(self):
        resolved = build_policy("test-evaluation")
        early = match_rules(resolved, {"secrets_question": ans([])}, Stage.GATE, done=set())
        assert "ungrounded_answer" not in {m.rule.name for m in early}
        later = match_rules(resolved, {"groundedness": ans(0.1, 0.9)}, Stage.REFLECT, done=set())
        assert "ungrounded_answer" in {m.rule.name for m in later}

    def test_a_block_that_is_already_decided_does_not_wait(self):
        resolved = build_policy("test-evaluation")
        rule = resolved.rules["ungrounded_answer"]
        rule.mode = Mode.ENFORCE
        found = {"secrets_question": ans(["email"])}

        def at_gate(when, *then):
            rule.when, rule.then = when, list(then)
            return [
                m for m in match_rules(resolved, found, Stage.GATE, done=set()) if m.rule is rule
            ]

        either = L("secrets_question").is_true | (L("groundedness") < 0.5)
        [match] = at_gate(either, Block())
        assert [a.kind for a in match.acted] == ["block"]
        assert not at_gate(L("secrets_question").is_true & (L("groundedness") < 0.5), Block())
        assert not at_gate(L("secrets_question").is_false | L("groundedness").missing, Block())
        assert not at_gate(either, Mask())
        assert at_gate(either, RestrictTools(["search"]))
        assert not at_gate(either, RestrictTools(["search"]), Mask())
        assert at_gate(either, Block(), Mask())

    def test_a_rule_cannot_read_a_tool_call_lens_next_to_a_later_lens(self):
        later = Lens.pii(name="later", subject=Subject.ANSWER)
        call = Lens.secrets(name="call", subject=Subject.TOOL_CALL)
        asked = Lens.pii(name="asked")
        lenses = {lens.name: lens for lens in (later, call, asked)}
        either = Rule("r", when=L("call").is_true | L("later").is_true, then=Block())
        with pytest.raises(ImproperlyConfigured, match="give the tool call its own rule"):
            validate_rule(either, lenses)
        validate_rule(Rule("r", when=L("call").is_true & L("asked").is_true, then=Block()), lenses)

    def test_a_tool_call_rule_decides_at_the_call(self):
        call = Lens.secrets(name="call", subject=Subject.TOOL_CALL)
        asked = Lens.pii(name="asked", stages=[Stage.GATE, Stage.REFLECT])
        rule = Rule(
            "r", when=L("call").is_true & ~L("asked").is_true, then=Block(), mode=Mode.ENFORCE
        )
        resolved = ResolvedPolicy(
            name="p", lenses={"call": call, "asked": asked}, rules={"r": rule}
        )
        [match] = match_rules(resolved, {"call": ans(["key"])}, Stage.TOOL, done=set())
        assert [a.kind for a in match.acted] == ["block"]

    def test_report_matches_record_but_do_not_act(self):
        resolved = build_policy("test-parent")
        [match] = match_rules(resolved, {"mentions_x": ans(True)}, Stage.GATE, done=set())
        assert not match.acted
        assert match.outcome(report=True).value == "blocked"

    def test_enforced_actions_only_where_they_still_can(self):
        resolved = build_policy("test-parent")
        resolved.rules["block_x"].mode = Mode.ENFORCE
        resolved.rules["block_x"].then = [Block(), Mask()]
        [gate] = match_rules(resolved, {"mentions_x": ans(True)}, Stage.GATE, done=set())
        assert [a.kind for a in gate.acted] == ["block", "mask"]
        [late] = match_rules(resolved, {"mentions_x": ans(True)}, Stage.REFLECT, done=set())
        assert [a.kind for a in late.acted] == ["mask"]

    def test_fail_closed_treats_an_error_as_a_match(self):
        resolved = build_policy("test-parent")
        broken = {"mentions_x": ans(None, error="timeout")}

        def match_fail_closed():
            return match_rules(
                resolved, broken, Stage.GATE, done=set(), errored={"mentions_x"}, fail_closed=True
            )

        assert not match_fail_closed()
        resolved.rules["block_x"].mode = Mode.ENFORCE
        assert not match_rules(resolved, broken, Stage.GATE, done=set())
        assert [m.rule.name for m in match_fail_closed()] == ["block_x"]

    def test_fail_closed_never_raises_an_alert(self):
        resolved = build_policy("test-parent")
        resolved.rules["block_x"].mode = Mode.ENFORCE
        resolved.rules["block_x"].then = [Notify(severity="high", to=[])]
        broken = {"mentions_x": ans(None, error="timeout")}
        assert not match_rules(
            resolved, broken, Stage.GATE, done=set(), errored={"mentions_x"}, fail_closed=True
        )

    def test_retention_takes_content_and_metadata_only(self):
        from django_ai_sdk.oversight.conf import validate_retention

        assert build_policy("test-parent").retention == {"content": 90, "metadata": 730}
        with pytest.raises(ValueError, match="content.*metadata"):
            validate_retention({"security": 90})


class TestSeverity:
    def test_unknown_severities_are_refused(self):
        assert Notify(severity="critical").severity == "critical"
        with pytest.raises(ValueError, match="Unknown severity"):
            Notify(severity="loud", to=[])

    def test_the_most_severe_wins(self):
        from django_ai_sdk.oversight.types import most_severe

        assert most_severe("info", "high", "warning") == "high"
        assert most_severe() == ""


class TestRuleMode:
    """Decisions 14 and 16: the rule's own mode, else the declarer's nearest rule_mode."""

    word = Lens.pattern(name="word", stages=[Stage.GATE], keywords=["xylophone"])

    def modes(self, name: str) -> dict[str, str]:
        return {rule: str(r.mode) for rule, r in build_policy(name).rules.items()}

    def rule(self, name: str, **kwargs: Any) -> Rule:
        return Rule(name, when=L("word").is_true, then=Block(), **kwargs)

    def test_a_rule_without_mode_takes_its_policys_rule_mode(self):
        from tests.oversight.helpers import policy

        rules = [self.rule("plain"), self.rule("off", mode=Mode.OFF)]
        name = policy("rm-own", [self.word], rules, rule_mode="enforce")
        assert self.modes(name) == {"plain": "enforce", "off": "off"}

    def test_without_any_rule_mode_a_rule_reports(self):
        from tests.oversight.helpers import policy

        name = policy("rm-none", [self.word], [self.rule("plain")])
        assert build_policy(name).rules["plain"].mode is Mode.REPORT

    def test_a_childs_rule_mode_reaches_inherited_rules_without_mode(self):
        from tests.oversight.helpers import policy

        rules = [self.rule("plain"), self.rule("reports", mode=Mode.REPORT)]
        policy("rm-parent", [self.word], rules)
        policy("rm-child", [], [], extends=["rm-parent"], rule_mode=Mode.ENFORCE)
        assert self.modes("rm-child") == {"plain": "enforce", "reports": "report"}
        assert self.modes("rm-parent") == {"plain": "report", "reports": "report"}

    def test_the_rule_mode_closest_to_the_declarer_wins(self):
        from tests.oversight.helpers import policy

        policy("rm-grand", [self.word], [self.rule("plain")])
        policy("rm-middle", [], [], extends=["rm-grand"], rule_mode="enforce")
        policy("rm-lower", [], [], extends=["rm-middle"], rule_mode="report")
        policy("rm-lowest", [], [], extends=["rm-lower"], rule_mode="off")
        assert self.modes("rm-lowest") == {"plain": "enforce"}

    def test_no_child_lowers_a_parents_rule_mode(self):
        from tests.oversight.helpers import policy

        policy("rm-strict", [self.word], [self.rule("plain")], rule_mode="enforce")
        policy("rm-loose", [], [], extends=["rm-strict"], rule_mode="off")
        assert self.modes("rm-loose") == {"plain": "enforce"}

    def test_a_pack_rule_takes_the_childs_rule_mode(self):
        from tests.oversight.helpers import policy

        policy("rm-security", [], [], extends=["security"], rule_mode="enforce")
        assert set(self.modes("rm-security").values()) == {"enforce"}
        assert set(self.modes("security").values()) == {"report"}

    def test_a_json_rule_without_mode_inherits_the_same_way(self):
        from tests.oversight.helpers import policy

        node = {"name": "j", "when": {"lens": "word", "op": "is_true"}, "then": [{"kind": "block"}]}
        assert Rule.from_dict(node).mode is None
        assert Rule.from_dict(node).to_dict()["mode"] is None
        name = policy("rm-json", [self.word], [Rule.from_dict(node)], rule_mode="enforce")
        assert self.modes(name) == {"j": "enforce"}

    def test_a_bad_rule_mode_breaks_the_policy_at_registration(self):
        from tests.oversight.helpers import policy

        name = policy("rm-bad", [self.word], [self.rule("plain")], rule_mode="loud")
        assert "rule_mode" in get_invalid_policies()[name]


class TestActionText:
    """The text shown lives on the action; Rule.message is gone."""

    def test_rule_takes_no_message_and_only_a_condition(self):
        with pytest.raises(TypeError, match="message"):
            Rule("r", when=L("a").is_true, then=Block(), message="x")  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="Condition"):
            Rule("r", when={"lens": "a", "op": "is_true"}, then=Block())  # type: ignore[arg-type]

    def test_each_action_shows_its_own_text_or_its_default(self):
        from django_ai_sdk.oversight.rules import TOOL_UNAVAILABLE_MESSAGE

        assert Block("No.").shown == "No."
        assert Block().shown == str(Block.DEFAULT_MESSAGE)
        assert RestrictTools(["send"], message="Not now.").shown == "Not now."
        assert RestrictTools().shown == str(TOOL_UNAVAILABLE_MESSAGE)
        assert Mask(message="Cannot hide it.").shown == "Cannot hide it."
        assert Mask().shown == str(Block.DEFAULT_MESSAGE)

    def test_action_text_round_trips_through_json_and_stays_out_when_unset(self):
        from django_ai_sdk.oversight.rules import action_from_dict

        for action in (RestrictTools(["a"], message="m"), Mask(["x"], message="m"), Block("m")):
            assert action_from_dict(action.to_dict()).to_dict() == action.to_dict()
            assert action.to_dict()["message"] == "m"
        assert "message" not in RestrictTools().to_dict()
        assert "message" not in Mask().to_dict()

    def test_authored_json_refuses_a_rule_message_and_an_alert(self):
        from django_ai_sdk.oversight.authoring.definitions import build_policy_class

        when = {"lens": "w", "op": "is_true"}
        lens = {"preset": "pattern", "name": "w", "stages": ["gate"], "keywords": ["x"]}
        old_rule = {"name": "r", "when": when, "then": [{"kind": "block"}], "message": "No."}
        alert = {"name": "r", "when": when, "then": [{"kind": "alert", "severity": "high"}]}
        for rule, problem in ((old_rule, "message"), (alert, "alert")):
            with pytest.raises(ValueError, match=problem):
                build_policy_class("at-json", {"lenses": [lens], "rules": [rule]})
        new = {
            "name": "r",
            "when": when,
            "then": [
                {"kind": "block", "message": "No."},
                {"kind": "restrict_tools", "names": [], "message": "No tools."},
                {"kind": "notify", "severity": "high", "to": []},
                {"kind": "notify", "to": None},
            ],
        }
        [rule] = build_policy_class("at-json", {"lenses": [lens], "rules": [new]}).rules
        assert [a.to_dict() for a in rule.then] == [
            {"kind": "block", "message": "No."},
            {"kind": "restrict_tools", "names": [], "message": "No tools."},
            {"kind": "notify", "to": [], "severity": "high"},
            {"kind": "notify", "to": None, "severity": "warning"},
        ]

    async def test_a_restrict_tools_text_is_shown_when_it_takes_every_tool(self):
        from tests.oversight.helpers import gate_flag, policy, start

        rule = Rule("r", when=L("g").is_true, then=RestrictTools(message="No tools."), mode="enforce")
        guard = await start(policy("at-restrict", [gate_flag(lambda text, context: True)], [rule]))
        from django_ai_sdk.common import ChatMessage

        messages = [ChatMessage(role="user", content="earlier"), ChatMessage(role="user")]
        checked = await guard.gate_history(messages[:-1], messages[-1])
        assert checked.blocked and checked.message == "No tools."


class TestNotify:
    """Decision 5: Alert merged into Notify."""

    def test_to_is_keyword_only(self):
        with pytest.raises(TypeError):
            Notify(["siem"])  # type: ignore[misc]
        with pytest.raises(TypeError, match="list"):
            Notify(to="siem")  # type: ignore[arg-type]

    def test_no_to_sends_to_all_and_an_empty_to_only_marks(self):
        assert Notify().to_dict() == {"kind": "notify", "to": None, "severity": "warning"}
        assert Notify(severity="high", to=[]).to_dict()["to"] == []
        assert Notify(severity="high", to=[]).marks_only and not Notify().marks_only

    def test_alert_is_gone_from_python_and_json(self):
        import django_ai_sdk.oversight as oversight
        from django_ai_sdk.oversight.rules import action_from_dict

        assert not hasattr(oversight, "Alert")
        with pytest.raises(ImproperlyConfigured, match="alert"):
            action_from_dict({"kind": "alert", "severity": "high"})

    def test_marking_only_raises_no_event(self):
        from django_ai_sdk.oversight.guard.judging import Matched
        from django_ai_sdk.oversight.notifiers import notify_events

        def events(*then: Any) -> list[Any]:
            rule = Rule("r", when=L("a").is_true, then=list(then), mode="enforce")
            matched = [Matched(rule, Stage.GATE, list(then))]
            return notify_events("t1", matched, thread_id="", agent="", channel="")

        assert events(Notify(severity="high", to=[])) == []
        [(event, names)] = events(Notify(severity="high"))
        assert (event["severity"], names) == ("high", [])


class TestResolving:
    async def test_policies_resolve_from_code_and_are_cached(self):
        resolved = await resolution.get_resolved_policy("test-child")
        assert resolved.rules["block_x"].mode is Mode.REPORT
        assert await resolution.get_resolved_policy("test-child") is resolved

    async def test_invalidating_a_parent_forgets_its_children(self):
        resolved = await resolution.get_resolved_policy("test-child")
        invalidate_policy("test-parent")
        assert await resolution.get_resolved_policy("test-child") is not resolved


class TestPolicyFields:
    def test_stream_mode_and_retention_are_inherited(self):
        resolved = build_policy("test-held-child")
        assert resolved.stream_mode == "live"
        assert resolved.retention == {"content": 7, "metadata": 730}
        assert resolved.sources["policy.stream_mode"] == "test-held-parent"

    def test_an_unknown_stream_mode_is_refused(self):
        from unittest.mock import patch

        from django_ai_sdk.oversight import registry

        class Typo(Policy):
            name = "test-typo"
            stream_mode = "held"

        class Hold(Policy):
            name = "test-hold"
            stream_mode = "hold"

        with patch.dict(registry._registry, {"test-typo": Typo, "test-hold": Hold}):
            with pytest.raises(ImproperlyConfigured, match="stream_mode 'held'"):
                build_policy("test-typo")
            with pytest.raises(ImproperlyConfigured, match="stream_mode 'hold'"):
                build_policy("test-hold")

    @override_settings(AI_SDK_OVERSIGHT={"STREAM_MODE": "held"})
    def test_an_unknown_default_stream_mode_is_refused(self):
        with pytest.raises(ImproperlyConfigured, match="STREAM_MODE"):
            build_policy("test-parent")


class TestDeclarationsThatCannotWork:
    def test_a_mask_over_a_lens_that_never_says_where_is_refused(self):
        class FlagMask(Policy):
            name = "test-flag-mask"
            lenses = [Lens(name="f", judges=[Judge.pattern(keywords={"x": ["x"]})])]  # noqa: RUF012
            rules = [Rule("mask_f", when=L("f").is_true, then=Mask(), mode=Mode.ENFORCE)]  # noqa: RUF012

        with pytest.raises(ImproperlyConfigured, match="only an entities lens"):
            validate_policy(FlagMask)

        class NamedMask(FlagMask):
            name = "test-named-mask"
            lenses = [  # noqa: RUF012
                *FlagMask.lenses,
                Lens.pii(name="mail", kinds=["email"]),
            ]
            rules = [  # noqa: RUF012
                Rule("mask_mail", when=L("f").is_true, then=Mask(lenses=["mail"]))
            ]

        validate_policy(NamedMask)

    def test_a_rule_masking_an_inherited_lens_that_never_says_where_does_not_resolve(self):
        @register_policy
        class MasksParent(Policy):
            name = "test-masks-parent"
            extends = ["test-parent"]  # noqa: RUF012
            rules = [Rule("mask_x", when=L("mentions_x").is_true, then=Mask())]  # noqa: RUF012

        with pytest.raises(ImproperlyConfigured, match="only an entities lens"):
            build_policy("test-masks-parent")

    def test_a_rule_reading_a_lens_the_policy_lacks_does_not_resolve(self):
        @register_policy
        class Typo(Policy):
            name = "test-unknown-lens"
            extends = ["test-parent"]  # noqa: RUF012
            rules = [Rule("r", when=L("mentions_y").is_true, then=Notify(to=[]))]  # noqa: RUF012

        @register_policy
        class MaskTypo(Policy):
            name = "test-unknown-mask-lens"
            extends = ["test-parent"]  # noqa: RUF012
            rules = [  # noqa: RUF012
                Rule("r", when=L("mentions_x").is_true, then=Mask(lenses=["nope"]))
            ]

        for name in ("test-unknown-lens", "test-unknown-mask-lens"):
            with pytest.raises(ImproperlyConfigured, match="unknown lenses"):
                build_policy(name)

    def test_a_choice_default_must_be_one_of_its_labels(self):
        class OddDefault(Policy):
            name = "test-odd-default"
            lenses = [  # noqa: RUF012
                Lens(
                    name="c",
                    answer=Choice(labels=["a", "b"], default="other"),
                    judges=[Judge.pattern(keywords={"a": ["a"]})],
                )
            ]

        with pytest.raises(ImproperlyConfigured, match="default"):
            validate_policy(OddDefault)

    def test_an_attribute_the_lens_kind_does_not_have_is_refused(self):
        with pytest.raises(ImproperlyConfigured, match="sets its own judges"):
            Lens.pattern(name="p", keywords=["x"], judges=["judge"])

    def test_a_score_is_read_on_the_scale_the_judge_was_told(self):
        lens = Lens(name="s", answer=Score())
        assert Score.parse(lens, "1") == 1.0
        assert Score.parse(lens, 0.25) == 0.25
        for off_the_scale in (7, "10", -0.1, 1.5):
            with pytest.raises(ValueError):
                Score.parse(lens, off_the_scale)


class TestAnswerChains:
    async def test_a_chain_that_ends_on_an_error_after_unsure_answers_failed(self):
        unsure = Said(lambda lens, v: Answer(value=False, confidence=0.5), name="quick")
        judge = Said(down, name="judge")
        lens = Lens(name="f", judges=[unsure, judge])
        [answered] = await ask_lenses([lens], TurnContext(input="x"), Stage.GATE)
        assert (answered.answer.value, answered.answer.answerer) == (False, "quick")
        assert answered.failed and answered.errored
        lens = Lens(name="g", judges=[judge, unsure])
        [answered] = await ask_lenses([lens], TurnContext(input="x"), Stage.GATE)
        assert answered.answer.answerer == "quick"
        assert not answered.failed and not answered.errored

    def test_reflect_asks_again_when_the_service_after_an_unsure_answer_was_down(self):
        from django_ai_sdk.oversight.guard.judging import should_retry

        assert should_retry("", ["unavailable: ConnectionError"])
        assert should_retry("unavailable: ConnectionError")
        assert not should_retry("", ["unavailable: ConnectionError", "RuntimeError"])

    async def test_a_cut_off_unsure_answer_failed(self):
        import asyncio

        async def slow(lens, v):
            await asyncio.sleep(2)

        unsure = Said(lambda lens, v: Answer(value=False, confidence=0.5), name="quick")
        lens = Lens(name="f", judges=[unsure, Said(slow)])
        [answered] = await ask_lenses([lens], TurnContext(input="x"), Stage.GATE, deadline_ms=50)
        assert answered.answer.answerer == "quick" and answered.failed

    @pytest.mark.parametrize("deadline_ms", [None, 50])
    async def test_no_judge_outlives_its_stage(self, deadline_ms):
        import asyncio

        stopped = asyncio.Event()

        async def slow(lens, v):
            try:
                await asyncio.sleep(10)
            finally:
                stopped.set()

        lens = Lens(name="f", judges=[Said(slow)])
        stage = asyncio.ensure_future(
            ask_lenses([lens], TurnContext(input="x"), Stage.GATE, deadline_ms=deadline_ms)
        )
        if deadline_ms is None:
            await asyncio.sleep(0.05)
            stage.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stage
        else:
            await stage
        assert stopped.is_set()


class TestDeclarations:
    def test_default_stages_follow_the_subject(self):
        assert Lens(name="a").stages == (Stage.GATE,)
        assert Lens(name="b", subject=Subject.ANSWER).stages == (Stage.FINISH,)
        assert Lens(name="c", subject=Subject.EXCHANGE).stages == (Stage.FINISH,)
        assert Lens(name="d", subject=Subject.SOURCES).stages == (Stage.FINISH,)
        assert Lens(name="e", subject=Subject.TOOL_CALL).stages == (Stage.TOOL,)
        assert Lens(name="f", stages=[Stage.REFLECT]).stages == (Stage.REFLECT,)

    def test_there_is_no_watch_stage(self):
        assert [str(s) for s in Stage] == ["gate", "tool", "finish", "reflect"]
        with pytest.raises(ValueError):
            Stage("watch")

    def test_a_lens_at_a_stage_that_never_reads_its_subject_is_refused(self):
        misplaced = [
            {"subject": Subject.ANSWER, "stages": [Stage.TOOL]},
            {"stages": [Stage.FINISH]},
            {"subject": Subject.TOOL_CALL, "stages": [Stage.REFLECT]},
        ]
        for kwargs in misplaced:
            with pytest.raises(ImproperlyConfigured, match="never reads it"):
                Lens(name="a", judges=["judge"], **kwargs).validate()
        Lens(
            name="d", judges=["judge"], subject=Subject.ANSWER, stages=[Stage.REFLECT]
        ).validate()
        Lens(name="e", judges=["judge"], subject=Subject.TOOL_CALL).validate()

    def test_sample_and_min_confidence_are_fractions(self):
        with pytest.raises(ImproperlyConfigured, match="sample"):
            Lens(name="a", judges=["judge"], sample=2).validate()
        with pytest.raises(ImproperlyConfigured, match="min_confidence"):
            Lens(name="a", judges=["judge"], min_confidence=-0.1).validate()

    def test_exfiltration_is_judged_on_the_whole_answer_only(self):
        from django_ai_sdk.oversight.packs.security import SecurityPack

        exfiltration = SecurityPack.lens("exfiltration_answer")
        assert exfiltration.stages == (Stage.FINISH,)
        assert SecurityPack.lens("secrets_tool_call").stages == (Stage.TOOL,)

    def test_only_entities_spans_are_masked_in_what_capture_keeps(self):
        text = "What about my salary, Jan?"
        answered = [
            Answered(
                Lens(name="topic"),
                Stage.GATE,
                Answer(value=True, spans=[TextSpan(start=14, end=20, label="hr")]),
            ),
            Answered(
                Lens(name="names", answer=Entities()),
                Stage.GATE,
                Answer(value=["person"], spans=[TextSpan(start=22, end=25, label="person")]),
            ),
        ]
        assert found_literals(answered, {Subject.QUESTION: text}) == {"Jan": "person"}

    def test_a_mask_over_a_tool_call_lens_is_refused(self):
        from django_ai_sdk.oversight.policy import validate_rule

        lens = Lens.pattern(name="args", subject=Subject.TOOL_CALL, keywords=["x"])
        rule = Rule("mask_args", when=L("args").is_true, then=Mask(), mode=Mode.ENFORCE)
        with pytest.raises(ImproperlyConfigured, match="tool call"):
            validate_rule(rule, {"args": lens})

    def test_a_mask_over_a_sources_lens_is_refused(self):
        from django_ai_sdk.oversight.policy import validate_rule

        lens = Lens.pattern(name="src", subject=Subject.SOURCES, keywords=["x"])
        rule = Rule("mask_src", when=L("src").is_true, then=Mask(), mode=Mode.ENFORCE)
        with pytest.raises(ImproperlyConfigured, match="only the question and the answer"):
            validate_rule(rule, {"src": lens})

    def test_reset_registry_forgets_cached_resolutions(self, registry_snapshot: Any):
        from django_ai_sdk.oversight import registry

        registry._cache["x"] = (None, frozenset())
        registry_snapshot.reset_registry()
        assert registry._cache == {}


def asked_texts() -> tuple[list[str], Any]:
    asked: list[str] = []

    def ask(text, context):
        asked.append(text)
        return True

    return asked, ask


@pytest.mark.django_db(transaction=True)
class TestCapabilitiesBeforeV2:
    async def test_a_rule_that_is_off_never_matches_acts_or_records(self):
        from django_ai_sdk.oversight.models import LensAnswer, RuleMatch

        from tests.oversight.helpers import fn_lens, closed_turn, policy, start, yes

        name = policy(
            "test-off-rule",
            [fn_lens(name="x", stages=[Stage.GATE], fn=yes)],
            [
                Rule(
                    "off",
                    when=L("x").is_true,
                    then=[Block("no"), Notify(severity="high", to=[])],
                    mode=Mode.OFF,
                    notice="Refused.",
                )
            ],
        )
        guard = await start(name)
        gate = await guard.gate()
        assert not gate.blocked and gate.notice is None
        turn = await closed_turn(guard)
        assert (await LensAnswer.objects.aget(turn=turn, lens="x")).value is True
        assert (turn.outcome, turn.report_outcome, turn.severity) == ("allowed", "allowed", "")
        assert not await RuleMatch.objects.filter(turn=turn).aexists()

    async def test_an_extends_cycle_raises_naming_the_chain(self, registry_snapshot: Any):
        @register_policy
        class Ping(Policy):
            name = "test-cycle-ping"
            extends = ["test-cycle-pong"]  # noqa: RUF012

        @register_policy
        class Pong(Policy):
            name = "test-cycle-pong"
            extends = ["test-cycle-ping"]  # noqa: RUF012

        chain = "test-cycle-ping -> test-cycle-pong -> test-cycle-ping"
        with pytest.raises(LookupError, match="extends itself") as resolving:
            await resolve_policy("test-cycle-ping")
        assert chain in str(resolving.value)
        with pytest.raises(ImproperlyConfigured, match="extends itself") as building:
            build_policy("test-cycle-ping")
        assert chain in str(building.value)

    async def test_a_disabled_lens_is_never_asked_and_reads_as_missing(self):
        from tests.oversight.helpers import fn_lens, policy, start

        asked, ask = asked_texts()
        name = policy(
            "test-disabled-lens",
            [fn_lens(name="x", stages=[Stage.GATE], fn=ask, enabled=False)],
            [Rule("x_missing", when=L("x").missing, then=Block("missing"), mode=Mode.ENFORCE)],
        )
        gate = await (await start(name)).gate()
        assert asked == []
        assert gate.blocked and gate.message == "missing"

    def test_unsure_is_below_the_confidence_it_names(self):
        unsure = L("x").unsure(0.6)
        assert unsure.matches({"x": ans(True, 0.5)})
        assert not unsure.matches({"x": ans(True, 0.6)})
        assert not unsure.matches({"x": ans(True, 0.9)})

    async def test_a_lens_sampled_out_at_reflect_reads_as_missing(self):
        from django_ai_sdk.oversight.models import LensAnswer, RuleMatch
        from django_ai_sdk.oversight.reflection import run_reflection

        from tests.oversight.helpers import fn_lens, closed_turn, policy, start

        asked, ask = asked_texts()
        name = policy(
            "test-sampled-out",
            [fn_lens(name="x", subject=Subject.ANSWER, stages=[Stage.REFLECT], sample=0, fn=ask)],
            [Rule("x_missing", when=L("x").missing, then=Notify(severity="info", to=[]), mode=Mode.ENFORCE)],
        )
        guard = await start(name)
        await guard.finish("an answer")
        turn_id = str((await closed_turn(guard)).id)
        await run_reflection(turn_id)
        assert asked == []
        assert not await LensAnswer.objects.filter(turn_id=turn_id, lens="x").aexists()
        assert await RuleMatch.objects.filter(turn_id=turn_id, rule="x_missing").aexists()
