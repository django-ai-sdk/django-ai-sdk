from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from django.test import override_settings
from django_ai_sdk.agents import Agent
from django_ai_sdk.oversight import (
    Notify,
    Lens,
    L,
    Judge,
    Mask,
    Mode,
    Policy,
    Rule,
    register_judge,
    register_policy,
)
from django_ai_sdk.oversight.rules import Block
from django_ai_sdk.oversight.checks import check_oversight, check_oversight_deploy
from django_ai_sdk.oversight.conf import DEFAULTS, dbos_schedule
from django_ai_sdk.oversight.notifiers import LogNotifier
from django_ai_sdk.oversight.types import Stage, Subject
from django_ai_sdk.permissions import AllowAll

from tests.oversight.helpers import (
    ENFORCE,
    policy,
)


def check_ids(**settings: Any) -> set[str]:
    from django_ai_sdk.oversight.checks import check_oversight

    with override_settings(**settings):
        return {m.id for m in check_oversight()}


def keys(**configured: Any) -> str:
    with override_settings(AI_SDK_OVERSIGHT=configured):
        from django_ai_sdk.oversight.checks import settings_checks

        return " ".join(error.msg for error in settings_checks())


class TestSettingsSchema:
    def test_a_valid_configuration_has_no_problems(self):
        assert not keys(
            FAIL_MODE="open",
            DEADLINE_MS={"gate": 2000, "finish": None},
            CAPTURE="metadata",
            RETENTION={"content": 30},
            MAX_INPUT_CHARS=None,
            MAX_OTHER_TEXT_CHUNKS=4,
            JUDGES={"judge": {"kind": "llm", "model": "m"}, "own": {"class": "myapp.Blocklist"}},
            NOTIFIERS=[{"class": "LogNotifier"}, {"class": "myapp.Slack", "name": "ops"}],
        )

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("FAIL_MODE", {"gate": "closed"}),
            ("FAIL_MODE", "closd"),
            ("CAPTURE", "everything"),
            ("STREAM_MODE", "hold"),
            ("CLIENT_DETAIL", "staff"),
            ("ENABLED", "yes"),
            ("DEADLINE_MS", {"watch": 300}),
            ("DEADLINE_MS", {"gate": "1s"}),
            ("DEADLINE_MS", 1000),
            ("MAX_INPUT_CHARS", -1),
            ("MAX_OTHER_TEXT_CHUNKS", 0),
            ("MAX_OTHER_TEXT_CHUNKS", None),
            ("RETENTION", {"content": 0}),
            ("JUDGES", ["judge"]),
            ("JUDGES", {"judge": Judge.llm(model="m")}),
            ("JUDGES", {"judge": {"kind": "llm"}, "classifier": "judge"}),
            ("JUDGES", {"judge": {"model": "m"}}),
            ("JUDGES", {"judge": {"kind": "llm", "class": "myapp.Blocklist"}}),
            ("NOTIFIERS", "myapp.Slack"),
            ("NOTIFIERS", ["myapp.Slack"]),
            ("NOTIFIERS", [{"url": "https://example.test/hook"}]),
            ("NOTIFIERS", [LogNotifier()]),
        ],
    )
    def test_a_value_of_the_wrong_kind_is_an_error(self, key, value):
        assert key in keys(**{key: value})

    def test_the_message_says_what_the_key_accepts(self):
        assert keys(FAIL_MODE="closd") == "AI_SDK_OVERSIGHT['FAIL_MODE'] must be one of 'closed', 'open'."

    def test_the_notifiers_message_names_the_dict_form(self):
        assert keys(NOTIFIERS=["LogNotifier"]) == (
            "AI_SDK_OVERSIGHT['NOTIFIERS'] must be a list of {\"class\": ..., **kwargs} dicts,"
            " where \"class\" is a built-in notifier's name or a dotted path, such as"
            ' [{"class": "LogNotifier"}, {"class": "WebhookNotifier", "url": ...}].'
        )

    def test_the_judges_message_names_kind_and_class(self):
        assert keys(JUDGES={"judge": {"model": "m"}}) == (
            "AI_SDK_OVERSIGHT['JUDGES'] must be a dict by judge name of"
            " {\"kind\": ..., **kwargs} with a kind of 'pattern', 'llm', 'local', 'typesafe',"
            " 'all_checks',"
            ' or {"class": "dotted.Path", **kwargs} for a Judge subclass of your own,'
            ' such as {"judge": {"kind": "llm", "model": "gpt-4.1"}};'
            " register a Judge instance or a function with register_judge."
        )

    @pytest.mark.parametrize(
        "schedule",
        [{}, {"prune": "0 3 * * *"}, {"prune": "0 3 * * *", "sweep": "*/10 * * * *"}],
    )
    def test_a_schedule_maps_jobs_to_crons(self, schedule):
        assert not keys(SCHEDULE=schedule)

    @pytest.mark.parametrize(
        "schedule",
        [
            "0 3 * * *",
            {"forget": "0 3 * * *"},
            {"prune": "daily"},
            {"prune": "0 3 * *"},
            {"prune": "0 3 * * * *"},
            {"sweep": "99 * * * *"},
            {"sweep": None},
        ],
    )
    def test_a_schedule_of_another_shape_is_refused(self, schedule):
        assert keys(SCHEDULE=schedule).startswith(
            "AI_SDK_OVERSIGHT['SCHEDULE'] must be a dict of 5-field cron expressions by job"
        )
        with override_settings(AI_SDK_OVERSIGHT={"SCHEDULE": schedule}):
            assert dbos_schedule() == {}

    def test_a_schedule_without_the_durable_app_warns(self, monkeypatch):
        from django_ai_sdk.oversight import checks

        assert "ai_sdk.oversight.W020" not in check_ids(
            AI_SDK_OVERSIGHT={"SCHEDULE": {"prune": "0 3 * * *"}}
        )
        monkeypatch.setattr(checks, "is_durable_installed", lambda: False)
        assert "ai_sdk.oversight.W020" in check_ids(
            AI_SDK_OVERSIGHT={"SCHEDULE": {"prune": "0 3 * * *"}}
        )
        assert "ai_sdk.oversight.W020" not in check_ids(AI_SDK_OVERSIGHT={})

    def test_every_setting_has_a_rule(self):
        from django_ai_sdk.oversight.checks import ACCEPTS

        assert list(ACCEPTS) == list(DEFAULTS)

    def test_validators_are_registered_in_code_not_settings(self):
        assert "VALIDATORS" in keys(VALIDATORS={"even": "tests.oversight.test_checks.keys"})

    def test_a_key_that_is_not_a_setting_names_it_and_the_keys(self):
        with override_settings(AI_SDK_OVERSIGHT={"GATE_DEADLINE_MS": 500}):
            found = [m for m in check_oversight() if m.id == "ai_sdk.oversight.E012"]
        assert len(found) == 1
        assert "GATE_DEADLINE_MS" in found[0].msg and "DEADLINE_MS" in found[0].hint

    def test_an_unknown_key_lists_the_keys(self):
        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLCY": "x"}):
            found = [m for m in check_oversight() if m.id == "ai_sdk.oversight.E012"]
        assert "DEFAULT_POLICY" in found[0].hint


class TestPolicyAndDeployChecks:
    def test_an_agent_naming_an_unregistered_policy_is_an_error(self):
        from django_ai_sdk.oversight.checks import agent_checks

        cls = type(
            "Typo",
            (Agent,),
            {
                "_skip_auto_register": True,
                "permissions": [AllowAll],
                "oversight": type("Suport", (Policy,), {"name": "suport"}),
            },
        )
        with patch("django_ai_sdk.agents.registry.registry.all", lambda: {"a": cls()}):
            found = agent_checks()
        assert [m.id for m in found] == ["ai_sdk.oversight.E009"]

    def _deploy_ids(self, name: str, **configured: Any) -> list[str]:
        settings = {"DEFAULT_POLICY": name, **configured}
        with (
            override_settings(AI_SDK_OVERSIGHT=settings),
            patch("django_ai_sdk.agents.registry.registry.all", dict),
        ):
            return [m.id for m in check_oversight_deploy()]

    def test_an_enforced_gate_rule_only_a_slow_judge_answers_is_a_deploy_warning(self):
        name = policy(
            "fc-judge-only",
            [Lens(name="j", stages=[Stage.GATE], judges=[Judge.llm(model="m")])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert "ai_sdk.oversight.E013" in self._deploy_ids(name)
        assert "ai_sdk.oversight.E013" not in self._deploy_ids(name, DEADLINE_MS={"gate": 60_000})

    def test_a_slow_judge_behind_an_unsure_pattern_miss_is_a_deploy_warning(self):
        name = self._chain("fc-judge-behind-patterns", miss_confidence=0.5)
        assert "ai_sdk.oversight.E013" in self._deploy_ids(name)

    def test_a_local_classifier_is_not_a_slow_judge(self):
        name = policy(
            "fc-local",
            [Lens(name="j", stages=[Stage.GATE], judges=[Judge.local()])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert "ai_sdk.oversight.E013" not in self._deploy_ids(name)

    def test_a_slow_custom_external_judge_is_a_deploy_warning(self):
        from django_ai_sdk.oversight import Judge

        class Remote(Judge):
            external = "my service"
            timeout = 30.0

            async def answer(self, lens, context):
                return None

        name = policy(
            "fc-custom-external",
            [Lens(name="j", stages=[Stage.GATE], judges=[Remote()])],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert "ai_sdk.oversight.E013" in self._deploy_ids(name)

    def test_a_slow_judge_on_a_tool_call_lens_is_a_deploy_warning(self):
        name = policy(
            "fc-tool-judge",
            [
                Lens(
                    name="j",
                    subject=Subject.TOOL_CALL,
                    stages=[Stage.TOOL],
                    judges=[Judge.llm(model="m")],
                )
            ],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )
        assert "ai_sdk.oversight.E013" in self._deploy_ids(name)
        assert "ai_sdk.oversight.E013" not in self._deploy_ids(name, DEADLINE_MS={"tool": 60_000})

    def _chain(self, name: str, *, miss_confidence: float) -> str:
        return policy(
            name,
            [
                Lens(
                    name="j",
                    stages=[Stage.GATE],
                    judges=[
                        Judge.pattern(patterns=[r"ignore"], miss_confidence=miss_confidence),
                        Judge.llm(model="m"),
                    ],
                )
            ],
            [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
        )

    def test_a_report_or_alert_rule_on_a_slow_judge_is_not_flagged(self):
        name = policy(
            "fc-judge-report",
            [Lens(name="j", stages=[Stage.GATE], judges=[Judge.llm(model="m")])],
            [
                Rule("r", when=L("j").is_true, then=Block(), mode=Mode.REPORT),
                Rule("a", when=L("j").is_true, then=Notify(to=[]), mode=ENFORCE),
            ],
        )
        assert "ai_sdk.oversight.E013" not in self._deploy_ids(name)


@pytest.mark.usefixtures("no_reflect_queue")
class TestChecks:
    def test_every_id_is_namespaced(self):
        from django_ai_sdk.oversight.checks import check_oversight

        with override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard", "X": 1}):
            ids = {m.id for m in check_oversight()}
        assert ids and all(i.startswith("ai_sdk.oversight.") for i in ids)

    def test_unknown_settings_keys_are_errors(self):
        assert "ai_sdk.oversight.E012" in check_ids(AI_SDK_OVERSIGHT={"DEFAULT_POLCY": "x"})
        assert "ai_sdk.oversight.E012" not in check_ids(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": ""})

    def test_a_live_stream_with_an_enforced_finish_mask_warns(self):
        live = check_ids(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard", "STREAM_MODE": "live"})
        assert "ai_sdk.oversight.W011" in live
        assert "ai_sdk.oversight.W011" not in check_ids(
            AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "test-guard"}
        )

    def test_an_enforced_rule_no_judge_answers(self):
        from django.core.checks import ERROR, WARNING

        from django_ai_sdk.oversight.checks import policy_checks

        def level(judge: Any) -> list[int]:
            name = policy(
                f"fc-blind-{type(judge).__name__}",
                [Lens(name="j", judges=[judge])],
                [Rule("r", when=L("j").is_true, then=Block(), mode=ENFORCE)],
            )
            found = policy_checks(set())
            return [
                (m.id.rsplit(".", 1)[1], m.level)
                for m in found
                if m.id.endswith((".E007", ".W008")) and repr(name) in m.msg
            ]

        assert level(Judge.maybe("fc-nobody")) == [("W008", WARNING)]
        assert level("fc-nobody") == [("E007", ERROR)]

    def test_an_optional_judge_that_is_defined_but_cannot_run_is_an_error(self):
        from django_ai_sdk.oversight.judges.typesafe import TypeSafe
        from django_ai_sdk.oversight.checks import lens_checks
        from django_ai_sdk.oversight.registry import build_policy

        name = policy(
            "fc-maybe-defined",
            [Lens(name="risky", question="Risky?", judges=[Judge.maybe("classifier")])],
            [Rule("r", when=L("risky").is_true, then=Block(), mode=ENFORCE)],
        )
        register_judge("classifier", Judge.typesafe())
        with (
            override_settings(AI_SDK_OVERSIGHT={}),
            patch.object(TypeSafe, "missing", return_value="no key"),
        ):
            found = lens_checks(name, build_policy(name))
        assert [m.id.rsplit(".", 1)[1] for m in found] == ["E007"]

    def test_an_enforced_rule_on_a_lens_its_judges_cannot_answer(self):
        from django_ai_sdk.oversight import Entities
        from django_ai_sdk.oversight.judges.typesafe import TypeSafe
        from django_ai_sdk.oversight.checks import lens_checks
        from django_ai_sdk.oversight.registry import build_policy

        name = policy(
            "fc-entities-classifier",
            [Lens(name="names", answer=Entities(), question="Which?", judges=[Judge.typesafe()])],
            [Rule("r", when=L("names").is_true, then=Block(), mode=ENFORCE)],
        )
        with patch.object(TypeSafe, "missing", return_value=""):
            found = lens_checks(name, build_policy(name))
        assert [m.id.rsplit(".", 1)[1] for m in found] == ["E007"]

    def test_a_notify_that_reaches_no_one_is_flagged(self):
        from django_ai_sdk.oversight.rules import Notify
        from django_ai_sdk.oversight.checks import policy_checks

        lens = Lens(name="j", judges=[Judge.pattern(patterns=[r"x"])])
        when = L("j").is_true
        typo = policy("fc-notify-typo", [lens], [Rule("r", when=when, then=Notify(to=["siem"]))])
        loud = policy("fc-notify-none", [lens], [Rule("r", when=when, then=Notify(), mode=ENFORCE)])

        def found(id: str, in_use: set[str], **configured: Any) -> list[str]:
            with override_settings(AI_SDK_OVERSIGHT=configured):
                return [m.msg for m in policy_checks(in_use) if m.id.endswith(id)]

        notifiers = {"NOTIFIERS": [{"class": "django_ai_sdk.oversight.notifiers.LogNotifier"}]}
        assert any(repr(typo) in msg for msg in found(".E014", set(), **notifiers))
        assert not any(repr(loud) in msg for msg in found(".E014", set(), **notifiers))
        assert any(repr(loud) in msg for msg in found(".W015", {loud}))
        assert not found(".W015", {loud}, **notifiers)

    def test_a_notify_that_only_marks_the_turn_is_not_flagged(self):
        from django_ai_sdk.oversight.checks import policy_checks
        from django_ai_sdk.oversight.rules import Notify

        lens = Lens(name="j", judges=[Judge.pattern(patterns=[r"x"])])
        rule = Rule("r", when=L("j").is_true, then=Notify(severity="high", to=[]), mode=ENFORCE)
        quiet = policy("fc-notify-marks-only", [lens], [rule])

        def found(in_use: set[str], **configured: Any) -> list[str]:
            with override_settings(AI_SDK_OVERSIGHT=configured):
                return [m.id for m in policy_checks(in_use) if repr(quiet) in m.msg]

        notifiers = {"NOTIFIERS": [{"class": "django_ai_sdk.oversight.notifiers.LogNotifier"}]}
        assert found({quiet}) == []
        assert found({quiet}, **notifiers) == []

    def test_a_block_that_waits_for_a_reflect_lens_warns(self):
        from django_ai_sdk.oversight.checks import policy_checks

        gate = Lens(name="g", stages=[Stage.GATE], judges=[Judge.pattern(patterns=[r"x"])])
        later = Lens(name="later", stages=[Stage.REFLECT], judges=[Judge.pattern(patterns=[r"y"])])
        both = L("g").is_true & L("later").is_true
        mixed = policy(
            "fc-reflect-block",
            [gate, later],
            [Rule("r", when=both, then=Block(), mode=ENFORCE)],
        )
        reported = policy(
            "fc-reflect-report", [gate, later], [Rule("r", when=both, then=Block())]
        )
        alone = policy(
            "fc-gate-block",
            [gate, later],
            [
                Rule("r", when=L("g").is_true, then=Block(), mode=ENFORCE),
                Rule("a", when=both, then=Notify(severity="info", to=[]), mode=ENFORCE),
            ],
        )
        warned = [m.msg for m in policy_checks(set()) if m.id.endswith(".W018")]
        assert any(repr(mixed) in msg and "'r'" in msg for msg in warned)
        assert not any(repr(reported) in msg or repr(alone) in msg for msg in warned)

    def test_a_mask_that_waits_past_the_gate_warns(self):
        from django_ai_sdk.oversight.checks import policy_checks

        asked = Lens.pii(name="asked", stages=[Stage.GATE], kinds=["email"])
        said = Lens.pii(name="said", subject=Subject.ANSWER, stages=[Stage.FINISH], kinds=["email"])
        either = L("asked").is_true | L("said").is_true
        waits = policy(
            "fc-mask-waits", [asked, said], [Rule("m", when=either, then=Mask(), mode=ENFORCE)]
        )
        split = policy(
            "fc-mask-split",
            [asked, said],
            [
                Rule("m", when=L("asked").is_true, then=Mask(), mode=ENFORCE),
                Rule("n", when=L("said").is_true, then=Mask(), mode=ENFORCE),
            ],
        )
        warned = [m.msg for m in policy_checks(set()) if m.id.endswith(".W019")]
        assert any(repr(waits) in msg and "'m'" in msg for msg in warned)
        assert not any(repr(split) in msg for msg in warned)

    def test_a_policy_name_declared_twice_is_an_error(self, registry_snapshot: Any):
        class First(Policy):
            name = "test-twice"
            lenses = []
            rules = []

        class Second(Policy):
            name = "test-twice"
            lenses = []
            rules = []

        register_policy(First)
        register_policy(Second)
        assert registry_snapshot.find_policy_class("test-twice") is First
        assert "ai_sdk.oversight.E010" in check_ids()

    def test_the_default_capture_is_masked(self):
        assert DEFAULTS["CAPTURE"] == "masked"


def errors_with(check_id: str, **configured: Any) -> list[Any]:
    from django.core.checks import ERROR

    with override_settings(AI_SDK_OVERSIGHT=configured):
        found = [m for m in check_oversight() if m.id == f"ai_sdk.oversight.{check_id}"]
    assert all(m.level == ERROR for m in found)
    return found


class TestEachErrorIsRaised:
    def test_a_registered_policy_that_cannot_build_is_e002(self, registry_snapshot: Any):
        @register_policy
        class Ping(Policy):
            name = "test-e002-ping"
            extends = ["test-e002-pong"]  # noqa: RUF012

        @register_policy
        class Pong(Policy):
            name = "test-e002-pong"
            extends = ["test-e002-ping"]  # noqa: RUF012

        found = [m.msg for m in errors_with("E002")]
        assert any("'test-e002-ping'" in msg and "extends itself" in msg for msg in found)

    def test_a_lens_naming_an_undefined_judge_alias_is_e004(self, registry_snapshot: Any):
        policy("fc-e004", [Lens(name="j", judges=["no_such_alias"])], [])
        found = [m.msg for m in errors_with("E004")]
        assert any("'fc-e004'" in msg and "'no_such_alias'" in msg for msg in found)

    def test_a_judge_setting_that_cannot_be_built_is_e005(self):
        judges = {"broken": {"class": "tests.oversight.test_checks.NoSuchJudge"}}
        found = [m.msg for m in errors_with("E005", JUDGES=judges)]
        assert len(found) == 1 and "'broken'" in found[0]

    def test_a_validator_nobody_registered_is_e004(self, registry_snapshot: Any):
        checks = [Judge.all_checks(["no_such_check"])]
        policy("fc-e004-check", [Lens(name="c", judges=checks, min_confidence=0)], [])
        found = [m.msg for m in errors_with("E004")]
        assert any("'fc-e004-check'" in msg and "'no_such_check'" in msg for msg in found)

    def test_a_registered_judge_satisfies_e004(self, registry_snapshot: Any):
        register_judge("fc_own", lambda text, context: False)
        policy("fc-e004-own", [Lens(name="j", judges=["fc_own"])], [])
        assert not [m for m in errors_with("E004") if "'fc-e004-own'" in m.msg]

    def test_a_default_policy_that_names_no_policy_is_e006(self):
        found = [m.msg for m in errors_with("E006", DEFAULT_POLICY="no-such-policy")]
        assert len(found) == 1 and "'no-such-policy'" in found[0]
        assert not errors_with("E006", DEFAULT_POLICY="security")


class TestJudgePoolDeployChecks:
    def deploy(self, **configured: Any) -> list[Any]:
        with (
            override_settings(AI_SDK_OVERSIGHT=configured),
            patch("django_ai_sdk.agents.registry.registry.all", dict),
        ):
            return [m for m in check_oversight_deploy() if m.id[-4:] in {"E016", "E017"}]

    def test_a_name_in_both_pools_is_e016(self):
        register_judge("fc_both", Judge.pattern(patterns=["x"]))
        [found] = self.deploy(JUDGES={"fc_both": {"kind": "typesafe"}})
        assert found.id == "ai_sdk.oversight.E016" and "'fc_both'" in found.msg
        assert not self.deploy(JUDGES={"fc_other": {"kind": "typesafe"}})

    def test_a_registered_function_without_text_and_context_is_e017(self):
        register_judge("fc_one_arg", lambda text: False)
        register_judge("fc_two_args", lambda text, context: False)
        [found] = self.deploy()
        assert found.id == "ai_sdk.oversight.E017" and "'fc_one_arg'" in found.msg

    def test_an_inline_function_without_text_and_context_is_e017(self, registry_snapshot: Any):
        def three(text, context, extra):
            return False

        policy("fc-e017", [Lens(name="j", judges=[three])], [])
        [found] = self.deploy()
        assert "three" in found.msg and "'fc-e017'" in found.msg

    def test_neither_refuses_an_authored_definition(self, registry_snapshot: Any):
        from django_ai_sdk.oversight.checks import policy_errors
        from django_ai_sdk.oversight.registry import build_policy

        register_judge("fc_dup", lambda text: False)
        name = policy("fc-pool", [Lens(name="j", judges=["fc_dup"])], [])
        with override_settings(AI_SDK_OVERSIGHT={"JUDGES": {"fc_dup": {"kind": "typesafe"}}}):
            assert policy_errors(name, build_policy(name)) == []


def test_the_manual_lists_every_check_id():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = "".join(
        p.read_text(encoding="utf-8") for p in (root / "django_ai_sdk/oversight").rglob("*.py")
    )
    raised = set(re.findall(r'id=f"\{PREFIX\}\.([EW]\d{3})"', code)) | {"E012"}
    manual = (root / "docs/content/manual/oversight.md").read_text(encoding="utf-8")
    section = manual.split("\n## System checks\n", 1)[1].split("\n## ", 1)[0]
    listed = set(re.findall(r"^\| `ai_sdk\.oversight\.([EW]\d{3})`", section, re.M))
    assert listed == raised
