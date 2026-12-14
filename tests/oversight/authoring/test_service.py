from __future__ import annotations

import pytest
from django_ai_sdk.errors import UserError
from django_ai_sdk.oversight.authoring.models import AuthoredPolicy
from django_ai_sdk.oversight.authoring.schemas import PolicyIn, TryIn
from django_ai_sdk.oversight.authoring.services import AuthoringService
from django_ai_sdk.oversight.registry import find_policy_class
from django_ai_sdk.oversight.registry import get_resolved_policy
from django_ai_sdk.permissions import ConflictError, PermissionDenied

from tests.oversight.authoring.helpers import AUTHOR, VIEW, refunds
from tests.oversight.helpers import make_agent, start_guard
from tests.oversight.review.helpers import reader


async def author():
    return await reader(AUTHOR, VIEW)


async def save(name: str = "refunds", **changes):
    return await AuthoringService.save_policy(
        name, PolicyIn(**refunds(**changes)), user=await author()
    )


def judged(*judges) -> dict:
    return {"name": "refund", "stages": ["gate"], "judges": list(judges)}


async def gate(policy: str, text: str):
    guard = await start_guard(make_agent([], None, policy=policy), channel="api", input=text)
    return await guard.gate()


@pytest.mark.django_db(transaction=True)
class TestWhoMayAuthor:
    async def test_staff_alone_may_neither_see_nor_author(self):
        staff = await reader(staff=True)
        with pytest.raises(PermissionDenied):
            await AuthoringService.list_policies(user=staff)
        with pytest.raises(PermissionDenied):
            await AuthoringService.save_policy("refunds", PolicyIn(**refunds()), user=staff)

    async def test_seeing_is_not_authoring_or_trying(self):
        viewer = await reader(VIEW)
        assert await AuthoringService.list_policies(user=viewer) == []
        with pytest.raises(PermissionDenied):
            await AuthoringService.save_policy("refunds", PolicyIn(**refunds()), user=viewer)
        with pytest.raises(PermissionDenied):
            await AuthoringService.try_policy("refunds", TryIn(question="hi"), user=viewer)
        assert not await AuthoredPolicy.objects.aexists()

@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestSaving:
    async def test_a_saved_policy_runs_like_code(self):
        out = await save()
        assert (out.is_active, out.loaded, out.error) == (True, True, "")
        refused = await gate("refunds", "I want a refund")
        assert refused.blocked and refused.message == "Refunds go through support."
        assert (await gate("refunds", "a xylophone")).blocked
        assert not (await gate("refunds", "hello")).blocked
        resolved = await get_resolved_policy("refunds")
        assert resolved is not None and resolved.origin == "authored"

    async def test_a_lens_of_keywords_and_a_registered_check_run_too(self):
        from django_ai_sdk.oversight import Answer, register_judge

        @register_judge("test_no_iban_word")
        def no_iban_word(text, context):
            if "iban" in text.lower():
                return Answer(value=True, rationale="No account numbers here.")
            return False

        lenses = [
            judged({"kind": "pattern", "keywords": ["refund"]}, {"maybe": "judge"}),
            {
                "name": "iban",
                "stages": ["gate"],
                "judges": [{"kind": "all_checks", "checks": ["test_no_iban_word"]}],
                "min_confidence": 0,
            },
        ]
        rules = [
            *refunds()["rules"],
            {
                "name": "no_iban",
                "when": {"lens": "iban", "op": "is_true"},
                "then": [{"kind": "block", "message": "No."}],
                "mode": "enforce",
            },
        ]
        await save(lenses=lenses, rules=rules)
        assert (await gate("refunds", "I want a refund")).blocked
        assert (await gate("refunds", "my IBAN please")).message == "No."
        assert not (await gate("refunds", "hello")).blocked

    async def test_two_creates_of_one_name_at_once_conflict(self):
        from unittest.mock import patch

        from django_ai_sdk.oversight.authoring import services
        from django_ai_sdk.oversight.authoring.loader import load_authored_policies

        def other_request_creates_it_first() -> None:
            if not AuthoredPolicy.objects.filter(name="refunds").exists():
                AuthoredPolicy.objects.create(name="refunds")
            load_authored_policies()

        with (
            patch.object(services, "load_authored_policies", other_request_creates_it_first),
            pytest.raises(ConflictError),
        ):
            await save()

    async def test_a_save_replaces_the_definition(self):
        await save()
        rules = refunds()["rules"]
        rules[0]["mode"] = "report"
        await save(rules=rules)
        assert not (await gate("refunds", "I want a refund")).blocked
        assert await AuthoredPolicy.objects.acount() == 1

    async def test_deleting_refuses_the_turns_that_name_it(self):
        await save()
        assert await AuthoringService.delete_policy("refunds", user=await author())
        assert find_policy_class("refunds") is None
        assert not await AuthoredPolicy.objects.aexists()
        assert (await gate("refunds", "hello")).blocked
        assert not await AuthoringService.delete_policy("refunds", user=await author())


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestAgentLookingUpAnAuthoredPolicy:
    def agent_choosing(self, name: str):
        from django_ai_sdk.oversight import get_policy_class

        agent = make_agent([], None)

        async def get_oversight(*, channel, user):
            return get_policy_class(name)

        agent.get_oversight = get_oversight
        return agent

    async def test_get_oversight_runs_the_authored_policy_it_looks_up(self, fresh_loader):
        from django_ai_sdk.oversight import open_turn
        from django_ai_sdk.oversight.registry import invalidate_policy, unregister_policy
        from django_ai_sdk.oversight.authoring.loader import LoadedPolicies

        await save()
        # A fresh process: nothing loaded until the turn runs the policy loaders.
        unregister_policy("refunds")
        vars(fresh_loader).update(vars(LoadedPolicies()))
        invalidate_policy()
        async with open_turn(
            self.agent_choosing("refunds"), channel="api", input="I want a refund"
        ) as opened:
            gate = await opened.guard.gate()
        assert gate.blocked and gate.message == "Refunds go through support."
        assert opened.guard.policy is not None and opened.guard.policy.origin == "authored"

    async def test_an_unknown_name_fails_closed(self):
        from django_ai_sdk.oversight import open_turn

        from tests.oversight.helpers import closed_turn, fail_closed_mode

        with fail_closed_mode():
            async with open_turn(
                self.agent_choosing("no-such-policy"), channel="api", input="hello"
            ) as opened:
                assert (await opened.guard.gate()).blocked
                turn = await closed_turn(opened.guard)
        assert (turn.outcome, turn.error) == ("blocked", "policy could not be chosen")


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestToggling:
    async def test_an_own_rule_changes_mode(self):
        await save()
        out = await AuthoringService.set_rule_mode(
            "refunds", "no_refunds", "report", user=await author()
        )
        assert out is not None and out.rules[0]["mode"] == "report"
        assert not (await gate("refunds", "I want a refund")).blocked

    async def test_an_own_lens_turns_off(self):
        await save()
        await AuthoringService.set_lens_enabled("refunds", "refund", False, user=await author())
        assert not (await gate("refunds", "I want a refund")).blocked

    async def test_a_policy_turned_off_still_runs_what_it_extends(self):
        await save()
        out = await AuthoringService.set_active("refunds", False, user=await author())
        assert out is not None and not out.is_active and out.loaded
        assert not (await gate("refunds", "I want a refund")).blocked
        assert (await gate("refunds", "a xylophone")).blocked
        await AuthoringService.set_active("refunds", True, user=await author())
        assert (await gate("refunds", "I want a refund")).blocked

    async def test_an_inherited_rule_or_lens_cannot_be_toggled(self):
        await save()
        user = await author()
        with pytest.raises(UserError, match="changes only in code"):
            await AuthoringService.set_rule_mode("refunds", "block_x", "off", user=user)
        with pytest.raises(UserError, match="changes only in code"):
            await AuthoringService.set_lens_enabled("refunds", "mentions_x", False, user=user)
        assert (await gate("refunds", "a xylophone")).blocked

    async def test_a_code_policy_cannot_be_toggled(self):
        assert await AuthoringService.set_active("au-base", False, user=await author()) is None
        assert (await gate("au-base", "a xylophone")).blocked

    async def test_toggling_takes_authoring(self):
        await save()
        with pytest.raises(PermissionDenied):
            await AuthoringService.set_active("refunds", False, user=await reader(VIEW))


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestWhatADefinitionMayNotDo:
    async def refused(self, name: str = "refunds", **changes) -> str:
        with pytest.raises(UserError) as caught:
            await save(name, **changes)
        assert not await AuthoredPolicy.objects.filter(name=name).aexists()
        return str(caught.value)

    async def test_take_a_code_policys_name(self):
        assert "declared in code" in await self.refused("au-base")

    async def test_redefine_an_inherited_rule(self):
        rules = [{**refunds()["rules"][0], "name": "block_x", "mode": "report"}]
        assert "'block_x' of 'au-base' is replaced" in await self.refused(rules=rules)

    async def test_redefine_an_inherited_lens(self):
        lenses = [{**refunds()["lenses"][0], "name": "mentions_x"}]
        assert "'mentions_x' of 'au-base' is replaced" in await self.refused(lenses=lenses)

    async def test_configure_a_regex_inline(self):
        lenses = [{**refunds()["lenses"][0], "patterns": ["(a+)+$"]}]
        assert "does not take ['patterns']" in await self.refused(lenses=lenses)

    async def test_give_a_patterns_judge_a_regex(self):
        regex = {"kind": "pattern", "patterns": ["(a+)+$"]}
        assert "takes only ['keywords']" in await self.refused(lenses=[judged(regex)])

    async def test_import_any_class(self):
        assert "cannot be written here" in await self.refused(
            lenses=[judged({"class": "os.system"})]
        )
        assert "cannot be written here" in await self.refused(
            lenses=[judged({"kind": "llm", "model": "m"})]
        )

    async def test_name_a_judge_nobody_set_up(self):
        refused = await self.refused(lenses=[judged("no-such-judge")])  # E004, a 400
        assert "names judge 'no-such-judge'" in refused
        malformed = judged({"maybe": "no-such-judge", "optional": True})
        assert "an optional judge is" in await self.refused(lenses=[malformed])

    async def test_name_a_check_nobody_registered(self):
        checks = {"kind": "all_checks", "checks": ["no_such_validator"]}
        lens = {"name": "refund", "judges": [checks], "min_confidence": 0}
        refused = await self.refused(lenses=[lens])  # E004 since decision 11, still a 400
        assert "'no_such_validator'" in refused and "register_judge" in refused

    async def test_read_a_lens_it_does_not_have(self):
        rules = [{**refunds()["rules"][0], "when": {"lens": "nope", "op": "is_true"}}]
        assert await self.refused(rules=rules)

    async def test_leave_out_what_must_be_extended(self, settings):
        settings.AI_SDK_OVERSIGHT_AUTHORING = {"MUST_EXTEND": ["au-base"]}
        assert "MUST_EXTEND" in await self.refused(extends=[])

    async def test_open_up_a_parent_that_fails_closed(self):
        assert "fail_mode 'open'" in await self.refused(fail_mode="open")

    async def test_stream_an_answer_it_withholds_at_finish(self):
        lenses = [{**refunds()["lenses"][0], "stages": ["finish"], "subject": "answer"}]
        refused = await self.refused(lenses=lenses, stream_mode="live")
        assert "streams it live" in refused

    async def test_add_to_a_parent_with_a_warning_of_its_own(self):
        out = await save(extends=["au-base", "au-live"])
        assert out.loaded and out.error == ""
        lenses = [{**refunds()["lenses"][0], "stages": ["finish"], "subject": "answer"}]
        out = await save("more", extends=["au-base", "au-live"], lenses=lenses)
        assert out.loaded
        assert "streams it live" in await self.refused(
            "other", extends=["au-base"], lenses=lenses, stream_mode="live"
        )

    async def test_mask_the_question_on_a_rule_that_waits_past_the_gate(self):
        lenses = [
            {"preset": "pii", "name": "mail", "kinds": ["email"]},
            {"preset": "pii", "name": "mail_out", "kinds": ["email"], "subject": "answer"},
        ]
        both = {"all": [{"lens": name, "op": "is_true"} for name in ("mail", "mail_out")]}
        rule = {"name": "mask_mail", "when": both, "then": [{"kind": "mask"}], "mode": "enforce"}
        refused = await self.refused(lenses=lenses, rules=[rule])
        assert "the model reads the question unmasked" in refused

    async def test_grow_without_bound(self):
        lenses = [{**refunds()["lenses"][0], "name": f"l{i}"} for i in range(51)]
        assert "at most 50 lenses" in await self.refused(lenses=lenses, rules=[])
        extends = ["au-base"] * 21
        assert "at most 20 policies to extend" in await self.refused(extends=extends)

    async def test_extend_an_authored_policy(self):
        await save()
        refused = await self.refused("child", extends=["au-base", "refunds"], lenses=[], rules=[])
        assert "['refunds'] are authored" in refused

    async def test_capture_more_than_a_parent(self):
        refused = await self.refused(extends=["au-metadata"], capture="masked")
        assert "capture 'masked' keeps more than 'au-metadata'" in refused

    async def test_keep_turns_longer_than_a_parent(self):
        refused = await self.refused(extends=["au-short"], retention={"content": 60})
        assert "content retention of 60 days is longer than the 30 days 'au-short' keeps" in refused
        refused = await self.refused(retention={"content": 91})
        assert "longer than the 90 days 'au-base' keeps" in refused
        await save(extends=["au-short"], retention={"content": 7})


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestTrying:
    async def test_a_draft_runs_without_being_saved(self):
        draft = PolicyIn(**refunds())
        out = await AuthoringService.try_policy(
            "refunds", TryIn(definition=draft, question="I want a refund"), user=await author()
        )
        assert out.outcome == "blocked" and out.ended_stage == "gate"
        assert "no_refunds" in out.stages[0].rules
        assert not await AuthoredPolicy.objects.aexists()
        assert find_policy_class("refunds") is None


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestOtherProcesses:
    async def test_another_process_follows_and_unregisters(self, fresh_loader):
        from django_ai_sdk.oversight.authoring.loader import (
            LoadedPolicies,
            aload_authored_policies,
        )

        await save()
        other = LoadedPolicies()
        from django_ai_sdk.oversight.registry import unregister_policy

        unregister_policy("refunds")
        await aload_authored_policies(other)
        assert find_policy_class("refunds") is not None
        await AuthoringService.delete_policy("refunds", user=await author())
        await aload_authored_policies(other)
        assert find_policy_class("refunds") is None

    async def test_a_save_that_commits_out_of_order_is_seen(self):
        from datetime import timedelta

        from django_ai_sdk.oversight.authoring.loader import (
            LoadedPolicies,
            aload_authored_policies,
        )

        first = await save()
        await save("later", extends=["au-base"], lenses=[], rules=[])
        other = LoadedPolicies()
        await aload_authored_policies(other)
        rules = [{**refunds()["rules"][0], "mode": "report"}]
        assert first.updated_at is not None
        await AuthoredPolicy.objects.filter(name="refunds").aupdate(
            rules=rules, updated_at=first.updated_at - timedelta(seconds=1)
        )
        await aload_authored_policies(other)
        cls = find_policy_class("refunds")
        assert cls is not None and cls.rules[0].mode == "report"

    async def test_a_policy_that_no_longer_loads_is_refused_not_skipped(self):
        await save()
        from django_ai_sdk.oversight.authoring.loader import (
            aload_authored_policies,
            loaded_policies,
        )
        from django_ai_sdk.oversight.registry import unregister_policy

        unregister_policy("au-base")
        loaded_policies.stamp = None
        await aload_authored_policies()
        assert find_policy_class("refunds") is None
        assert "au-base" in loaded_policies.broken["refunds"]
        assert (await gate("refunds", "hello")).blocked

    async def test_a_row_extending_an_authored_policy_does_not_load(self, fresh_loader):
        from django_ai_sdk.oversight.authoring.loader import aload_authored_policies

        await save()
        await AuthoredPolicy.objects.acreate(name="refunds-eu", extends=["refunds"])
        await aload_authored_policies(fresh_loader)
        assert find_policy_class("refunds-eu") is None
        assert "authored" in fresh_loader.broken["refunds-eu"]


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestCodeKeepsItsRules:
    async def test_a_second_parent_cannot_replace_a_code_rule(self):
        with pytest.raises(UserError, match="'block_x' of 'au-base' is replaced"):
            await save("child", extends=["au-base", "au-off-x"], lenses=[], rules=[])
        assert (await gate("au-base", "a xylophone")).blocked

    async def test_a_preset_cannot_replace_a_lens_by_its_default_name(self, registry_snapshot):
        from django_ai_sdk.oversight import Block, L, Lens, Policy, Rule
        from django_ai_sdk.oversight.registry import register_policy

        class Guarded(Policy):
            name = "au-pii"
            lenses = [Lens.pii(stages=["gate"])]
            rules = [Rule("block_pii", when=L("pii").is_true, then=Block(), mode="enforce")]

        register_policy(Guarded)
        with pytest.raises(UserError, match="'pii' of 'au-pii' is replaced"):
            await save(
                "pii-off",
                extends=["au-pii"],
                lenses=[{"preset": "pii", "enabled": False}],
                rules=[],
            )


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestStillUsed:
    async def test_a_policy_an_agent_names_in_code_cannot_be_deleted(self, monkeypatch):
        from django_ai_sdk.agents.registry import registry

        await save()
        agent = make_agent([], None, policy="refunds")
        monkeypatch.setitem(registry._instances, "refund-bot", agent)
        with pytest.raises(UserError, match="name it in code"):
            await AuthoringService.delete_policy("refunds", user=await author())

    async def test_an_agent_on_the_default_policy_does_not_name_it_in_code(self, monkeypatch):
        from types import SimpleNamespace

        from django.test import override_settings
        from django_ai_sdk.agents.registry import registry

        await save()
        monkeypatch.setitem(registry._instances, "default-bot", SimpleNamespace(oversight=None))
        with (
            override_settings(AI_SDK_OVERSIGHT={"DEFAULT_POLICY": "refunds"}),
            pytest.raises(UserError, match="it is DEFAULT_POLICY") as refused,
        ):
            await AuthoringService.delete_policy("refunds", user=await author())
        assert "name it in code" not in str(refused.value)


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
async def test_a_code_policy_that_does_not_load_cannot_be_stood_in_for(registry_snapshot):
    from django_ai_sdk.oversight import Lens, Policy
    from django_ai_sdk.oversight.registry import get_invalid_policies, register_policy

    class Broken(Policy):
        name = "care"
        lenses = [Lens.pattern(name="twice", keywords=["a"]), Lens.pattern(name="twice", keywords=["b"])]  # noqa: RUF012

    register_policy(Broken)
    assert "care" in get_invalid_policies()
    with pytest.raises(UserError, match="declared in code that does not load"):
        await save("care", extends=["au-base"], lenses=[], rules=[])
    assert "care" in get_invalid_policies()
    from django_ai_sdk.oversight.authoring.loader import aload_authored_policies, loaded_policies

    await AuthoredPolicy.objects.acreate(name="care", extends=["au-base"])
    await aload_authored_policies()
    loaded_policies.stamp = None
    await aload_authored_policies()
    assert find_policy_class("care") is None
    assert "care" in get_invalid_policies()


@pytest.mark.usefixtures("postgres_only", "no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestWritesRacingOnPostgres:
    def test_a_save_and_a_toggle_both_land(self):
        from asgiref.sync import async_to_sync

        from tests.oversight.helpers import race

        user = async_to_sync(author)()
        for round_ in range(3):
            async_to_sync(save)()
            label = f"Refunds {round_}"
            race(
                lambda: async_to_sync(AuthoringService.save_policy)(
                    "refunds", PolicyIn(**refunds(label=label)), user=user
                ),
                lambda: async_to_sync(AuthoringService.set_active)("refunds", False, user=user),
            )
            row = AuthoredPolicy.objects.get(name="refunds")
            assert (row.label, row.is_active) == (label, False)
            row.delete()


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
async def test_a_code_policy_registered_later_takes_its_name_back(registry_snapshot):
    from django_ai_sdk.oversight import Block, L, Lens, Policy, Rule, register_policy

    class Care(Policy):
        name = "care"
        lenses = [Lens.pattern(name="pay", keywords=["salary"])]  # noqa: RUF012
        rules = [Rule("block_pay", when=L("pay").is_true, then=Block(), mode="enforce")]  # noqa: RUF012

    await save("care")
    assert find_policy_class("care") is not Care
    assert register_policy(Care) is Care  # changes in v2: decision 12
    assert find_policy_class("care") is Care
    assert (await gate("care", "what about my salary?")).blocked


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
async def test_an_authored_policy_extending_code_saves_when_it_replaces_nothing():
    from tests.oversight.helpers import INJECTION

    security = await get_resolved_policy("security")
    lens_fields = {name: dict(vars(lens)) for name, lens in security.lenses.items()}
    await gate("security", INJECTION)
    assert security.judges, "the gate builds the judges on the resolved policy"
    built = {name: judges for name, judges in security.judges.items()}
    await gate("security", INJECTION)
    assert all(security.judges[name] is judges for name, judges in built.items())
    assert {name: vars(lens) for name, lens in security.lenses.items()} == lens_fields
    out = await save("child", extends=["au-base", "security"], lenses=[], rules=[])
    assert (out.loaded, out.error) == (True, "")
    assert (await gate("child", "a xylophone")).blocked


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestRuleMode:
    async def test_an_authored_rule_mode_raises_the_security_parts_it_extends(self):
        from django_ai_sdk.oversight.registry import build_policy

        assert build_policy("security.secrets").rules["secrets_in_tool_call"].mode == "report"
        out = await save(
            "child",
            extends=["au-base", "security.secrets"],
            rule_mode="enforce",
            lenses=[],
            rules=[],
        )
        assert (out.loaded, out.error, out.rule_mode) == (True, "", "enforce")
        resolved = await get_resolved_policy("child")
        assert resolved is not None
        assert resolved.rules["secrets_in_tool_call"].mode == "enforce"

    async def test_rule_mode_reaches_its_own_rules_that_set_none(self):
        rules = [{key: value for key, value in refunds()["rules"][0].items() if key != "mode"}]
        await save(rules=rules)
        assert not (await gate("refunds", "I want a refund")).blocked
        await save(rules=rules, rule_mode="enforce")
        assert (await gate("refunds", "I want a refund")).blocked

    async def test_rule_mode_still_cannot_hide_a_replaced_rule(self):
        rules = [{**refunds()["rules"][0], "name": "block_x"}]
        with pytest.raises(UserError, match="'block_x' of 'au-base' is replaced"):
            await save(rules=rules, rule_mode="enforce")

    async def test_an_unknown_rule_mode_is_refused(self):
        with pytest.raises(UserError, match="rule_mode 'loud'"):
            await save(rule_mode="loud")
