from __future__ import annotations

import pytest
from django.test import AsyncClient

from django_ai_sdk.oversight.authoring.models import AuthoredPolicy
from tests.oversight.authoring.helpers import AUTHOR, VIEW, refunds
from tests.oversight.helpers import browser

BASE = "/api/oversight/authoring"


pytestmark = pytest.mark.urls("tests.oversight.review.urls")


@pytest.mark.usefixtures("no_reflect_queue")
@pytest.mark.django_db(transaction=True)
class TestRoutes:
    async def test_save_read_toggle_try_and_delete(self):
        client = await browser(AUTHOR, VIEW)
        saved = await client.put(
            f"{BASE}/policies/refunds/", refunds(), content_type="application/json"
        )
        assert saved.status_code == 200, saved.content
        assert saved.json()["loaded"] is True
        assert set(saved.json()) == {
            *AuthoredPolicy.DEFINITION_FIELDS,
            *("name", "is_active", "loaded", "error", "updated_by", "updated_at"),
        }

        listed = await client.get(f"{BASE}/policies/")
        assert [p["name"] for p in listed.json()] == ["refunds"]
        detail = await client.get(f"{BASE}/policies/refunds/")
        assert detail.json()["is_active"] is True

        mode = await client.patch(
            f"{BASE}/policies/refunds/rules/no_refunds/",
            {"mode": "report"},
            content_type="application/json",
        )
        assert mode.status_code == 200, mode.content
        assert mode.json()["rules"][0]["mode"] == "report"
        off = await client.patch(
            f"{BASE}/policies/refunds/", {"is_active": False}, content_type="application/json"
        )
        assert off.status_code == 200 and off.json()["is_active"] is False
        inherited = await client.patch(
            f"{BASE}/policies/refunds/rules/block_x/",
            {"mode": "off"},
            content_type="application/json",
        )
        assert inherited.status_code == 400
        await client.patch(
            f"{BASE}/policies/refunds/rules/no_refunds/",
            {"mode": "enforce"},
            content_type="application/json",
        )
        await client.patch(
            f"{BASE}/policies/refunds/", {"is_active": True}, content_type="application/json"
        )

        tried = await client.post(
            f"{BASE}/policies/refunds/try/",
            {"question": "I want a refund"},
            content_type="application/json",
        )
        assert tried.status_code == 200, tried.content
        assert tried.json()["outcome"] == "blocked"

        gone = await client.delete(f"{BASE}/policies/refunds/")
        assert gone.status_code == 204
        assert (await client.get(f"{BASE}/policies/refunds/")).status_code == 404

    async def test_the_catalog_names_judges_but_never_their_config(self, settings):
        from django_ai_sdk.oversight import register_judge

        settings.AI_SDK_OVERSIGHT = {
            **getattr(settings, "AI_SDK_OVERSIGHT", {}),
            "JUDGES": {"judge": {"kind": "llm", "api_key_env": "SECRET_ENV"}},
        }
        register_judge("test_even", lambda text, context: len(text) % 2 == 0)
        client = await browser(VIEW)
        catalog = (await client.get(f"{BASE}/catalog/")).json()
        assert catalog["judges"] == ["judge", "test_even"]
        assert "SECRET_ENV" not in str(catalog)
        assert catalog["judge_kinds"] == {"all_checks": ["checks"], "pattern": ["keywords"]}
        assert catalog["answers"]["choice"] == ["labels", "default", "criteria"]
        assert sorted(catalog["answers"]) == ["choice", "entities", "flag", "score"]
        assert catalog["presets"]["pii"] == ["kinds"]
        assert catalog["presets"]["pattern"] == ["keywords"]
        assert "patterns" not in str(catalog["presets"])
        assert catalog["subjects"][:2] == ["question", "answer"]
        assert "alert" not in catalog["actions"]
        assert {"name": "au-base", "label": "au-base", "origin": "code"} in catalog["policies"]

    async def test_options_sit_at_the_top_level_of_the_body(self):
        client = await browser(AUTHOR, VIEW)
        body = refunds(rule_mode="enforce", fail_mode="closed", retention={"content": 30})
        saved = await client.put(f"{BASE}/policies/refunds/", body, content_type="application/json")
        assert saved.status_code == 200, saved.content
        out = (await client.get(f"{BASE}/policies/refunds/")).json()
        assert "options" not in out
        assert (out["rule_mode"], out["fail_mode"], out["retention"]) == (
            "enforce",
            "closed",
            {"content": 30},
        )
        assert (out["capture"], out["stream_mode"]) == ("", "")

    async def test_the_old_options_wrapper_is_refused_not_ignored(self):
        client = await browser(AUTHOR, VIEW)
        old = refunds(options={"fail_mode": "open"})
        refused = await client.put(f"{BASE}/policies/refunds/", old, content_type="application/json")
        assert refused.status_code == 422

    async def test_a_definition_that_does_not_check_is_a_400(self):
        client = await browser(AUTHOR, VIEW)
        bad = await client.put(
            f"{BASE}/policies/au-base/", refunds(), content_type="application/json"
        )
        assert bad.status_code == 400
        assert "declared in code" in bad.json()["message"]

    async def test_an_eq_true_test_on_a_flag_lens_saves(self):
        client = await browser(AUTHOR, VIEW)
        lens = {
            "name": "refund",
            "stages": ["gate"],
            "judges": [{"kind": "pattern", "keywords": ["refund"]}],
        }
        rule = {
            "name": "no_refunds",
            "when": {"lens": "refund", "op": "eq", "value": True},
            "then": [{"kind": "block"}],
            "mode": "enforce",
        }
        saved = await client.put(
            f"{BASE}/policies/refunds/",
            refunds(lenses=[lens], rules=[rule]),
            content_type="application/json",
        )
        assert saved.status_code == 200, saved.content

    async def test_an_undefined_judge_alias_is_a_400(self):
        client = await browser(AUTHOR, VIEW)
        lens = {"name": "refund", "stages": ["gate"], "judges": ["nope"]}
        bad = await client.put(
            f"{BASE}/policies/refunds/",
            refunds(lenses=[lens], rules=[]),
            content_type="application/json",
        )
        assert bad.status_code == 400
        assert "'nope'" in bad.json()["message"]

    @pytest.mark.parametrize(
        ("method", "url", "body"),
        [
            ("get", "/catalog/", None),
            ("get", "/policies/", None),
            ("put", "/policies/refunds/", refunds()),
            ("post", "/policies/refunds/try/", {"question": "hi"}),
            ("patch", "/policies/refunds/", {"is_active": False}),
            ("patch", "/policies/refunds/rules/no_refunds/", {"mode": "off"}),
            ("patch", "/policies/refunds/lenses/refund/", {"enabled": False}),
            ("delete", "/policies/refunds/", None),
        ],
    )
    async def test_every_route_checks_a_permission(self, method, url, body):
        client = await browser()
        call = getattr(client, method)
        kwargs = {"content_type": "application/json"} if body is not None else {}
        response = await call(f"{BASE}{url}", *([body] if body is not None else []), **kwargs)
        assert response.status_code == 403, (url, response.content)

    async def test_a_stranger_is_turned_away(self):
        response = await AsyncClient().get(f"{BASE}/policies/")
        assert response.status_code == 401


@pytest.mark.django_db(transaction=True)
class TestResolvedPolicy:
    async def test_a_policy_shows_its_own_and_inherited_parts(self):
        client = await browser(AUTHOR, VIEW)
        await client.put(f"{BASE}/policies/refunds/", refunds(), content_type="application/json")

        resolved = (await client.get(f"{BASE}/policies/refunds/resolved/")).json()

        assert (resolved["origin"], resolved["extends"]) == ("authored", ["au-base"])
        lenses = {lens["name"]: lens for lens in resolved["lenses"]}
        assert (lenses["refund"]["source"], lenses["mentions_x"]["source"]) == (
            "refunds",
            "au-base",
        )
        assert lenses["refund"]["stages"] == ["gate"]
        rules = {rule["name"]: rule for rule in resolved["rules"]}
        assert rules["block_x"]["source"] == "au-base"
        assert rules["no_refunds"]["when"] == {"lens": "refund", "op": "is_true"}
        assert rules["no_refunds"]["then"][0]["message"] == "Refunds go through support."

    async def test_a_built_in_policy_resolves_too(self):
        client = await browser(VIEW)

        resolved = await client.get(f"{BASE}/policies/security/resolved/")

        assert resolved.status_code == 200, resolved.content
        assert resolved.json()["origin"] != "authored"
        assert (await client.get(f"{BASE}/policies/nope/resolved/")).status_code == 404

    async def test_only_who_may_see_authoring(self):
        client = await browser()
        assert (await client.get(f"{BASE}/policies/security/resolved/")).status_code == 403
