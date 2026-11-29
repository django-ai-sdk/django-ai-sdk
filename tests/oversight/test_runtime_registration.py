from __future__ import annotations

import pytest
from django_ai_sdk.oversight import Block, L, Lens, Policy, Rule
from django_ai_sdk.oversight.registry import build_policy
from django_ai_sdk.oversight.registry import find_policy_class, register_policy, unregister_policy
from django_ai_sdk.oversight.registry import _loaders, get_resolved_policy, invalidate_policy, register_policy_loader, resolve_policy
from django_ai_sdk.oversight.trial import dry_run
from django_ai_sdk.oversight.types import Outcome, Stage


def draft(name: str = "draft") -> type[Policy]:
    return type(
        "Draft",
        (Policy,),
        {
            "name": name,
            "lenses": [Lens.pattern(name="refund", stages=[Stage.GATE], keywords=["refund"])],
            "rules": [
                Rule("no_refunds", when=L("refund").is_true, then=Block("No."), mode="enforce")
            ],
        },
    )


class TestDrafts:
    def test_build_takes_a_class_that_is_not_registered(self, registry_snapshot):
        resolved = build_policy("draft", policy_class=draft())
        assert set(resolved.rules) == {"no_refunds"}
        assert find_policy_class("draft") is None

    async def test_resolve_takes_a_draft_class_and_leaves_it_unregistered(self, registry_snapshot):
        resolved = await resolve_policy("draft", policy_class=draft())
        assert set(resolved.rules) == {"no_refunds"}
        assert find_policy_class("draft") is None

    @pytest.mark.django_db(transaction=True)
    async def test_dry_run_takes_a_resolved_draft(self, registry_snapshot):
        result = await dry_run(await resolve_policy("draft", policy_class=draft()), question="I want a refund")
        assert result.outcome is Outcome.BLOCKED
        assert result.stage(Stage.GATE).message == "No."


@pytest.mark.django_db(transaction=True)
class TestLoaders:
    async def test_a_loader_runs_before_a_lookup_and_may_register(self, registry_snapshot):
        calls = []

        async def loader():
            calls.append(1)
            if find_policy_class("loaded") is None:
                register_policy(draft("loaded"))

        register_policy_loader(loader)
        try:
            resolved = await get_resolved_policy("loaded")
        finally:
            _loaders.remove(loader)
        assert resolved is not None and "no_refunds" in resolved.rules
        assert calls

    async def test_loaders_run_at_most_once_per_runtime_cache_seconds(self, registry_snapshot):
        calls = []

        async def loader():
            calls.append(1)

        register_policy_loader(loader)
        try:
            await get_resolved_policy("missing")
            await get_resolved_policy("missing")
            assert len(calls) == 1
            invalidate_policy()
            await get_resolved_policy("missing")
            assert len(calls) == 2
        finally:
            _loaders.remove(loader)

    async def test_a_failing_loader_keeps_what_is_registered(self, registry_snapshot):
        register_policy(draft("kept"))

        async def broken():
            raise RuntimeError("database gone")

        register_policy_loader(broken)
        try:
            assert await get_resolved_policy("kept") is not None
        finally:
            _loaders.remove(broken)

    async def test_resolve_runs_the_loaders_and_uses_the_cache(self, registry_snapshot):
        calls = []

        async def loader():
            calls.append(1)
            if find_policy_class("loaded") is None:
                register_policy(draft("loaded"))

        register_policy_loader(loader)
        try:
            first = await resolve_policy("loaded")
            assert await resolve_policy("loaded") is first
        finally:
            _loaders.remove(loader)
        assert calls == [1] and "no_refunds" in first.rules

    async def test_resolve_takes_a_registered_class(self, registry_snapshot):
        cls = register_policy(draft("by-class"))
        assert (await resolve_policy(cls)).name == "by-class"
        with pytest.raises(LookupError, match="register_policy"):
            await resolve_policy(draft("unregistered"))

    async def test_resolve_raises_lookup_error_with_the_reason(self, registry_snapshot):
        class Loops(Policy):
            name = "rt-loops"
            extends = ["rt-loops"]  # noqa: RUF012

        register_policy(Loops)
        with pytest.raises(LookupError, match="extends itself"):
            await resolve_policy("rt-loops")
        with pytest.raises(LookupError, match="No oversight policy 'rt-missing'"):
            await resolve_policy("rt-missing")

    async def test_an_unregistered_policy_is_unknown_at_once(self, registry_snapshot):
        register_policy(draft("gone"))
        assert await get_resolved_policy("gone") is not None
        unregister_policy("gone")
        assert find_policy_class("gone") is None
        assert await get_resolved_policy("gone") is None


async def test_lookups_during_a_load_wait_for_it(registry_snapshot):
    import asyncio

    from django_ai_sdk.oversight import Policy
    from django_ai_sdk.oversight import registry
    from django_ai_sdk.oversight.registry import register_policy

    class Late(Policy):
        name = "rt-late"

    async def slow_loader() -> None:
        await asyncio.sleep(0.01)
        register_policy(Late)

    registry._loaders.append(slow_loader)
    registry._loaded_at = float("-inf")
    try:
        found = await asyncio.gather(registry.get_resolved_policy("rt-late"), registry.get_resolved_policy("rt-late"))
    finally:
        registry._loaders.remove(slow_loader)
    assert all(policy is not None for policy in found)
