from __future__ import annotations

import asyncio
import time
from datetime import timedelta

import pytest
from asgiref.sync import sync_to_async
from django.utils import timezone

from django_ai_sdk.oversight import durable
from django_ai_sdk.oversight.models import Turn

SCHEDULE = {"prune": "0 3 * * *", "sweep": "*/10 * * * *"}


async def a_turn(**fields) -> Turn:
    defaults = {"created_at": timezone.now(), "channel": "api", "policy": "p"}
    return await Turn.objects.acreate(
        **{**defaults, **fields}, agent_id="agent", agent_fingerprint="f"
    )


async def schedules(runtime) -> dict[str, tuple[str, str]]:
    return {
        s["schedule_name"]: (s["workflow_name"], s["schedule"])
        for s in await runtime.client().list_schedules_async()
    }


async def fired(runtime, name: str, seconds: float = 20) -> None:
    handle = await sync_to_async(runtime.client().trigger_schedule)(name)
    deadline = time.monotonic() + seconds
    while (status := (await sync_to_async(handle.get_status)()).status) != "SUCCESS":
        assert status != "ERROR", f"{name} failed"
        assert time.monotonic() < deadline, f"{name} is still {status}"
        await asyncio.sleep(0.1)


@pytest.mark.django_db(transaction=True)
class TestOversightSchedules:
    async def test_off_by_default_nothing_is_scheduled(self, dbos):
        assert await sync_to_async(durable.sync_schedules)() == []
        assert await schedules(dbos) == {}

    async def test_on_each_job_gets_its_schedule(self, dbos, settings):
        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": SCHEDULE}

        assert await sync_to_async(durable.sync_schedules)() == [
            durable.PRUNE_WORKFLOW,
            durable.SWEEP_WORKFLOW,
        ]
        assert await schedules(dbos) == {
            durable.PRUNE_WORKFLOW: (durable.PRUNE_WORKFLOW, "0 3 * * *"),
            durable.SWEEP_WORKFLOW: (durable.SWEEP_WORKFLOW, "*/10 * * * *"),
        }

    async def test_a_job_taken_out_loses_its_schedule_and_workflow_crons_stay(
        self, dbos, settings
    ):
        from django_ai_sdk.workflows.triggers import FIRE_CRON

        cron = {"schedule_name": "w:t", "workflow_name": FIRE_CRON, "schedule": "5 * * * *"}
        await sync_to_async(dbos.client().apply_schedules)([cron])
        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": SCHEDULE}
        await sync_to_async(durable.sync_schedules)()

        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": {"sweep": "*/5 * * * *"}}
        assert await sync_to_async(durable.sync_schedules)() == [durable.SWEEP_WORKFLOW]
        assert await schedules(dbos) == {
            "w:t": (FIRE_CRON, "5 * * * *"),
            durable.SWEEP_WORKFLOW: (durable.SWEEP_WORKFLOW, "*/5 * * * *"),
        }

        settings.AI_SDK_OVERSIGHT = {}
        assert await sync_to_async(durable.sync_schedules)() == []
        assert list(await schedules(dbos)) == ["w:t"]

    async def test_the_prune_schedule_prunes(self, dbos, settings):
        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": SCHEDULE}
        await sync_to_async(durable.sync_schedules)()
        expired = await a_turn(status="closed", expires_at=timezone.now() - timedelta(days=1))
        kept = await a_turn(status="closed", expires_at=timezone.now() + timedelta(days=1))

        await fired(dbos, durable.PRUNE_WORKFLOW)

        assert not await Turn.objects.filter(pk=expired.pk).aexists()
        assert await Turn.objects.filter(pk=kept.pk).aexists()

    async def test_the_sweep_schedule_sweeps(self, dbos, settings):
        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": SCHEDULE}
        await sync_to_async(durable.sync_schedules)()
        stale = await a_turn(created_at=timezone.now() - timedelta(hours=1))

        await fired(dbos, durable.SWEEP_WORKFLOW)

        assert (await Turn.objects.aget(pk=stale.pk)).status == "interrupted"

    async def test_the_worker_s_launch_applies_them(self, dbos, settings):
        from django_ai_sdk.durable.signals import worker_launched

        settings.AI_SDK_OVERSIGHT = {"SCHEDULE": {"prune": "0 3 * * *"}}
        await sync_to_async(worker_launched.send)(sender=None)

        assert list(await schedules(dbos)) == [durable.PRUNE_WORKFLOW]
