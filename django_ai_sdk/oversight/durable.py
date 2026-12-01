from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from dbos import DBOS

from django_ai_sdk.durable import runtime
from django_ai_sdk.oversight.conf import dbos_schedule

if TYPE_CHECKING:
    from collections.abc import Callable

    from dbos import ClientScheduleInput

PRUNE_WORKFLOW = "ai_sdk.oversight_prune"
SWEEP_WORKFLOW = "ai_sdk.oversight_sweep"
WORKFLOW_BY_JOB = {"prune": PRUNE_WORKFLOW, "sweep": SWEEP_WORKFLOW}


async def _run_step(name: str, job: Callable[[], Any]) -> Any:
    async def in_fresh_connections() -> Any:
        async with runtime.fresh_connections():
            return await sync_to_async(job)()

    return await DBOS.run_step_async({"name": name}, in_fresh_connections)


def _pruned() -> dict[str, int]:
    from django_ai_sdk.oversight.retention import prune

    return prune()


def _swept() -> dict[str, int]:
    from django_ai_sdk.oversight.sweep import sweep

    return asdict(sweep())


@DBOS.workflow(name=PRUNE_WORKFLOW)
async def run_prune(scheduled_at: Any, context: Any) -> dict[str, int]:
    return await _run_step("prune", _pruned)


@DBOS.workflow(name=SWEEP_WORKFLOW)
async def run_sweep(scheduled_at: Any, context: Any) -> dict[str, int]:
    return await _run_step("sweep", _swept)


def oversight_schedules() -> dict[str, ClientScheduleInput]:
    return {
        WORKFLOW_BY_JOB[job]: {
            "schedule_name": WORKFLOW_BY_JOB[job],
            "workflow_name": WORKFLOW_BY_JOB[job],
            "schedule": cron,
        }
        for job, cron in dbos_schedule().items()
    }


def sync_schedules() -> list[str]:
    """Apply AI_SDK_OVERSIGHT["SCHEDULE"] on DBOS and delete the jobs it no longer names."""
    wanted = oversight_schedules()
    dbos = runtime.client()
    if wanted:
        dbos.apply_schedules(list(wanted.values()))
    for existing in dbos.list_schedules():
        name = existing["schedule_name"]
        if existing["workflow_name"] in WORKFLOW_BY_JOB.values() and name not in wanted:
            dbos.delete_schedule(name)
    return sorted(wanted)


__all__ = ["PRUNE_WORKFLOW", "SWEEP_WORKFLOW", "oversight_schedules", "sync_schedules"]
