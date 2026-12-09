from __future__ import annotations

import asyncio
import time

import pytest

from django_ai_sdk.durable import runtime

STEPS = {
    "echo": "tests.durable.steps.EchoStep",
    "turn": "tests.durable.steps.TurnStep",
    "hold": "tests.durable.steps.HoldStep",
    "quick_approval": "tests.durable.steps.QuickApprovalStep",
}


@pytest.fixture
def dbos(tmp_path, settings):
    from tests.durable import steps

    steps.calls.clear()
    steps.release.clear()
    steps.keys.clear()
    from django.db import connection

    settings.AI_SDK_DBOS = {
        **(
            {"SCHEMA": "dbos_test"}
            if connection.vendor == "postgresql"
            else {"DATABASE_URL": f"sqlite:///{tmp_path}/dbos.sqlite3"}
        ),
        "USE_LISTEN_NOTIFY": False,
        "QUEUES": {
            "workflows": {"polling_interval_sec": 0.1},
            "default": {"polling_interval_sec": 0.1},
            "chat": {"polling_interval_sec": 0.1},
        },
    }
    settings.AI_SDK_WORKFLOWS = {"STEPS": STEPS}
    runtime.launch()
    # The Postgres schema outlives a test, unlike the per-test SQLite file.
    client = runtime.client()
    for schedule in client.list_schedules():
        client.delete_schedule(schedule["schedule_name"])
    yield runtime
    runtime.destroy()


async def settled(run_id, *, until=("completed", "failed", "cancelled"), step_waiting="", seconds=20):
    from django_ai_sdk.workflows.models import StepRun, WorkflowRun

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        run = await WorkflowRun.objects.aget(pk=run_id)
        if run.status in until:
            return run
        if step_waiting and await StepRun.objects.filter(
            run=run, step_name=step_waiting, status=StepRun.Status.WAITING
        ).aexists():
            return run
        await asyncio.sleep(0.1)
    raise AssertionError(f"run {run_id} did not settle; it is {run.status}")
