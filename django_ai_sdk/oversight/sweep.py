from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from django.utils import timezone

from django_ai_sdk.oversight import tasks
from django_ai_sdk.oversight.reflection import REFLECT_ATTEMPTS, claimable_q, mark_reflect_failed

STALE_AFTER = timedelta(minutes=30)
REFLECT_AFTER = timedelta(minutes=10)
SWEEP_LIMIT = 500


@dataclass(frozen=True)
class SweptTurns:
    interrupted: int
    requeued: int


def sweep(
    *,
    stale_after: timedelta = STALE_AFTER,
    reflect_after: timedelta = REFLECT_AFTER,
    limit: int = SWEEP_LIMIT,
    dry_run: bool = False,
) -> SweptTurns:
    """Interrupt turns open past `stale_after`; queue reflection again for lost turns.

    At most `limit` of each, oldest first. `dry_run` only counts them.
    """
    from django_ai_sdk.oversight.models import Turn

    now = timezone.now()

    stale = Turn.objects.filter(status=Turn.Status.OPEN, created_at__lt=now - stale_after)
    keys = list(stale.order_by("created_at").values_list("pk", flat=True)[:limit])
    interrupted = len(keys) if dry_run else stale.filter(pk__in=keys).update(status="interrupted")

    lost = Turn.objects.filter(claimable_q(now, pending_before=now - reflect_after))
    keys = list(lost.order_by("created_at").values_list("pk", flat=True)[:limit])
    if dry_run:
        return SweptTurns(interrupted=interrupted, requeued=len(keys))
    mark_reflect_failed(
        Turn.objects.filter(
            reflect_state=Turn.ReflectState.RUNNING,
            reflect_lease_until__lt=now,
            reflect_attempts__gte=REFLECT_ATTEMPTS,
        )
    )
    return SweptTurns(
        interrupted=interrupted, requeued=sum(tasks.enqueue_reflect(key) for key in keys)
    )
