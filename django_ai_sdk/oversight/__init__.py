# ruff: noqa: F401  (re-exports: ruff cannot read the derived __all__ below)

from __future__ import annotations

import importlib
import inspect
import typing

from django_ai_sdk.oversight.agents import DEFAULT_CHANNEL
from django_ai_sdk.oversight.content import forget_actor, forget_turns
from django_ai_sdk.oversight.judges.base import Judge, register_judge
from django_ai_sdk.oversight.judges.classifier import Classifier, certainty
from django_ai_sdk.oversight.lenses import (
    Choice,
    Entities,
    Flag,
    Lens,
    Score,
)
from django_ai_sdk.oversight.notifiers import (
    LogNotifier,
    Notifier,
    WebhookNotifier,
    send_to_notifiers,
)
from django_ai_sdk.oversight.patterns import (
    DEFAULT_PII_KINDS,
    SECRET_PATTERNS,
    mask_all,
    mask_secrets,
    register_pii_kind,
)
from django_ai_sdk.oversight.policy import Policy, ResolvedPolicy
from django_ai_sdk.oversight.registry import (
    get_policy_class,
    invalidate_policy,
    register_policy,
    register_policy_loader,
    resolve_policy,
    unregister_policy,
)
from django_ai_sdk.oversight.rules import Block, L, Mask, Notify, Queue, RestrictTools, Rule
from django_ai_sdk.oversight.types import (
    Answer,
    Capture,
    Mode,
    Outcome,
    Severity,
    Stage,
    Subject,
    TurnContext,
)

if typing.TYPE_CHECKING:
    from django_ai_sdk.oversight.guard import TurnGuard, current_guard, unguarded
    from django_ai_sdk.oversight.guard.request import TurnRequest
    from django_ai_sdk.oversight.guard.stages import StageResult
    from django_ai_sdk.oversight.judges.local import load_local_classifier
    from django_ai_sdk.oversight.packs.quality import QualityPack
    from django_ai_sdk.oversight.packs.safety import SafetyPack
    from django_ai_sdk.oversight.packs.security import INJECTION_PATTERNS, SecurityPack
    from django_ai_sdk.oversight.plugin import (
        needs_own_turn,
        needs_own_turn_sync,
        run_with_oversight,
        run_with_oversight_sync,
    )
    from django_ai_sdk.oversight.retention import prune
    from django_ai_sdk.oversight.trial import DryRunResult, dry_run
    from django_ai_sdk.oversight.turns import open_turn

# Loaded on first use. guard and plugin need django_ai_sdk.common, which imports this
# package halfway through (receipts -> patterns). The packs register their parts when
# imported. The rest load only for a pruning job, a dry run, a turn opened by hand or a
# local model.
_LAZY = {
    **dict.fromkeys(["TurnGuard", "current_guard", "unguarded"], "guard"),
    "StageResult": "guard.stages",
    "TurnRequest": "guard.request",
    "load_local_classifier": "judges.local",
    "QualityPack": "packs.quality",
    "SafetyPack": "packs.safety",
    **dict.fromkeys(["INJECTION_PATTERNS", "SecurityPack"], "packs.security"),
    **dict.fromkeys(
        [
            "needs_own_turn",
            "needs_own_turn_sync",
            "run_with_oversight",
            "run_with_oversight_sync",
        ],
        "plugin",
    ),
    "prune": "retention",
    **dict.fromkeys(["DryRunResult", "dry_run"], "trial"),
    "open_turn": "turns",
}


def __getattr__(name: str) -> typing.Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})


__all__ = sorted(
    {
        name
        for name, value in globals().items()
        if not name.startswith("_") and name != "annotations" and not inspect.ismodule(value)
    }
    | _LAZY.keys()
)
