from __future__ import annotations

from typing import Any

from django_ai_sdk.oversight import Notify, Block, L, Lens, Policy, Rule

AUTHOR = "django_ai_sdk_oversight_authoring.change_authoredpolicy"
VIEW = "django_ai_sdk_oversight_authoring.view_authoredpolicy"


class Base(Policy):
    name = "au-base"
    lenses = [Lens.pattern(name="mentions_x", keywords=["xylophone"])]
    rules = [
        Rule("block_x", when=L("mentions_x").is_true, then=Block("No x."), mode="enforce")
    ]


class Metadata(Policy):
    name = "au-metadata"
    extends = ["au-base"]
    capture = "metadata"


class ShortLived(Policy):
    name = "au-short"
    extends = ["au-base"]
    retention = {"content": 30}  # noqa: RUF012


class OffX(Policy):
    name = "au-off-x"
    lenses = [Lens.pattern(name="never", stages=["gate"], keywords=["zzzq"])]
    rules = [Rule("block_x", when=L("never").is_true, then=Notify(to=[]), mode="off")]


class LiveWithhold(Policy):
    name = "au-live"
    stream_mode = "live"
    lenses = [
        Lens.pattern(
            name="leak", keywords=["topsecret"], subject="answer", stages=["finish"]
        )
    ]
    rules = [Rule("no_leak", when=L("leak").is_true, then=Block("No."), mode="enforce")]


AUTHORING_POLICIES = [Base, Metadata, ShortLived, OffX, LiveWithhold]


def refunds(**changes: Any) -> dict[str, Any]:
    definition: dict[str, Any] = {
        "label": "Refunds",
        "extends": ["au-base"],
        "lenses": [
            {"preset": "pattern", "name": "refund", "stages": ["gate"], "keywords": ["refund"]}
        ],
        "rules": [
            {
                "name": "no_refunds",
                "when": {"lens": "refund", "op": "is_true"},
                "then": [{"kind": "block", "message": "Refunds go through support."}],
                "mode": "enforce",
            }
        ],
    }
    definition.update(changes)
    return definition
