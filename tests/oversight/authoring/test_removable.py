from __future__ import annotations

import pytest

from tests.removable import run_without

SCRIPT = """
import sys

from django.db import connection

from django_ai_sdk.oversight import Block, L, Lens, Policy, Rule, register_policy
from django_ai_sdk.oversight import registry as resolve
from django_ai_sdk.oversight.models import Turn
from django_ai_sdk.oversight.types import Stage
from tests.removable import ask


class Watch(Policy):
    name = "watch"
    lenses = [Lens.pattern(name="x", stages=[Stage.GATE], patterns=[r"xylophone"])]
    rules = [Rule("block_x", when=L("x").is_true, then=Block("No x."), mode="enforce")]


register_policy(Watch)

assert not resolve._loaders, resolve._loaders
answer = ask("Hello", "Fine.", policy=Watch)
assert answer == "Fine.", answer
assert Turn.objects.count() == 1
assert "django_ai_sdk_oversight_authored_policies" not in connection.introspection.table_names()
authoring = [m for m in sys.modules if m.startswith("django_ai_sdk.oversight.authoring")]
assert not authoring, authoring
"""


def test_the_app_adds_its_loader_on_start():
    from django_ai_sdk.oversight import registry as resolve
    from django_ai_sdk.oversight.authoring.loader import aload_authored_policies

    assert aload_authored_policies in resolve._loaders


def test_everything_else_runs_without_the_app(tmp_path):
    run_without(tmp_path, ["django_ai_sdk.oversight.authoring"], SCRIPT)


def test_the_app_refuses_to_start_without_oversight(monkeypatch):
    from django.apps import apps
    from django.core.exceptions import ImproperlyConfigured

    monkeypatch.setattr(apps, "is_installed", lambda name: name != "django_ai_sdk.oversight")
    with pytest.raises(ImproperlyConfigured) as raised:
        apps.get_app_config("django_ai_sdk_oversight_authoring").ready()
    assert str(raised.value) == (
        "django_ai_sdk.oversight.authoring needs django_ai_sdk.oversight in INSTALLED_APPS"
    )
