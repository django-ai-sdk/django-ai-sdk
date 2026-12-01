from __future__ import annotations

from unittest.mock import patch

import pytest

from django_ai_sdk.oversight.registry import find_policy_class, register_policy
from django_ai_sdk.oversight.registry import invalidate_policy
from tests.oversight.helpers import TEST_POLICIES


@pytest.fixture(autouse=True)
def test_policies():
    for policy in TEST_POLICIES:
        if find_policy_class(policy.name) is not policy:
            register_policy(policy)


@pytest.fixture(autouse=True)
def _fresh_resolutions():
    invalidate_policy()
    yield
    invalidate_policy()


@pytest.fixture(autouse=True)
def _own_judge_names():
    from django_ai_sdk.oversight.judges import base

    with patch.dict(base._registered):
        yield


@pytest.fixture
def no_reflect_queue():
    with patch("django_ai_sdk.oversight.tasks.enqueue_reflect"):
        yield


@pytest.fixture
def registry_snapshot():
    from django_ai_sdk.oversight import registry

    saved = (dict(registry._registry), dict(registry._invalid), dict(registry._duplicates))
    yield registry
    registry._registry.clear()
    registry._registry.update(saved[0])
    registry._invalid.clear()
    registry._invalid.update(saved[1])
    registry._duplicates.clear()
    registry._duplicates.update(saved[2])
