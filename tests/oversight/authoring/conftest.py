from __future__ import annotations

import pytest

from django_ai_sdk.oversight.authoring.loader import LoadedPolicies, loaded_policies
from django_ai_sdk.oversight.registry import register_policy
from tests.oversight.authoring.helpers import AUTHORING_POLICIES


@pytest.fixture(autouse=True)
def authoring_policies(registry_snapshot):
    for policy in AUTHORING_POLICIES:
        register_policy(policy)


@pytest.fixture(autouse=True)
def fresh_loader():
    vars(loaded_policies).update(vars(LoadedPolicies()))
    yield loaded_policies
    vars(loaded_policies).update(vars(LoadedPolicies()))
