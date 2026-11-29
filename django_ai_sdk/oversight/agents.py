from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.conf import is_enabled, setting
from django_ai_sdk.oversight.policy import Policy, ResolvedPolicy
from django_ai_sdk.oversight.registry import get_resolved_policy, policy_name

if TYPE_CHECKING:
    from django_ai_sdk.agents.base import Agent

logger = get_logger(__name__)

FINGERPRINT_CHARS = 16
DEFAULT_CHANNEL = "default"


def agent_key(agent: Agent) -> str:
    return str(getattr(agent, "agent_id", "") or "")


def turn_channel(channel: str | None) -> str:
    return DEFAULT_CHANNEL if channel is None else channel


@dataclass(frozen=True)
class ChosenPolicy:
    """The policy of one turn, chosen once. Without a `name` the turn opens none; with an
    `error` it blocks every stage, or under FAIL_MODE "open" runs unguarded.
    """

    name: str = ""
    policy: ResolvedPolicy | None = None
    error: str = ""


async def choose_policy(
    agent: Any,
    *,
    channel: str | None = None,
    user: Any = None,
    oversight: type[Policy] | str | Literal[False] | None = None,
) -> ChosenPolicy:
    """`oversight` overrides the agent's policy; False or "" chooses none."""
    if oversight in (False, "") or not is_enabled():
        return ChosenPolicy()
    try:
        name = policy_name(oversight) if oversight else ""
        if not name:
            name = (await declared_policy(agent, channel=channel, user=user))[0]
    except Exception:
        logger.exception("Oversight could not choose a policy for {!r}", agent_key(agent))
        return ChosenPolicy(error="policy could not be chosen")
    if not name:
        return ChosenPolicy()
    try:
        resolved = await get_resolved_policy(name)
    except Exception:
        logger.exception("Oversight policy {!r} could not be loaded", name)
        resolved = None
    if resolved is None:
        return ChosenPolicy(name=name, error="policy could not be loaded")
    return ChosenPolicy(name=name, policy=resolved)


async def declared_policy(
    agent: Agent, *, channel: str | None = None, user: Any = None
) -> tuple[str, str]:
    getter = getattr(agent, "get_oversight", None)
    if callable(getter):
        chosen = getter(channel=turn_channel(channel), user=user)
        if inspect.isawaitable(chosen):
            chosen = await chosen
    else:
        chosen = getattr(agent, "oversight", None)
    return _policy_name_and_reason(chosen)


def attribute_policy(agent: Any) -> tuple[str, str]:
    return _policy_name_and_reason(getattr(agent, "oversight", None))


def overrides_get_oversight(agent: Any) -> bool:
    from django_ai_sdk.agents.base import Agent

    return "get_oversight" in getattr(agent, "__dict__", {}) or (
        getattr(type(agent), "get_oversight", Agent.get_oversight) is not Agent.get_oversight
    )


def _policy_name_and_reason(chosen: Any) -> tuple[str, str]:
    if chosen is False:
        return "", "off"
    if chosen is None:
        return str(setting("DEFAULT_POLICY") or ""), "default"
    if chosen == "":
        raise TypeError('get_oversight() returned ""; return None for the default, or False')
    return policy_name(chosen), "agent"


def validate_oversight(cls: type) -> None:
    value = cls.__dict__.get("oversight")
    if value is None or value is False or (isinstance(value, str) and value):
        return
    if isinstance(value, type):
        if issubclass(value, Policy):
            policy_name(value)
            return
    raise ImproperlyConfigured(
        f"{cls.__qualname__}.oversight must be a Policy subclass, a policy's name, False "
        f"or None, not {value!r}."
    )


def fingerprint(agent: Agent) -> str:
    parts: list[str] = []
    for getter in ("get_model", "get_system_prompt"):
        fn = getattr(agent, getter, None)
        try:
            parts.append(str(fn() if callable(fn) else ""))
        except Exception:
            parts.append("")
    tools = getattr(type(agent), "tools", []) or []
    parts.append(",".join(sorted(getattr(t, "__name__", str(t)) for t in tools)))
    parts.append(",".join(sorted(getattr(agent, "integrations", []) or [])))
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:FINGERPRINT_CHARS]
