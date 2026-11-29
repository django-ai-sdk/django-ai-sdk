from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeGuard

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.conf import is_enabled, setting
from django_ai_sdk.oversight.policy import Policy, ResolvedPolicy
from django_ai_sdk.oversight.registry import (
    get_resolved_policy,
    registered_name,
    run_policy_loaders,
)

if TYPE_CHECKING:
    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.oversight.guard.request import TurnRequest

logger = get_logger(__name__)

FINGERPRINT_CHARS = 16
DEFAULT_CHANNEL = "default"
UNNAMED_AGENT = SimpleNamespace(name="Haystack agent", oversight=None)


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
    oversight: type[Policy] | Literal[False] | None = None,
) -> ChosenPolicy:
    """`oversight` overrides the agent's policy; False chooses none. A name raises TypeError."""
    refuse_policy_name(oversight, "oversight=")
    if oversight is False or not is_enabled():
        return ChosenPolicy()
    try:
        chosen = oversight
        if chosen is None:
            chosen = await declared_oversight(agent, channel=channel, user=user)
        name = registered_policy_name(chosen)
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


def policy_agent(turn: TurnRequest) -> Any:
    # The guard imports this module, so it is imported where it is used.
    from django_ai_sdk.oversight.guard import current_guard

    if turn.agent is None and current_guard() is None:
        return UNNAMED_AGENT
    return turn.agent


async def choose_turn_policy(turn: TurnRequest) -> ChosenPolicy:
    """Choose the turn's policy once; the turn the run opens keeps this choice."""
    if turn.chosen_policy is None:
        turn.chosen_policy = await choose_policy(
            policy_agent(turn), channel=turn.channel, user=turn.user, oversight=turn.oversight
        )
    return turn.chosen_policy


async def declared_policy(agent: Any, *, channel: str | None = None, user: Any = None) -> str:
    """The name of the policy the agent declares for a turn: none when it turns oversight off,
    DEFAULT_POLICY when it leaves the choice. Raises TypeError for a value that is no policy.
    """
    return policy_name(await declared_oversight(agent, channel=channel, user=user))


async def declared_oversight(agent: Any, *, channel: str | None, user: Any) -> object:
    """What the agent's get_oversight() returns, or its `oversight` attribute without one."""
    # get_oversight() may look up an authored policy, which a loader registers.
    await run_policy_loaders()
    getter = getattr(agent, "get_oversight", None)
    if not callable(getter):
        return getattr(agent, "oversight", None)
    chosen = getter(channel=turn_channel(channel), user=user)
    if inspect.isawaitable(chosen):
        chosen = await chosen
    return chosen


def is_policy_class(value: object) -> TypeGuard[type[Policy]]:
    return isinstance(value, type) and issubclass(value, Policy)


def policy_name(oversight: object) -> str:
    """The policy name an oversight value chooses: none for False, DEFAULT_POLICY for None.
    Raises TypeError for anything but a Policy subclass, False or None.
    """
    if oversight is False:
        return ""
    if oversight is None:
        return str(setting("DEFAULT_POLICY") or "")
    refuse_policy_name(oversight, "oversight")
    if not is_policy_class(oversight):
        raise TypeError(f"oversight takes a Policy subclass, False or None, not {oversight!r}.")
    return oversight.name


def registered_policy_name(oversight: object) -> str:
    """`policy_name`, and raises LookupError for a Policy subclass no app registered."""
    if is_policy_class(oversight):
        return registered_name(oversight)
    return policy_name(oversight)


class AttributePolicy(NamedTuple):
    """The policy an agent's `oversight` attribute chooses, and whether the agent declares it
    itself ("agent"), leaves it to DEFAULT_POLICY ("default") or turns it off ("off").
    """

    name: str
    source: Literal["off", "default", "agent"]


def attribute_policy(agent: Any) -> AttributePolicy:
    oversight = getattr(agent, "oversight", None)
    name = policy_name(oversight)
    if oversight is False:
        return AttributePolicy(name, "off")
    return AttributePolicy(name, "default" if oversight is None else "agent")


def overrides_get_oversight(agent: Any) -> bool:
    from django_ai_sdk.agents.base import Agent

    return "get_oversight" in getattr(agent, "__dict__", {}) or (
        getattr(type(agent), "get_oversight", Agent.get_oversight) is not Agent.get_oversight
    )


def refuse_policy_name(value: object, argument: str) -> None:
    """Python names a policy by its class; a name stays for stored agents, JSON and settings."""
    if isinstance(value, str):
        raise TypeError(
            f"{argument} takes a Policy subclass, False or None, not the string {value!r}"
            + ("; use False to turn oversight off." if value == "" else ".")
        )


def validate_oversight(cls: type) -> None:
    value = cls.__dict__.get("oversight")
    refuse_policy_name(value, f"{cls.__qualname__}.oversight")
    if value is None or value is False or is_policy_class(value):
        return
    raise ImproperlyConfigured(
        f"{cls.__qualname__}.oversight must be a Policy subclass, False or None, not {value!r}."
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
