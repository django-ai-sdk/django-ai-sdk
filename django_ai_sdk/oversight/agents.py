from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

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
    from django_ai_sdk.oversight.plugin.request import TurnRequest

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
        if oversight is None:
            value, where = await _declared_value(agent, channel=channel, user=user)
        else:
            value, where = oversight, "oversight="
        name = named_policy(value, where)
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


async def declared_policy(
    agent: Agent, *, channel: str | None = None, user: Any = None
) -> tuple[str, str]:
    return _policy_name_and_reason(*await _declared_value(agent, channel=channel, user=user))


async def _declared_value(agent: Any, *, channel: str | None, user: Any) -> tuple[Any, str]:
    # get_oversight() may look up an authored policy, which a loader registers.
    await run_policy_loaders()
    getter = getattr(agent, "get_oversight", None)
    if not callable(getter):
        return getattr(agent, "oversight", None), "Agent.oversight"
    chosen = getter(channel=turn_channel(channel), user=user)
    if inspect.isawaitable(chosen):
        chosen = await chosen
    return chosen, "get_oversight()"


def named_policy(value: Any, where: str) -> str:
    """The policy name `value` declares. Raises when it is no policy or an unregistered one."""
    name = _policy_name_and_reason(value, where)[0]
    if isinstance(value, type):
        registered_name(value)
    return name


def attribute_policy(agent: Any) -> tuple[str, str]:
    return _policy_name_and_reason(getattr(agent, "oversight", None), "Agent.oversight")


def overrides_get_oversight(agent: Any) -> bool:
    from django_ai_sdk.agents.base import Agent

    return "get_oversight" in getattr(agent, "__dict__", {}) or (
        getattr(type(agent), "get_oversight", Agent.get_oversight) is not Agent.get_oversight
    )


def _policy_name_and_reason(chosen: Any, where: str) -> tuple[str, str]:
    if chosen is False:
        return "", "off"
    if chosen is None:
        return str(setting("DEFAULT_POLICY") or ""), "default"
    refuse_policy_name(chosen, where)
    if not (isinstance(chosen, type) and issubclass(chosen, Policy)):
        raise TypeError(f"{where} takes a Policy subclass, False or None, not {chosen!r}.")
    return chosen.name, "agent"


def refuse_policy_name(value: Any, where: str) -> None:
    """Python names a policy by its class; a name stays for stored agents, JSON and settings."""
    if isinstance(value, str):
        raise TypeError(
            f"{where} takes a Policy subclass, False or None, not the string {value!r}"
            + ("; use False to turn oversight off." if value == "" else ".")
        )


def validate_oversight(cls: type) -> None:
    value = cls.__dict__.get("oversight")
    refuse_policy_name(value, f"{cls.__qualname__}.oversight")
    if value is None or value is False:
        return
    if isinstance(value, type) and issubclass(value, Policy):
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
