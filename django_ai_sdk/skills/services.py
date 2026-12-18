from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django_ai_sdk.errors import UserError
from django_ai_sdk.skills.conf import SKILLS_APP, get_skill_registry, is_installed

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from django_ai_sdk.agents.models import AgentSettings


async def aget_skill_keys(agent: AgentSettings) -> list[str]:
    """The AI_SDK_SKILLS keys this runtime agent picks; none without the skills app."""
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = (
        await AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).afirst()
    )
    return list(keys or [])


def get_skill_keys(agent: AgentSettings) -> list[str]:
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).first()
    return list(keys or [])


async def aget_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {
        agent_id: list(keys) async for agent_id, keys in rows.values_list("agent_id", "skill_keys")
    }


def get_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {agent_id: list(keys) for agent_id, keys in rows.values_list("agent_id", "skill_keys")}


def check_skill_keys(keys: Sequence[str]) -> None:
    """Raises UserError for keys without the skills app or not in AI_SDK_SKILLS."""
    if not keys:
        return
    if not is_installed():
        raise UserError(f"Skills need {SKILLS_APP!r} in INSTALLED_APPS.")
    skill_registry = get_skill_registry()
    if unknown := [key for key in keys if key not in skill_registry]:
        raise UserError(f"Unknown skills: {', '.join(unknown)}. Pick keys from AI_SDK_SKILLS.")


async def aset_skill_keys(agent: AgentSettings, keys: Sequence[str]) -> None:
    """Stores the keys as they are: check them first with check_skill_keys."""
    if not is_installed():
        return
    from django_ai_sdk.skills.models import AgentSkills

    await AgentSkills.objects.aupdate_or_create(agent=agent, defaults={"skill_keys": list(keys)})


__all__ = [
    "aget_skill_keys",
    "aget_skill_keys_by_agent",
    "aset_skill_keys",
    "check_skill_keys",
    "get_skill_keys",
    "get_skill_keys_by_agent",
]
