from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from haystack.tools import SkillToolset

from django_ai_sdk.skills.stores import AgentSkillStore

if TYPE_CHECKING:
    from collections.abc import Sequence

    from haystack.skill_stores.types import SkillStore

    from django_ai_sdk.skills.definitions import Skill


async def build_skill_tools(sources: Sequence[Skill | SkillStore]) -> list[Any]:
    """`load_skill` and `read_skill_file` over these skills, as plain tools for one turn."""
    toolset = SkillToolset(AgentSkillStore(sources))
    await asyncio.to_thread(toolset.warm_up)
    return list(toolset)


__all__ = ["build_skill_tools"]
