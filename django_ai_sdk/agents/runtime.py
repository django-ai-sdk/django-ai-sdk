from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from django.utils.module_loading import import_string

from django_ai_sdk.adapters.suggestions import DefaultSuggestionGenerator
from django_ai_sdk.agents.base import Agent
from django_ai_sdk.agents.schemas import SUBAGENTS, SubAgent
from django_ai_sdk.common import prompt
from django_ai_sdk.protocols.vercel import VercelProtocolHandler
from django_ai_sdk.skills.conf import get_skill_registry
from django_ai_sdk.skills.definitions import unpack_skills
from django_ai_sdk.skills.services import aget_skill_keys, aget_stored_skills
from django_ai_sdk.storage.db import DbStorageAdapter

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser
    from haystack.skill_stores.types import SkillStore

    from django_ai_sdk.oversight.policy import Policy
    from django_ai_sdk.skills.definitions import Skill

    from .models import AgentSettings


class RuntimeAgent(Agent):
    """Agent whose configuration is loaded from an AgentSettings DB record.

    Constructed on demand by AgentService, not registered in the class registry.
    Each instance reflects the live DB config at construction time.
    """

    _skip_auto_register = True

    protocol = VercelProtocolHandler
    storage_adapter = DbStorageAdapter

    def __init__(self, config: AgentSettings) -> None:
        self._config = config
        self.name = config.name
        self.model = config.model
        self.instructions = prompt(config.system_prompt or "You are a helpful agent.")
        self.integrations = list(config.integrations or [])
        self.memories = list(config.memories or [])
        self.title_generation = config.title_generation
        self.max_history = config.max_history
        self.compaction = config.compaction
        self.max_total_tokens = config.max_total_tokens
        self.remind_within_steps = config.remind_within_steps
        self.backup_answer = config.backup_answer
        self.file_upload = config.file_upload
        self.vision = config.vision
        self.hidden = config.hidden
        self.required_tools = list(config.required_tools or [])
        if config.suggestion_enabled:
            self.suggestion_generator = DefaultSuggestionGenerator

        super().__init__()

    @property
    def is_runtime(self) -> bool:
        return True

    @property
    def config(self) -> AgentSettings:
        return self._config

    @property
    def agent_id(self) -> str:
        return str(self._config.id)

    async def get_oversight(self, **kwargs: Any) -> type[Policy] | Literal[False] | None:
        if name := self._config.oversight_policy:
            from django_ai_sdk.oversight.registry import get_policy_class

            return get_policy_class(name)
        return await super().get_oversight(**kwargs)

    def get_configured_subagents(self) -> list[SubAgent]:
        return SUBAGENTS.validate_python(self._config.subagents or [])

    async def get_agents(
        self, user: AbstractBaseUser | AnonymousUser | None = None
    ) -> list[SubAgent | str | type[Agent] | Agent]:
        return [*await super().get_agents(user), *self.get_configured_subagents()]

    async def get_tools(
        self,
        thread_id: str = "",
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> list[Any]:
        result = await super().get_tools(thread_id=thread_id, user=user)
        from django_ai_sdk.agents.config import get_tool_registry

        tool_registry = get_tool_registry()
        for key in self._config.tools or []:
            path = tool_registry.get(key)
            if not path:
                continue
            tool_fn = import_string(path)
            items = tool_fn(thread_id=thread_id, user=user)
            if isinstance(items, list):
                result.extend(items)
            else:
                result.append(items)
        return result

    async def get_skills(
        self,
        thread_id: str = "",
        user: AbstractBaseUser | AnonymousUser | None = None,
    ) -> list[Skill | SkillStore]:
        """The declared skills, then the AI_SDK_SKILLS entries and stored skills the settings pick."""
        skills = await super().get_skills(thread_id, user)
        skill_registry = get_skill_registry()
        keys = await aget_skill_keys(self._config)
        picked = [import_string(path) for key in keys if (path := skill_registry.get(key))]
        stored = await aget_stored_skills([key for key in keys if key not in skill_registry])
        return [*skills, *unpack_skills(picked), *stored]

    def __repr__(self) -> str:
        return f"<RuntimeAgent id={self.agent_id!r} name={self.name!r}>"
