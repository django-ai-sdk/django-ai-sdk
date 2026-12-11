from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.utils.module_loading import import_string

from django_ai_sdk.adapters.suggestions import DefaultSuggestionGenerator
from django_ai_sdk.agents.base import Agent
from django_ai_sdk.agents.subagent_spec import SubAgent, SubAgentConfig, as_subagent
from django_ai_sdk.common import prompt
from django_ai_sdk.protocols.vercel import VercelProtocolHandler
from django_ai_sdk.storage.db import DbStorageAdapter

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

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
        self.file_upload = config.file_upload
        self.vision = config.vision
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

    def get_configured_subagents(self) -> list[SubAgent]:
        """The subagents stored on this agent's row; a plain id string reads as one."""
        return [
            as_subagent(SubAgentConfig.model_validate(entry))
            for entry in self._config.subagents or []
        ]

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

    def __repr__(self) -> str:
        return f"<RuntimeAgent id={self.agent_id!r} name={self.name!r}>"
