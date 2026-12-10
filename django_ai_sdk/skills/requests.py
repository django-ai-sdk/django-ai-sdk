from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING

from haystack.components.agents.state import replace_values
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.tools.errors import ToolInvocationError

from django_ai_sdk.logger import get_logger
from django_ai_sdk.skills.definitions import NAME_PATTERN

if TYPE_CHECKING:
    from haystack.components.agents.state import State

logger = get_logger(__name__)

SKILL_REQUEST = re.compile(rf"/({NAME_PATTERN.pattern})(?=\s|$)")


class LoadRequestedSkillHook:
    """A user message that starts with /name loads that skill before the model answers.

    The load_skill call and its result go before the message. The reply stores them like a
    load the model made, so later turns keep the skill. It costs no tool call. An unknown
    /name passes through untouched.
    """

    allowed_hook_points = ["before_run"]

    def run(self, state: State) -> None:
        messages = state.data.get("messages") or []
        if not messages or not messages[-1].is_from("user"):
            return
        requested = SKILL_REQUEST.match((messages[-1].text or "").lstrip())
        load_skill = next(
            (tool for tool in state.data.get("tools") or [] if tool.name == "load_skill"), None
        )
        if requested is None or load_skill is None:
            return
        name = requested.group(1)
        try:
            instructions = load_skill.invoke(name=name)
        except ToolInvocationError:
            return
        call = ToolCall(
            tool_name="load_skill", arguments={"name": name}, id=f"skill-{uuid.uuid4().hex}"
        )
        loaded = [
            ChatMessage.from_assistant(tool_calls=[call]),
            ChatMessage.from_tool(tool_result=str(instructions), origin=call),
        ]
        logger.info("Loaded skill %r for /%s", name, name)
        state.set(
            "messages", [*messages[:-1], *loaded, messages[-1]], handler_override=replace_values
        )


__all__ = ["LoadRequestedSkillHook"]
