from __future__ import annotations

from typing import TYPE_CHECKING

from django_ai_sdk.logger import get_logger
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    from django_ai_sdk.agents.base import Agent
    from django_ai_sdk.common import ChatMessage

logger = get_logger(__name__)

TITLE_SANITY_LIMIT_DEFAULT = 80


def get_title_sanity_limit() -> int:
    return resolve_setting("AI_SDK_TITLE_SANITY_LIMIT", TITLE_SANITY_LIMIT_DEFAULT)


async def generate_thread_title(
    agent: Agent,
    messages: list[ChatMessage],
    thread_id: str | None = None,
    user: AbstractBaseUser | AnonymousUser | None = None,
) -> str | None:
    # From what was typed and the file names: the title model may not take images,
    # and the hints for the agent (tools, document ids) make it answer with a tool call.
    user_messages = [
        m.model_copy(
            update={
                "attachments": [
                    a.model_copy(update={"data": "", "context": f'[Attached "{a.filename}"]'})
                    for a in m.attachments
                ]
            }
        )
        for m in messages
        if m.role == "user"
    ]
    if not user_messages:
        return None

    from django_ai_sdk.agents.utils import task_runner  # noqa: PLC0415
    from django_ai_sdk.oversight.turns import run_side_task  # noqa: PLC0415

    system_prompt = agent.get_title_generation_prompt()
    try:
        if runner := task_runner():
            title = await run_side_task(
                runner, user_messages, system_prompt=system_prompt, response_format=None
            )
        else:
            title = await run_side_task(
                agent,
                user_messages,
                system_prompt=system_prompt,
                thread_id=thread_id,
                user=user,
                response_format=None,
            )
    except Exception:
        logger.warning("Thread title generation failed", exc_info=True)
        return None

    title = (title or "").strip()
    if not title or len(title) > get_title_sanity_limit():
        logger.warning(
            "Thread title generation produced invalid output (length=%d): %r",
            len(title),
            title[:80],
        )
        return None

    return title
