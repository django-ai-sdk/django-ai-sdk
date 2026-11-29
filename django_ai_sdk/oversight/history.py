from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.agents import choose_turn_policy
from django_ai_sdk.oversight.guard.masking import gate_masking_lenses

if TYPE_CHECKING:
    from django_ai_sdk.common import ChatMessage
    from django_ai_sdk.oversight.plugin.request import TurnRequest
    from django_ai_sdk.oversight.policy import ResolvedPolicy
    from django_ai_sdk.storage.base import BaseStorageAdapter

logger = get_logger(__name__)


async def history_for(
    storage: BaseStorageAdapter | None,
    messages: list[ChatMessage],
    request: TurnRequest,
) -> tuple[list[ChatMessage], bool]:
    """The messages the turn of `request` sends, and whether the stored thread vouches for
    the history. Only a stored thread needs the policy, so only then is it chosen.
    """
    if storage is None:
        return messages, False
    policy = (await choose_turn_policy(request)).policy
    if takes_stored_history(policy):
        return await stored_history(storage, messages), True
    if await _as_stored(storage, messages):
        return messages, True
    return messages, False


def takes_stored_history(policy: ResolvedPolicy | None) -> bool:
    return policy is not None and bool(gate_masking_lenses(policy))


async def stored_history(
    storage_adapter: BaseStorageAdapter, messages: list[ChatMessage]
) -> list[ChatMessage]:
    earlier, newest = _split_question(messages)
    kept = await _stored_for(storage_adapter, earlier)
    return [*kept, newest] if newest is not None else kept


async def thread_storage(agent: Any, thread_id: str | None) -> BaseStorageAdapter | None:
    get_storage = getattr(agent, "get_storage_adapter", None)
    if not thread_id or get_storage is None:
        return None
    try:
        storage = await get_storage(thread_id)
        if storage is not None and await type(storage).get_thread(thread_id):
            return storage
    except Exception:
        logger.opt(exception=True).debug("No stored thread {}", thread_id)
    return None


async def _as_stored(storage_adapter: BaseStorageAdapter, messages: list[ChatMessage]) -> bool:
    earlier, _ = _split_question(messages)
    if not earlier:
        return True
    kept = await _stored_for(storage_adapter, earlier)
    return len(kept) == len(earlier) and all(
        k.role == m.role and (k.content or "") == (m.content or "")
        for k, m in zip(kept, earlier, strict=True)
    )


def _split_question(
    messages: list[ChatMessage],
) -> tuple[list[ChatMessage], ChatMessage | None]:
    if messages and messages[-1].role == "user":
        return messages[:-1], messages[-1]
    return list(messages), None


async def _stored_for(
    storage_adapter: BaseStorageAdapter, earlier: list[ChatMessage]
) -> list[ChatMessage]:
    if not earlier:
        return []
    stored = [m for m in await storage_adapter.get_messages() if m.role in ("user", "assistant")]
    by_id = {m.id: m for m in stored if m.id}
    if all(m.id and m.id in by_id for m in earlier):
        return [by_id[m.id] for m in earlier]
    return stored[: len(earlier)]
