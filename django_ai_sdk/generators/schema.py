from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic import BaseModel

SCHEMA_KWARGS: dict[str, str | None] = {
    "OpenAIResponsesChatGenerator": "text_format",
    "OpenAIChatGenerator": "response_format",
    "OllamaChatGenerator": None,
    "AnthropicChatGenerator": None,
    "HuggingFaceAPIChatGenerator": None,
    "TransformersChatGenerator": None,
}

DEFAULT_SCHEMA_KWARG = "response_format"


def schema_kwargs(generator: Any, schema: type[BaseModel]) -> dict[str, Any]:
    """Empty for a generator without a run-time schema kwarg."""
    for cls in type(generator).__mro__:
        if cls.__name__ in SCHEMA_KWARGS:
            kwarg = SCHEMA_KWARGS[cls.__name__]
            return {kwarg: schema} if kwarg else {}
    return {DEFAULT_SCHEMA_KWARG: schema}
