from __future__ import annotations

from typing import TYPE_CHECKING, Any

from django.utils.module_loading import import_string

from django_ai_sdk.adapters.base import Run
from django_ai_sdk.generators import openai_responses_chat
from django_ai_sdk.logger import get_logger
from django_ai_sdk.prompts import prompt
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    from django_ai_sdk.artifacts import ArtifactSchema
    from django_ai_sdk.common import ChatMessage

logger = get_logger(__name__)


EXTRACTION_MODEL_SETTING = "AI_SDK_EXTRACTION_MODEL"
TASK_MODEL_SETTING = "AI_SDK_TASK_MODEL"
TASK_LLM_SETTING = "AI_SDK_TASK_LLM"


def llm_factory() -> Any:
    llm = resolve_setting(TASK_LLM_SETTING)
    return import_string(llm) if llm else openai_responses_chat


def llm_generator() -> Any:
    model = resolve_setting(EXTRACTION_MODEL_SETTING) or resolve_setting(
        "AI_SDK_DEFAULT_MODEL", "gpt-4o-mini"
    )
    return openai_responses_chat(model=model)


def task_runner() -> Run | None:
    model = resolve_setting(TASK_MODEL_SETTING)
    if not model:
        return None
    llm = llm_factory()
    return Run(generator=llm(model=model))


async def extract_artifact(
    messages: list[ChatMessage],
    output_model: type[ArtifactSchema],
) -> ArtifactSchema | None:
    from django_ai_sdk.oversight.turns import run_side_task

    extractor = Run(generator=llm_generator())
    try:
        return await run_side_task(
            extractor,
            messages,
            system_prompt=prompt("""\
                You are a structured data extractor.
                Extract the requested information from the conversation.
                Return only the structured data — no commentary, no preamble.
            """),
            response_format=output_model,
        )
    except Exception as e:
        logger.warning("Artifact extraction failed for %s: %s", output_model.__name__, e)
        return None
