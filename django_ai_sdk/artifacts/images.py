from __future__ import annotations

import asyncio
import io
import uuid
from base64 import b64decode
from collections import OrderedDict
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from django.utils import timezone
from haystack.components.generators.openai_image_generator import OpenAIImageGenerator
from haystack.tools import Tool
from haystack.utils import Secret
from openai import OpenAIError

from django_ai_sdk.artifacts.models import ArtifactFile
from django_ai_sdk.artifacts.schemas import ImageArtifact
from django_ai_sdk.artifacts.tool_artifacts import ArtifactFileContent, BuiltArtifact, ToolArtifact
from django_ai_sdk.utils import is_signed_in, resolve_setting

if TYPE_CHECKING:
    from django.contrib.auth.base_user import AbstractBaseUser
    from django.contrib.auth.models import AnonymousUser

    User = AbstractBaseUser | AnonymousUser | None

DEFAULTS: dict[str, Any] = {
    "SIZES": {"square": "1024x1024", "portrait": "1024x1536", "landscape": "1536x1024"},
    "DAILY_LIMIT": 20,
    "QUALITY": "auto",
    "TIMEOUT": 60,
    "PENDING_LIMIT": 16,
}
GENERATE_IMAGE_TOOL_NAME = "generate_image"
IMAGE_SHOWN_NOTE = (
    "The image is already shown to the user. Do not add it again as Markdown, a link or its "
    "file name, and do not describe it at length."
)

pending_images: OrderedDict[str, BuiltArtifact] = OrderedDict()


def get_image_options() -> dict[str, Any]:
    return {**DEFAULTS, **(resolve_setting("AI_SDK_IMAGES", None) or {})}


def create_image_generator() -> OpenAIImageGenerator:
    options = get_image_options()
    key = resolve_setting("AI_SDK_IMAGE_API_KEY", None)
    return OpenAIImageGenerator(
        model=resolve_setting("AI_SDK_IMAGE_MODEL"),
        quality=options["QUALITY"],
        timeout=options["TIMEOUT"],
        api_base_url=resolve_setting("AI_SDK_IMAGE_API_URL") or resolve_setting("OPENAI_API_URL"),
        api_key=Secret.from_token(key) if key else Secret.from_env_var("OPENAI_API_KEY"),
    )


async def has_reached_daily_limit(user: User) -> bool:
    since = timezone.now() - timedelta(days=1)
    made = ArtifactFile.objects.filter(
        artifact__schema_name=ImageArtifact.__name__,
        artifact__created_by=user,
        created_at__gte=since,
    )
    return await made.acount() >= get_image_options()["DAILY_LIMIT"]


def to_webp(source: bytes) -> tuple[bytes, int, int]:
    from PIL import Image

    buffer = io.BytesIO()
    with Image.open(io.BytesIO(source)) as image:
        image.save(buffer, "WEBP")
        return buffer.getvalue(), image.width, image.height


async def make_image(prompt: str, size: str) -> tuple[bytes, int, int]:
    sizes = get_image_options()["SIZES"]
    generator = create_image_generator()
    try:
        result = await generator.run_async(
            prompt=prompt, size=cast("Any", sizes.get(size) or next(iter(sizes.values())))
        )
    finally:
        await generator.close_async()
    return await asyncio.to_thread(to_webp, b64decode(result["images"][0], validate=True))


def build_image_artifact(
    file_id: uuid.UUID, prompt: str, content: bytes, width: int, height: int
) -> BuiltArtifact:
    image_file = ArtifactFileContent(
        file_name=f"{file_id}.webp", content=content, content_type="image/webp", id=file_id
    )
    image_data = {
        "fileId": str(file_id),
        "alt": prompt[:300],
        "mimeType": "image/webp",
        "width": width,
        "height": height,
    }
    return BuiltArtifact(image_data, files=(image_file,))


def add_pending_image(key: str, built: BuiltArtifact) -> None:
    pending_images[key] = built
    while len(pending_images) > get_image_options()["PENDING_LIMIT"]:
        pending_images.popitem(last=False)


async def generate_image(prompt: str, size: str = "", *, user: User) -> dict[str, Any]:
    if await has_reached_daily_limit(user):
        limit = get_image_options()["DAILY_LIMIT"]
        return {"error": f"The limit of {limit} images a day is reached. Try again tomorrow."}
    try:
        content, width, height = await make_image(prompt, size)
    except (OpenAIError, OSError, ValueError, IndexError) as error:
        return {"error": f"The image could not be made: {error}"}
    file_id = uuid.uuid4()
    add_pending_image(str(file_id), build_image_artifact(file_id, prompt, content, width, height))
    return {"image": str(file_id), "note": IMAGE_SHOWN_NOTE}


def build_image(arguments: dict[str, Any], result: Any, thread_id: str) -> BuiltArtifact | None:
    if not isinstance(result, dict):
        return None
    return pending_images.pop(str(result.get("image")), None)


IMAGE_ARTIFACT = ToolArtifact(ImageArtifact, build_image)


def generate_image_tool(*, user: User = None, **kwargs: Any) -> list[Tool]:
    if not (resolve_setting("AI_SDK_IMAGE_MODEL") and is_signed_in(user)):
        return []
    sizes = list(get_image_options()["SIZES"])
    return [
        Tool(
            name=GENERATE_IMAGE_TOOL_NAME,
            description=(
                "Make one image from a text description and show it in the chat. Describe the "
                "subject, style and setting in the prompt."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "What the image should show."},
                    "size": {
                        "type": "string",
                        "enum": sizes,
                        "description": f"The shape of the image. {sizes[0]} when not asked.",
                    },
                },
                "required": ["prompt"],
            },
            async_function=partial(generate_image, user=user),
        )
    ]
