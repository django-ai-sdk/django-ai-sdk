from __future__ import annotations

import io
from base64 import b64encode
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APITimeoutError
from PIL import Image

from django_ai_sdk.artifacts import images

pytestmark = pytest.mark.django_db(transaction=True)


def png(width: int = 32, height: int = 48) -> str:
    out = io.BytesIO()
    Image.new("RGB", (width, height), "green").save(out, "PNG")
    return b64encode(out.getvalue()).decode()


@pytest.fixture(autouse=True)
def tmp_media(tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)


@pytest.fixture
def user(django_user_model):
    return django_user_model.objects.create(email="me@example.com")


@pytest.fixture
def images_on(settings):
    settings.AI_SDK_IMAGE_MODEL = "gpt-image-2"
    settings.AI_SDK_IMAGES = {"DAILY_LIMIT": 2}


@pytest.fixture
def generator(monkeypatch):
    made = AsyncMock()
    made.run_async.return_value = {"images": [png()], "revised_prompt": ""}
    monkeypatch.setattr(images, "create_image_generator", lambda: made)
    return made


async def make_image(user, thread_id, **arguments):
    from django_ai_sdk.artifacts.tool_artifacts import build_artifact

    [tool] = images.generate_image_tool(user=user)
    result = await tool.async_function(**{"prompt": "A sprout in a pot", **arguments})
    return result, await build_artifact(images.IMAGE_ARTIFACT, arguments, result, thread_id, user)


async def new_thread(user):
    from django_ai_sdk.conversation.models import Thread

    return str((await Thread.objects.acreate(user=user)).id)


@pytest.mark.parametrize("value", [None, ""])
def test_the_tool_is_off_without_a_model(settings, user, value):
    settings.AI_SDK_IMAGE_MODEL = value

    assert images.generate_image_tool(user=user) == []


@pytest.mark.usefixtures("images_on")
def test_the_tool_needs_a_signed_in_user():
    from django.contrib.auth.models import AnonymousUser

    assert images.generate_image_tool(user=None) == []
    assert images.generate_image_tool(user=AnonymousUser()) == []


@pytest.mark.usefixtures("images_on")
def test_the_tool_offers_the_configured_sizes(user):
    [tool] = images.generate_image_tool(user=user)

    assert tool.name == "generate_image"
    assert tool.parameters["properties"]["size"]["enum"] == ["square", "portrait", "landscape"]


@pytest.mark.usefixtures("images_on")
async def test_a_made_image_is_stored_as_an_image_artifact_with_a_webp_file(user, generator):
    from django_ai_sdk.artifacts.models import Artifact, ArtifactFile

    thread_id = await new_thread(user)

    result, (data, payload) = await make_image(user, thread_id, size="portrait")

    generator.run_async.assert_awaited_once_with(prompt="A sprout in a pot", size="1024x1536")
    generator.close_async.assert_awaited_once()
    assert result["image"] == data["fileId"]
    assert "base64" not in result and "Do not add it again" in result["note"]
    artifact = await Artifact.objects.aget(id=payload["artifact_id"])
    assert (artifact.schema_name, artifact.created_by_id) == ("ImageArtifact", user.id)
    assert artifact.data["fileId"] == data["fileId"]
    file = await ArtifactFile.objects.aget(id=data["fileId"], artifact=artifact)
    assert file.content_type == "image/webp"
    with file.file.open("rb") as stored:
        image = Image.open(io.BytesIO(stored.read()))
        assert (image.format, image.size) == ("WEBP", (32, 48))
    assert (data["width"], data["height"], data["alt"]) == (32, 48, "A sprout in a pot")
    assert images.pending_images == {}


@pytest.mark.usefixtures("images_on")
async def test_an_unknown_size_falls_back_to_the_first(user, generator):
    await make_image(user, await new_thread(user), size="huge")

    assert generator.run_async.await_args.kwargs["size"] == "1024x1024"


@pytest.mark.usefixtures("images_on", "generator")
async def test_the_daily_limit_stops_new_images(user):
    thread_id = await new_thread(user)
    for _ in range(2):
        await make_image(user, thread_id)

    result, built = await make_image(user, thread_id)

    assert result == {"error": "The limit of 2 images a day is reached. Try again tomorrow."}
    assert built is None


@pytest.mark.usefixtures("images_on", "generator")
async def test_images_made_yesterday_do_not_count(settings, user):
    from datetime import timedelta

    from django.utils import timezone

    from django_ai_sdk.artifacts.models import ArtifactFile

    settings.AI_SDK_IMAGES = {"DAILY_LIMIT": 1}
    thread_id = await new_thread(user)
    await make_image(user, thread_id)
    await ArtifactFile.objects.aupdate(created_at=timezone.now() - timedelta(days=2))

    result, built = await make_image(user, thread_id)

    assert "image" in result and built is not None


@pytest.mark.usefixtures("images_on")
async def test_a_failed_request_comes_back_as_an_error(user, generator):
    generator.run_async.side_effect = APITimeoutError(request=httpx.Request("POST", "https://x"))

    result, built = await make_image(user, await new_thread(user))

    assert result["error"].startswith("The image could not be made")
    assert built is None


@pytest.mark.usefixtures("images_on")
@pytest.mark.parametrize("returned", ["", "bm90IGFuIGltYWdl", "not base64!"])
async def test_something_that_is_not_an_image_comes_back_as_an_error(user, generator, returned):
    generator.run_async.return_value = {"images": [returned], "revised_prompt": ""}

    result, built = await make_image(user, await new_thread(user))

    assert result["error"].startswith("The image could not be made")
    assert built is None


def test_held_images_are_bounded(monkeypatch):
    from django_ai_sdk.artifacts import BuiltArtifact

    monkeypatch.setattr(images, "pending_images", type(images.pending_images)())
    for number in range(images.DEFAULTS["PENDING_LIMIT"] + 5):
        images.add_pending_image(str(number), BuiltArtifact({}))

    assert len(images.pending_images) == images.DEFAULTS["PENDING_LIMIT"]
    assert "0" not in images.pending_images


class TestSettings:
    def test_image_options_are_merged_over_the_defaults(self, settings):
        settings.AI_SDK_IMAGES = {"SIZES": {"wide": "1536x1024"}}

        assert images.get_image_options() == {
            "SIZES": {"wide": "1536x1024"},
            "DAILY_LIMIT": 20,
            "QUALITY": "auto",
            "TIMEOUT": 60,
            "PENDING_LIMIT": 16,
        }

    def test_the_generator_is_built_from_the_settings(self, settings):
        settings.AI_SDK_IMAGE_MODEL = "dall-e-3"
        settings.AI_SDK_IMAGE_API_URL = "http://images.test/v1"
        settings.AI_SDK_IMAGE_API_KEY = "secret"
        settings.AI_SDK_IMAGES = {"QUALITY": "high", "TIMEOUT": 30}

        generator = images.create_image_generator()

        assert (generator.model, generator.api_base_url, generator.timeout) == (
            "dall-e-3",
            "http://images.test/v1",
            30,
        )
        assert generator.quality == "high"
        assert generator.api_key.resolve_value() == "secret"

    def test_without_a_key_setting_the_generator_reads_openai_api_key(self, settings, monkeypatch):
        settings.AI_SDK_IMAGE_MODEL = "gpt-image-2"
        monkeypatch.setenv("OPENAI_API_KEY", "from-env")

        assert images.create_image_generator().api_key.resolve_value() == "from-env"

    def test_the_base_url_falls_back_to_openai_api_url(self, settings):
        settings.AI_SDK_IMAGE_MODEL = "gpt-image-2"
        settings.OPENAI_API_URL = "http://gateway.test/v1"

        assert images.create_image_generator().api_base_url == "http://gateway.test/v1"
