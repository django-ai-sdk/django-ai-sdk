from __future__ import annotations

import pytest
from django.core.files.base import ContentFile

WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "


@pytest.fixture(autouse=True)
def tmp_media(tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)


@pytest.fixture
def owner(django_user_model):
    return django_user_model.objects.create(email="owner@example.com")


@pytest.fixture
def artifact_file(owner):
    from django_ai_sdk.artifacts.models import Artifact, ArtifactFile
    from django_ai_sdk.conversation.models import Thread

    thread = Thread.objects.create(user=owner, metadata={"agent_id": "test-agent"})
    artifact = Artifact.objects.create(
        thread=thread, schema_name="ImageArtifact", artifact_type="image", data={}
    )
    file = ArtifactFile(artifact=artifact, file_name="cat.webp", content_type="image/webp", size=12)
    file.file.save("cat.webp", ContentFile(WEBP), save=True)
    return file


@pytest.mark.django_db
class TestArtifactFile:
    def test_the_file_is_stored_under_the_artifact_files_folder(self, artifact_file):
        assert artifact_file.file.name.startswith("artifacts/files/")
        assert artifact_file.file.storage.exists(artifact_file.file.name)

    def test_the_upload_folder_follows_the_setting(self, settings, artifact_file):
        from django_ai_sdk.artifacts.models import ArtifactFile

        settings.AI_SDK_ARTIFACT_FILE_UPLOAD_TO = "generated/"
        file = ArtifactFile(
            artifact=artifact_file.artifact, file_name="b.webp", content_type="image/webp"
        )
        file.file.save("b.webp", ContentFile(WEBP), save=True)

        assert file.file.name.startswith("generated/")

    def test_deleting_the_row_deletes_the_stored_file(
        self, artifact_file, django_capture_on_commit_callbacks
    ):
        storage, name = artifact_file.file.storage, artifact_file.file.name

        with django_capture_on_commit_callbacks(execute=True):
            artifact_file.delete()

        assert not storage.exists(name)

    def test_deleting_the_artifact_deletes_its_stored_files(
        self, artifact_file, django_capture_on_commit_callbacks
    ):
        from django_ai_sdk.artifacts.models import ArtifactFile

        storage, name = artifact_file.file.storage, artifact_file.file.name

        with django_capture_on_commit_callbacks(execute=True):
            artifact_file.artifact.thread.delete()

        assert not ArtifactFile.objects.exists()
        assert not storage.exists(name)

    def test_a_delete_that_rolls_back_keeps_the_stored_file(self, artifact_file):
        from django.db import transaction

        storage, name = artifact_file.file.storage, artifact_file.file.name

        with pytest.raises(RuntimeError), transaction.atomic():
            artifact_file.delete()
            raise RuntimeError

        assert storage.exists(name)

    @pytest.mark.django_db(transaction=True)
    async def test_a_failed_save_removes_the_artifact_and_its_files(self, tmp_path):
        from django.contrib.auth import get_user_model
        from django.db import IntegrityError

        from django_ai_sdk.artifacts import ArtifactFileContent
        from django_ai_sdk.artifacts.models import Artifact, asave_artifact
        from django_ai_sdk.conversation.models import Thread

        user = await get_user_model().objects.acreate(email="failed-save@example.com")
        thread = await Thread.objects.acreate(user=user)
        first = ArtifactFileContent(file_name="a.webp", content=WEBP, content_type="image/webp")
        twin = ArtifactFileContent(
            file_name="b.webp", content=WEBP, content_type="image/webp", id=first.id
        )

        with pytest.raises(IntegrityError):
            await asave_artifact(
                [first, twin],
                thread=thread,
                schema_name="ImageArtifact",
                artifact_type="image",
                data={},
            )

        assert not await Artifact.objects.filter(thread=thread).aexists()
        assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.fixture
def stranger(django_user_model):
    return django_user_model.objects.create(email="stranger@example.com")


URLS = [
    "/api/threads/{t}/artifacts/{a}/files/{f}/",
    "/drf/threads/{t}/artifacts/{a}/files/{f}/",
]
MISSING = "00000000-0000-0000-0000-000000000000"


@pytest.mark.django_db
@pytest.mark.usefixtures("mock_agents_registry")
@pytest.mark.parametrize("url", URLS)
class TestArtifactFileDownload:
    def _url(self, url, file, **ids):
        return url.format(
            **{"t": file.artifact.thread_id, "a": file.artifact_id, "f": file.id, **ids}
        )

    def test_a_thread_reader_gets_the_image_inline(self, client, owner, artifact_file, url):
        client.force_login(owner)

        response = client.get(self._url(url, artifact_file))

        assert response.status_code == 200
        assert response["Content-Type"] == "image/webp"
        assert "attachment" not in response.get("Content-Disposition", "")
        assert response["Content-Security-Policy"] == "sandbox"
        assert b"".join(response.streaming_content) == WEBP

    def test_someone_who_cannot_see_the_thread_is_refused(
        self, client, stranger, artifact_file, url
    ):
        client.force_login(stranger)

        response = client.get(self._url(url, artifact_file))

        assert response.status_code == 403

    @pytest.mark.parametrize("ids", [{"f": MISSING}, {"a": MISSING}, {"f": "nope"}, {"t": MISSING}])
    def test_an_unknown_id_is_not_found(self, client, owner, artifact_file, url, ids):
        client.force_login(owner)

        response = client.get(self._url(url, artifact_file, **ids))

        assert response.status_code == 404

    def test_a_file_of_another_threads_artifact_is_not_found(
        self, client, owner, artifact_file, url
    ):
        from django_ai_sdk.conversation.models import Thread

        other = Thread.objects.create(user=owner, metadata={"agent_id": "test-agent"})
        client.force_login(owner)

        response = client.get(self._url(url, artifact_file, t=other.id))

        assert response.status_code == 404


class TestImageData:
    def test_an_image_needs_a_url_or_a_file(self):
        from pydantic import ValidationError

        from django_ai_sdk.artifacts import ImageData

        assert ImageData(url="https://example.com/a.png").url
        assert ImageData.model_validate({"fileId": "f"}).file_id == "f"
        with pytest.raises(ValidationError):
            ImageData(alt="nothing to show")


@pytest.mark.django_db(transaction=True)
async def test_a_builder_attaches_files_to_the_stored_artifact(owner):
    from django_ai_sdk.artifacts import (
        ArtifactFileContent,
        BuiltArtifact,
        ImageArtifact,
        ToolArtifact,
    )
    from django_ai_sdk.artifacts.models import ArtifactFile
    from django_ai_sdk.artifacts.tool_artifacts import build_artifact
    from django_ai_sdk.conversation.models import Thread

    thread = await Thread.objects.acreate(user=owner)
    content = ArtifactFileContent(file_name="a.webp", content=WEBP, content_type="image/webp")
    spec = ToolArtifact(
        ImageArtifact,
        lambda arguments, result, thread_id: BuiltArtifact(
            {"fileId": str(content.id)}, files=(content,)
        ),
    )

    data, payload = await build_artifact(spec, {}, None, str(thread.id), owner)

    stored = await ArtifactFile.objects.aget(id=content.id)
    assert (str(stored.artifact_id), stored.file_name, stored.size) == (
        payload["artifact_id"],
        "a.webp",
        len(WEBP),
    )
    assert data["fileId"] == str(content.id)
    with stored.file.open("rb") as file:
        assert file.read() == WEBP


@pytest.mark.django_db
@pytest.mark.usefixtures("mock_agents_registry")
class TestArtifactFileUrl:
    def _get_url(self, artifact_file):
        from django_ai_sdk.artifacts.models import get_artifact_file_url

        return get_artifact_file_url(
            artifact_file.artifact.thread_id, artifact_file.artifact_id, artifact_file.id
        )

    def test_the_url_reaches_the_endpoint_that_serves_the_file(self, client, owner, artifact_file):
        url = self._get_url(artifact_file)
        client.force_login(owner)

        response = client.get(url)

        assert url.endswith(
            f"/threads/{artifact_file.artifact.thread_id}/artifacts/"
            f"{artifact_file.artifact_id}/files/{artifact_file.id}/"
        )
        assert response.status_code == 200
        assert b"".join(response.streaming_content) == WEBP

    @pytest.mark.parametrize(
        ("url_name", "prefix"),
        [
            ("ai-test:ai-sdk-thread-artifact-file", "/api/"),
            ("ai-sdk-thread-artifact-file", "/drf/"),
        ],
    )
    def test_the_setting_picks_the_route(self, settings, artifact_file, url_name, prefix):
        settings.AI_SDK_ARTIFACT_FILE_URL = url_name

        assert self._get_url(artifact_file).startswith(prefix)

    def test_no_route_means_no_url(self, settings, artifact_file):
        settings.AI_SDK_ARTIFACT_FILE_URL = "nowhere"

        assert self._get_url(artifact_file) == ""


@pytest.mark.django_db(transaction=True)
async def test_a_file_backed_image_reaches_the_client_with_a_url(owner):
    from django_ai_sdk.artifacts import (
        ArtifactFileContent,
        BuiltArtifact,
        ImageArtifact,
        ToolArtifact,
    )
    from django_ai_sdk.artifacts.models import Artifact
    from django_ai_sdk.artifacts.tool_artifacts import build_artifact
    from django_ai_sdk.conversation.models import Thread

    thread = await Thread.objects.acreate(user=owner)
    content = ArtifactFileContent(file_name="a.webp", content=WEBP, content_type="image/webp")
    spec = ToolArtifact(
        ImageArtifact,
        lambda arguments, result, thread_id: BuiltArtifact(
            {"fileId": str(content.id)}, files=(content,)
        ),
    )

    data, payload = await build_artifact(spec, {}, None, str(thread.id), owner)

    expected = f"/threads/{thread.id}/artifacts/{payload['artifact_id']}/files/{content.id}/"
    assert payload["url"].endswith(expected) and data["url"] == payload["url"]
    assert payload["fileId"] == str(content.id)
    stored = await Artifact.objects.aget(id=payload["artifact_id"])
    assert stored.data == {"fileId": str(content.id)}


@pytest.mark.django_db(transaction=True)
async def test_an_image_with_its_own_url_keeps_it(owner):
    from django_ai_sdk.artifacts import ImageArtifact
    from django_ai_sdk.conversation.models import Thread

    thread = await Thread.objects.acreate(user=owner)

    payload = await ImageArtifact.store({"url": "https://example.com/a.png"}, str(thread.id), owner)

    assert payload["url"] == "https://example.com/a.png"


class TestModelFacingImageTool:
    def test_the_model_does_not_see_the_file_id(self):
        from django_ai_sdk.artifacts import ImageArtifact

        tool = ImageArtifact.as_tool("t")

        assert "fileId" not in tool.parameters["properties"]
        assert "file_id" not in tool.parameters["properties"]
        assert "url" in tool.parameters["properties"]

    @pytest.mark.django_db(transaction=True)
    async def test_a_file_id_the_model_sends_is_ignored(self, owner):
        import json

        from django_ai_sdk.artifacts import ImageArtifact
        from django_ai_sdk.artifacts.models import Artifact
        from django_ai_sdk.conversation.models import Thread

        thread = await Thread.objects.acreate(user=owner)
        tool = ImageArtifact.as_tool(str(thread.id), owner)

        shown = json.loads(
            await tool.async_function(url="https://example.com/a.png", fileId="f", file_id="g")
        )
        only_file = json.loads(await tool.async_function(fileId="f"))

        stored = await Artifact.objects.aget(id=shown["artifact_id"])
        assert "fileId" not in stored.data and "file_id" not in stored.data
        assert "error" in only_file
