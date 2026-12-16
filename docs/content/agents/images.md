---
title: Image generation
description: A generate_image tool on Haystack's OpenAIImageGenerator, and files stored with artifacts.
sidebar:
  order: 5
---

An agent can make images with the `generate_image` tool. The tool calls Haystack's `OpenAIImageGenerator`, converts the image to WebP with Pillow and stores it as a file of an image artifact. The chat shows the image, and the model only gets a short note that it is shown.

## Install

```bash
pip install "django-ai-sdk[images]"
```

The `images` extra adds Pillow. The generator talks to the OpenAI images API, or to any server with the same API.

## Settings

Image generation is on when `AI_SDK_IMAGE_MODEL` is set:

```python
AI_SDK_IMAGE_MODEL = "gpt-image-2"
AI_SDK_IMAGE_API_KEY = env("OPENAI_API_KEY")
AI_SDK_IMAGE_API_URL = None
AI_SDK_IMAGES = {
    "SIZES": {"square": "1024x1024", "portrait": "1024x1536", "landscape": "1536x1024"},
    "DAILY_LIMIT": 20,
    "QUALITY": "auto",
    "TIMEOUT": 60,
    "PENDING_LIMIT": 16,
}
```

| Setting | Default | Purpose |
| --- | --- | --- |
| `AI_SDK_IMAGE_MODEL` | unset | The image model. Unset turns image generation off. |
| `AI_SDK_IMAGE_API_KEY` | unset | The API key. Unset uses the `OPENAI_API_KEY` environment variable. |
| `AI_SDK_IMAGE_API_URL` | unset | The base URL of a server with the OpenAI images API. Unset uses `OPENAI_API_URL`, then OpenAI. |
| `AI_SDK_IMAGES` | see above | Options merged over the defaults: the `SIZES` the model may ask for, by name (the first is used when it names none), the `DAILY_LIMIT` per user, the generator's `QUALITY` and `TIMEOUT`, and `PENDING_LIMIT`, how many generated images wait in memory for their artifact before the oldest is dropped. |

Images are stored as WebP.

## Add the tool

`generate_image_tool` is a tool factory. It returns no tool when `AI_SDK_IMAGE_MODEL` is unset or the user is not signed in. Map the tool to `IMAGE_ARTIFACT` so its result becomes an image artifact:

```python
from django_ai_sdk import Agent
from django_ai_sdk.artifacts.images import GENERATE_IMAGE_TOOL_NAME, IMAGE_ARTIFACT, generate_image_tool


class ArtistAgent(Agent):
    tool_artifacts = {GENERATE_IMAGE_TOOL_NAME: IMAGE_ARTIFACT}

    async def get_tools(self, thread_id="", user=None):
        tools = await super().get_tools(thread_id=thread_id, user=user)
        return [*tools, *generate_image_tool(thread_id=thread_id, user=user)]
```

For runtime agents, add it to `AI_SDK_RUNTIME_AGENT_TOOLS` and set `tool_artifacts` on your runtime agent base:

```python
AI_SDK_RUNTIME_AGENT_TOOLS = {
    "generate_image": "django_ai_sdk.artifacts.images.generate_image_tool",
}
```

Without the `tool_artifacts` entry the image is made but never stored or shown, and it does not count toward the daily limit.

The tool returns `{"image": <file id>, "note": ...}`, or `{"error": ...}` when the limit is reached or the generator or Pillow fails. `DAILY_LIMIT` counts the stored image files of the user's image artifacts from the last 24 hours. It is best effort: an image counts once it is stored, so parallel calls in one turn may go slightly over it.

## Artifact files

An artifact can carry files. `ArtifactFile` rows belong to an `Artifact`, and deleting the artifact, or its thread, deletes the stored files too. They are stored in `STORAGES["django_ai_sdk"]` when you define it, and in the default storage otherwise, under `AI_SDK_ARTIFACT_FILE_UPLOAD_TO` (`"artifacts/files/"`).

A [tool artifact](agents.md#artifacts-after-a-tool) builder attaches files by returning a `BuiltArtifact` instead of a dict. Give the file an id up front, so the data can point at it:

```python
from django_ai_sdk.artifacts import ArtifactFileContent, BuiltArtifact, ImageArtifact, ToolArtifact


def chart_image(arguments, result, thread_id):
    file = ArtifactFileContent(file_name="chart.png", content=result_png(result), content_type="image/png")
    return BuiltArtifact({"fileId": str(file.id), "alt": "Sales by month"}, files=(file,))


CHART_ARTIFACT = ToolArtifact(ImageArtifact, chart_image)
```

An image artifact has a `url`, a `fileId`, or both. The file endpoint serves a file only to someone who can see the thread. Anyone else gets a 403, and an unknown thread or file a 404:

| Router | URL | URL name |
| --- | --- | --- |
| Ninja (`get_threads_router()`) | `GET threads/{thread_id}/artifacts/{artifact_id}/files/{file_id}/` | `<your api namespace>:ai-sdk-thread-artifact-file` |
| DRF (`django_ai_sdk.contrib.drf.urls`) | `GET threads/{thread_id}/artifacts/{artifact_id}/files/{file_id}/` | `ai-sdk-thread-artifact-file` |

Clients never build this URL themselves. When an image artifact with a `fileId` and no `url` is stored, the SDK reverses the endpoint and adds its path as `url` to what the stream sends and the message keeps. The stored artifact keeps only the `fileId`. `get_artifact_file_url(thread_id, artifact_id, file_id)` in `django_ai_sdk.artifacts.models` returns the same path.

The SDK reverses `AI_SDK_ARTIFACT_FILE_URL`, which defaults to `ai-sdk-thread-artifact-file`, the DRF route's name. With Ninja, set it to the name in your API's namespace, such as `"api:ai-sdk-thread-artifact-file"`, or name your own view, which takes `thread_id`, `artifact_id` and `file_id`. When the name does not reverse, the image goes out with its `fileId` only.

For your own view, `aartifact_file_response(thread_id, artifact_id, file_id, user=...)` in `django_ai_sdk.views.files` checks the thread and returns the `FileResponse`. Images render inline, and anything else downloads.
