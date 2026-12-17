---
title: Views and Routing
sidebar:
  order: 1
---

This page covers exposing agents over HTTP: ready-made endpoints for django-ninja and Django REST framework, a framework-free chat view, and the services underneath if you'd rather write your own.

## Pick a starting point

| You use | Install | Mount |
| --- | --- | --- |
| django-ninja :badge[beta]{variant="secondary"} | `pip install django-ai-sdk[ninja]` | `get_*_router()` from `django_ai_sdk.contrib.ninja` |
| Django REST framework :badge[beta]{variant="secondary"} | `pip install django-ai-sdk[drf]` | `include("django_ai_sdk.contrib.drf.urls")` |
| Neither / your own style | nothing extra | `ChatView` plus the services below |

The SDK never imports Ninja or DRF itself; the `contrib` layers are optional. Both are thin. Every endpoint calls a service (`ThreadService`, `AgentService`, `MemoryService`, `WorkflowService`, `IntegrationService`, `TraceService`), and the services do the permission checks. So behaviour is the same whichever you choose.

:::caution
The contrib layers are **beta**: URLs and response shapes may still change between minor releases. Pin your version if a frontend client is generated from them.
:::

### django-ninja

```python
# urls.py
from django.urls import include, path
from ninja import NinjaAPI
from ninja.security import SessionAuth

from django_ai_sdk.contrib import ninja as ai_sdk_routers

api = NinjaAPI(auth=SessionAuth())
ai_sdk_routers.register_error_handlers(api)  # every error answers with a code, see Error Handling

api.add_router("/", ai_sdk_routers.get_threads_router())
api.add_router("/", ai_sdk_routers.get_agents_router())
api.add_router("/", ai_sdk_routers.get_workflows_router())
api.add_router("/memories", ai_sdk_routers.get_memories_router())
api.add_router("/integrations", ai_sdk_routers.get_integrations_router())
api.add_router("/", ai_sdk_routers.get_oversight_router())  # opt-in review API

urlpatterns = [
    path("api/", api.urls),
    path("api/integrations/", include("django_ai_sdk.integrations.mcp.urls")),  # OAuth callback
]
```

`get_oversight_router()` serves the oversight review API, signed in by session with a CSRF check. See [Review API](../manual/oversight.md#review-api). DRF has no review routes. Call `OversightService` from your own view.

Each `get_*_router()` builds a new Router, so you can trim it and add your own endpoints next to the SDK's without changing the router for anyone else. Pass `exclude` to leave endpoints out: Ninja can't remove an endpoint once the router is built.

```python
router = ai_sdk_routers.get_threads_router(exclude={"delete_all_threads"})

@router.get("/threads/{thread_id}/export/")
async def export_thread(request, thread_id: str):
    ...

api.add_router("/", router)
```

Each thread in `GET /threads/` (Ninja and DRF alike) has a `source`, so a client can show where the thread came from: the integration name (`telegram`, `slack`, `github`, ...) for a [webhook](../manual/webhooks.md) thread, the value of `metadata["source"]` when whoever created the thread set one (for example `"workflow"`), and `""` for a thread started in the app or over the API.

List endpoints take `?limit=&offset=`. `limit` defaults to 100 and is capped at 100, the same bound as the DRF layer. A larger value is a 422. The services themselves accept `limit=None` to return everything. Over HTTP a client pages through with `offset`. An endpoint that must return everything is one you write yourself.

`exclude` takes endpoint function names, which are also the OpenAPI `operationId`s; a misspelt name raises at startup. Your own routers can live on the same `NinjaAPI`.

`register_error_handlers()` covers the whole API, so your own endpoints on it answer errors the same way: raise `NotFound` or `UserError` from `django_ai_sdk.errors` and the client gets the matching code. See [Error Handling](errors.md).

### Django REST framework

```python
# urls.py
urlpatterns = [
    path("api/", include("django_ai_sdk.contrib.drf.urls")),
    path("api/integrations/", include("django_ai_sdk.integrations.mcp.urls")),  # OAuth callback
]
```

That registers `ThreadViewSet`, `MessageViewSet`, `AgentViewSet`, `RuntimeAgentViewSet`, `MemoryViewSet`, `WorkflowViewSet`, `IntegrationViewSet` and, with the MCP app installed, `MCPServerViewSet` at `integrations/mcp-servers/`, with the OpenAPI app installed, `OpenAPIIntegrationViewSet` at `integrations/apis/`, plus the streaming `ChatView` at `threads/<id>/chat/`. Authentication, permission and throttle classes come from your `REST_FRAMEWORK` settings. The viewsets answer errors with [error codes](errors.md) whatever your `EXCEPTION_HANDLER` is; set it to `django_ai_sdk.contrib.drf.exception_handler` to give your own views the same.

To change one resource, subclass its viewset and register it on your own router:

```python
from rest_framework.decorators import action
from rest_framework.routers import DefaultRouter
from rest_framework.throttling import UserRateThrottle

from django_ai_sdk.contrib.drf import ThreadViewSet

class MyThreadViewSet(ThreadViewSet):
    throttle_classes = [UserRateThrottle]

    @action(detail=True, methods=["get"])
    def export(self, request, thread_id=None):
        ...

router = DefaultRouter()
router.register("threads", MyThreadViewSet, basename="thread")
```

The viewsets are ordinary `GenericViewSet`s:

- **Requests** are validated by DRF serializers (`django_ai_sdk.contrib.drf.serializers`), so you get DRF's 400 format, browsable-API forms and schema generation. Each viewset lists its request serializers per action in `serializer_classes`.
- **Responses** go through serializers too; they read the services' pydantic models by attribute.
- **Lists** take `?limit=&offset=` through `ApiPagination` (a `LimitOffsetPagination`, default 100, max 100) and return plain lists. Set `pagination_class` on a subclass to change the bounds.
- **URL names** use the `ai-sdk-` prefix: `ai-sdk-thread-list`, `ai-sdk-memory-detail`, `ai-sdk-chat`, and so on.
- DRF views are sync; they call the services' sync wrappers (`django_ai_sdk.storage.services.list_threads` and friends).

Need to change what these endpoints do? See [Overriding Views](overriding-views.md) for replacing, removing and extending endpoints in both frameworks.

### Your own views

For chat, the SDK ships a plain async Django view:

```python
from django_ai_sdk.views.chat import ChatView

from myapp.agents import SupportAgent

urlpatterns = [
    path("api/threads/<str:thread_id>/chat/", ChatView.as_view()),  # the thread's agent
    path("api/chat/", ChatView.as_view(agent=SupportAgent().agent_id)),  # no thread: stores nothing
]
```

Without a thread the conversation isn't persisted and the client sends the whole history every turn. That suits a help widget or a one-off question. The agent comes from the view (`agent=`, the agent's id: `agent_id` of a code agent, the settings id of a runtime agent, never its name or slug), never from the request body, so a client can't switch agents through that URL. The view checks the `CHAT` permission either way.

Subclass it and override `get_agent()` or `error_response(exc)` to change how the agent is picked or how failures look. For everything else, call the services as shown in the rest of this page. They raise typed errors (`NotFound`, `PermissionDenied`, ...), and `django_ai_sdk.errors.error_response(exc)` turns any exception into the status and body both contrib layers send. See [Error Handling](errors.md) for the codes.

## The chat endpoint

Agents expose `as_view()`, which returns a ready-to-return `StreamingHttpResponse`. Here is the minimal hand-written endpoint:

```python
from ninja import Router
from django_ai_sdk.agents.services import AgentService
from django_ai_sdk.views.schemas import ChatRequest

router = Router()

@router.post("/chat")
async def chat(request, payload: ChatRequest):
    agent = await AgentService.get(payload.agent_id)
    return await agent.as_view(payload.messages, user=request.user)
```

- **`payload.messages`**: Vercel protocol messages. `as_view()` converts them with the agent's protocol handler, applies `max_history`, stores the last user message, builds the pipeline adapter, and streams the response.
- **`user`**: passed to the adapter and used for permission checks and conversation attribution.
- **`thread_id`**: pass it to persist the conversation (see below).

`ChatRequest` comes from `django_ai_sdk.views.schemas`:

```python
class ChatRequest(BaseModel):
    messages: list[Message]
    agent_id: str | None = None
    id: str | None = None
    trigger: str | None = None
```

---

## AgentService

`AgentService` is the single entry point for resolving agents. It checks the registry first, then falls back to DB-configured runtime agents.

```python
from django_ai_sdk.agents.services import AgentService

# By stable ID (registry or AgentSettings)
agent = await AgentService.get(agent_id)

# The agent attached to a thread
agent = await AgentService.get_agent(thread_id, user=request.user)

# Agents the user may see (registry + DB-backed)
items = await AgentService.list_agents(user=request.user)

# Metadata for an agent listing
info = await AgentService.get_agent_info(agent_id, user=request.user)
```

Common agent endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /agents/` | List agents with name, model, file upload, RAG flags |
| `GET /agents/{id}/` | Agent info (description, instructions, permissions) |
| `GET /agents/{id}/tools/` | Tool list + status of each integration the caller may use |
| `POST /agents/{id}/run/` | Non-streaming `agent.run()` |
| `POST /agents/{id}/reindex/` | `Agent.reindex(agent, memory_id, force_rebuild)` |

The run endpoint uses `protocol_handler.to_chat_messages(payload.messages)` then `agent.run(chat_messages, user=..., channel="api")`:

:::note
`/agents/{id}/run/` returns a JSON reply instead of a stream, useful for quick answers, extraction, or structured output. Under an [oversight](../oversight/oversight.md) policy the run is checked like a chat turn; when the policy refuses, the reply is `{"result": <the policy's message>, "thread_id": "", "blocked": true}` (Ninja and DRF alike). Without a thread, the server never stored the history the client sends, so the gate judges it on every request. `/threads/{id}/run/` takes the thread's stored history instead, as chat does, so the gate judges it once.
:::

## Threads and messages

Conversations live in threads. `ThreadService` manages them; `MemoryService` links the memories (documents) an agent can retrieve in that thread. See the [Memories reference](../manual/memories.md) for the full `MemoryService` API and the ready-made memory endpoints.

:::note
Contributor? The [ThreadService](../manual/thread-service.md) manual page documents every method and its permission checks.
:::

```python
from django_ai_sdk.memories.services import MemoryService
from django_ai_sdk.storage.services import ThreadService

# Create a thread for an agent
thread_id = await ThreadService.create_thread(agent_id=agent_id, user=request.user)
await MemoryService.link_memories(agent_id, thread_id, user=request.user)
```

### Send a message to a thread

```python
@router.post("/threads/{thread_id}/")
async def add_message_to_thread(request, thread_id: str, payload: ChatRequest):
    agent = await AgentService.get_agent(thread_id, user=request.user)
    return await agent.as_view(payload.messages, thread_id=thread_id, user=request.user)
```

When `thread_id` is provided, `as_view()`:

:::steps
1. Resolves the storage adapter that holds the thread
2. Stores the incoming user message
3. Streams the assistant reply, persisted with the same `message_id` the frontend saw
:::

### History and file metadata

```python
from django_ai_sdk.storage.services import aget_thread_file_meta, aget_thread_history

data = await aget_thread_history(thread_id, user=request.user)
# -> {"thread": ThreadInfo, "messages": [...]} in protocol format

meta = await aget_thread_file_meta(thread_id, user=request.user)
# -> {"file_count": int, "file_memory_id": str | None}
```

### Managing threads and messages

```python
# Threads
await ThreadService.threads(user=request.user, limit=100, offset=0)  # limit=None returns all
await ThreadService.get_thread(thread_id, user=request.user)
await ThreadService.update_thread(thread_id, metadata={"agent_id": new_agent_id}, user=request.user)
await ThreadService.delete_thread(thread_id, user=request.user)
await ThreadService.delete_all_threads(user=request.user)

# Switch a thread to another agent (and relink memories)
await MemoryService.unlink_memories(old_agent_id, thread_id, user=request.user)
await ThreadService.update_thread(thread_id, metadata={"agent_id": new_agent_id}, user=request.user)
await MemoryService.link_memories(new_agent_id, thread_id, user=request.user)

# Messages: rate, soft delete, restore
await ThreadService.rate_message(
    thread_id, message_id, rating, feedback="...", user=request.user
)
await ThreadService.delete_message(thread_id, message_id, user=request.user)
await ThreadService.restore_message(thread_id, message_id, user=request.user)
```

---

## Non-streaming runs on threads

A non-streaming run is useful for structured extraction or a "quick answer" that doesn't need SSE:

```python
from django_ai_sdk.errors import Blocked
from django_ai_sdk.permissions import Operation


@router.post("/threads/{thread_id}/run/")
async def run_thread(request, thread_id: str, payload: ChatRequest):
    agent = await AgentService.get_agent(thread_id, user=request.user)
    await AgentService.has_perms(request.user, Operation.CHAT, agent=agent)
    chat_messages = agent.protocol_handler.to_chat_messages(payload.messages)
    try:
        result = await agent.run(
            chat_messages, thread_id=thread_id, user=request.user, channel="api"
        )
    except Blocked as blocked:
        # The agent's oversight policy blocked it: its message is the reply.
        return RunResponse(result=blocked.message, thread_id=thread_id, blocked=True)
    return RunResponse(result=result, thread_id=thread_id)
```

---

## Runtime-configured agents

Besides code-defined agents, the SDK supports **runtime agents**: `AgentSettings` rows in the database that configure a base class, model, system prompt, tools, integrations, and access control without code changes. A UI (or admin) creates them through `AgentService`:

```python
config = await AgentService.create_runtime_agent(
    {
        "name": "Support Bot",
        "slug": "support-bot",
        "agent": "apps.agents.runtime.DefaultRuntimeAgent",
        "model": "openai/gpt-oss-120b",
        "system_prompt": "You are the support bot.",
        "tools": ["get_today", "get_memory_files"],
        "integrations": ["linear"],
        "title_generation": True,
        "subagents": [
            {"agent": str(research.id), "description": "Use this for web research.", "max_tool_calls": 10},
        ],
    },
    user=request.user,
)

# Per-user / per-group access
await AgentService.add_agent_user(str(config.id), user_id, can_manage=True, user=request.user)
await AgentService.add_agent_group(str(config.id), group_id, can_manage=False, user=request.user)

# Manage
await AgentService.list_runtime_agents(user=request.user)
await AgentService.get_runtime_agent(runtime_id, user=request.user)
await AgentService.update_runtime_agent(runtime_id, data, user=request.user)
await AgentService.delete_runtime_agent(runtime_id, user=request.user)
```

An editor for runtime agents picks integrations from `GET /integrations/`: each lists the `tool_names` it gives an agent.

Settings declare what runtime agents can use:

```python
# settings.py
# Base classes a runtime agent can be built on
AI_SDK_RUNTIME_AGENT_BASES = [
    "apps.agents.runtime.DefaultRuntimeAgent",
]

# Tools selectable in runtime agent configuration (key -> import path)
AI_SDK_RUNTIME_AGENT_TOOLS = {
    "get_today": "apps.agents.tools.get_today",
    "get_memory_files": "apps.agents.tools.get_memory_files",
}
```

`AgentService.get()` resolves runtime agents by their settings row ID, so the chat and thread endpoints work for them unchanged.

`subagents` lists the agents this one may delegate to. Each item has the fields of [`SubAgent`](../agents/agents.md#subagent-settings):

```json
"subagents": [
  {"agent": "8f1c2d3e-...", "description": "Use this for web research.", "max_tool_calls": 10}
]
```

`agent` is a runtime agent's id, or a registered agent's id or name. `description` (default `""`) and `max_tool_calls` (default `null`) are optional. A plain id string, such as `["8f1c2d3e-..."]`, is accepted and stored as `{"agent": "8f1c2d3e-...", "description": "", "max_tool_calls": null}`. The runtime-agent endpoints return the object form. An empty `agent`, an unknown key or a `max_tool_calls` below 1 is refused: `422` from the Ninja API, `400` from DRF. A user gets only the subagents they may view.

Set `"hidden": true` on a runtime agent to leave it out of the agents list (`GET /agents/`). It still runs as a subagent and through the chat endpoints by its id.

A runtime agent carries the same limits as a code agent, stored on its row and set on the agent when it is built:

| Field | Default | Effect |
| --- | --- | --- |
| `max_history` | `null` | Cap on messages sent to the model |
| `compaction` | `null` | `true` or `false` turns [compaction](../agents/agents.md#long-conversations) on or off; `null` follows `AI_SDK_COMPACTION` |
| `max_total_tokens` | `null` | [Token budget](../agents/agents.md#budgets) per run; `null` uses `AI_SDK_MAX_TOTAL_TOKENS` |
| `remind_within_steps` | `null` | Remind the model how many steps are left over its last N steps |
| `backup_answer` | `false` | Write a short final answer when a run stops on its step or token budget |

`max_total_tokens` and `remind_within_steps` below 1 are refused: `422` from the Ninja API, `400` from DRF. `remind_within_steps` may not exceed the base class's `max_agent_steps`; `AgentService` refuses it with a `UserError` (`400`).

Responses also carry two read-only values for forms: `compaction_default`, the current `AI_SDK_COMPACTION`, which applies when `compaction` is `null`, and `max_agent_steps`, the base class's step limit.

---

## Permissions

Agents declare `permissions` classes; `as_view()`, `history()`, and `AgentService` check them before acting and raise `PermissionDenied` when access is denied.

```python
from django_ai_sdk.views.permissions import aagent_permissions, agent_permissions

perms = await aagent_permissions(request.user, agent_id)  # async views (Ninja, ChatView)
perms = agent_permissions(request.user, agent_id)  # sync views (DRF)
# -> ObjectPermissions(can_read=..., can_write=..., can_manage=...)
```

Threads and memories work the same way: `athread_permissions` / `thread_permissions` and `amemory_permissions` / `memory_permissions`.

Return `ObjectPermissions` in your responses so the frontend can show or hide controls; both contrib layers already do. An agent's instructions (`system_prompt`, and `instructions` on the agent info) come back empty for a user without `can_manage`, since they can hold internal details; a code agent has no editors, so its instructions never leave the server. Domain-wide overrides live in settings:

```python
AI_SDK_PERMISSIONS = {
    "memory": ["apps.memories.permissions.AllowAnonymousMemoryPermission"],
    "thread": ["apps.agents.permissions.DemoThreadPermission"],
}
```

See the [Agents guide](../agents/agents.md#permissions) for declaring permissions on agents, and the [Permissions reference](../manual/permissions.md) for the operation enum, domains, and built-in classes.

---

## Workflows

The SDK ships a workflow engine that runs multi-step agent tasks. A `WorkflowDefinition` describes steps; `WorkflowService` runs and tracks them.

```python
from django_ai_sdk.workflows import WorkflowDefinition
from django_ai_sdk.workflows.services import WorkflowService

# Run a definition your code built (never one a client sent)
run = await WorkflowService.run(workflow, inputs={"document": doc}, user=request.user)

# Persisted workflows (Workflow)
record = await WorkflowService.create(name, workflow, user=request.user)
await WorkflowService.update(workflow_id, user=request.user, name=..., workflow=..., active=...)

# Start a registered or stored workflow by its key; resume a failed or cancelled run
run = await WorkflowService.start(record.slug, inputs={"document": doc}, user=request.user)
await WorkflowService.resume(run_id, user=request.user)
run = await WorkflowService.get_run(run_id, user=request.user)  # None when absent or not yours

# Available listeners (declared in AI_SDK_WORKFLOWS["LISTENERS"]); takes MANAGE_WORKFLOW
await WorkflowService.list_listeners(user=request.user)
```

You wire listener implementations in settings:

```python
AI_SDK_WORKFLOWS = {
    "LISTENERS": {"console_log": "apps.agents.listeners.ConsoleLogListener"},
}
```

## CORS and streaming

:::note
`stream_response()` (used by `as_view()`) sets SSE headers, plus the `x-vercel-ai-ui-message-stream: v1` header when it streams the Vercel protocol. CORS is the host project's choice: the SDK does not depend on a CORS package. Install one such as `django-cors-headers` to cover every endpoint, preflight `OPTIONS` requests and credentials, or set `AI_SDK_STREAM_CORS_ORIGIN` to allow a single origin on stream responses only.
:::

## Durable chat streams

:badge[durable-streams extra]{variant="outline"} By default a turn streams in the request: close the tab and the turn is cancelled. With durable chat streams on, the turn runs on the [DBOS worker](../manual/workflows.md#durable-runs-on-dbos) instead and writes every SSE event to a log on disk ([durastream](https://github.com/terminalkitten/durastream)). The chat request, and any later request, follows that log. A client can leave, come back on any web worker, and continue where it left off.

```bash
pip install "django-ai-sdk[durable-streams]"
```

```python
INSTALLED_APPS = [..., "django_ai_sdk.workflows", "django_ai_sdk.durable"]

AI_SDK_DURABLE_STREAMS = True
AI_SDK_DURABLE_STREAMS_PATH = BASE_DIR / "var" / "streams"  # shared by web and worker
```

Run `python manage.py ai_sdk_worker` next to the web server. Only chats on a thread go through the worker; a chat without a thread streams in the request as before.

Turns wait in the `chat` queue, which runs 64 at a time per worker by default. A turn no worker starts within two minutes, because every slot is busy or no worker runs, is withdrawn: it leaves the queue, the thread's `active_stream_id` is cleared and the client gets an error. Resending the question then never gets two answers.

The system checks cannot see whether a worker runs, only whether the apps are installed. On PostgreSQL the chat request checks before it queues the turn: a running worker holds an advisory lock while it runs, so without one the turn fails at once with an error, and logs it, instead of after two minutes. Nothing is queued then. Other databases have no such lock and keep the two-minute wait.

:::caution
Durable chat streams need Linux or macOS. On Windows a request following a turn never sees the worker's events. With the setting on, the check `ai_sdk.E023` fails on Windows.
:::

Every event of a durable stream starts with an `id:` line, its offset in the log. Two endpoints come with it, in the Ninja router and the DRF URLs alike:

| Endpoint | Purpose |
| --- | --- |
| `GET /threads/{id}/stream/?offset=<n>` | Follow the thread's running turn from offset `n` (the last `id:` seen plus one): every event from there, then the new ones until the turn ends. A `Last-Event-ID` header works too. A turn still waiting in the queue is followed too, once a worker starts it. `204` when no turn is queued or running: the reply is in the thread. |
| `POST /threads/{id}/stop/` | Cancel the running turn. The worker stops between events, stores the reply as cancelled and ends the stream with an `abort` chunk, which `useChat` treats as a stop, not an error. `204` either way. |

Both check `CHAT` on the thread, as chat does. The thread's `metadata["active_stream_id"]` is set while a turn runs, so a client that opens a thread can see whether to resume.

A client that comes back:

1. Reads the thread (`GET /threads/{id}/`). If `metadata.active_stream_id` is set, a turn is running.
2. Calls `GET /threads/{id}/stream/?offset=<last id + 1>`, or `offset=0` when it has nothing of that turn yet, and appends what arrives.
3. On `204`, reloads the thread: the turn ended while it was away.

:::note
A turn cut off by a stopped worker is not run again: the restarted worker ends its stream with an error, so the model is never asked twice. A request following a turn that ended in DBOS (failed, cancelled or unknown) while its log stays open ends with that error too, and clears `active_stream_id`: it checks the turn about once a second, and only while no new event arrives. A turn DBOS still lists as running, because no worker recovers it, is not detected. Closed logs are deleted a minute after the turn ends.
:::

