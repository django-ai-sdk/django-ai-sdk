---
title: Agents
sidebar:
  order: 1
---

An agent is the core of the Django AI SDK. It's a plain Python class that describes how your AI behaves, what it can do, and how it streams responses.

This guide covers everything about defining agents. See the [Protocols](../serving/protocols.md) guide for how `Stream` and `Run` work, and [Views and Routing](../serving/views-and-routing.md) for wiring agents to HTTP endpoints.

:::note
Contributor? The [Developer Manual](../manual/index.md) covers internals: [Agent](../manual/agent.md), [Agent Registry](../manual/agent-registry.md), [RAG](../manual/rag.md).
:::

## Anatomy of an agent

```python
from django_ai_sdk import Agent
from django_ai_sdk.adapters.base import Run, Stream
from django_ai_sdk.agents import auto_register
from django_ai_sdk.common import prompt
from django_ai_sdk.protocols.vercel import VercelProtocolHandler
from django_ai_sdk.storage.db import DbStorageAdapter

@auto_register
class MyAgent(Agent):
    name = "My Bot"
    description = "A helpful assistant"
    model = "openai/gpt-oss-120b"
    instructions = prompt("You are a helpful agent.")
    protocol = VercelProtocolHandler
    storage_adapter = DbStorageAdapter
    max_history = 20
    tools = [get_today, get_memory_files]

    async def get_pipeline_adapter(self, thread_id=None, user=None):
        # Build the Stream that powers streaming chat.
        ...

    async def get_run_adapter(self, thread_id=None, user=None):
        # Build the Run that powers non-streaming calls.
        ...
```

### Registration

Every `Agent` subclass registers itself in the registry when the module is imported. Use `AI_SDK_AGENTS` in settings to ensure your modules are loaded:

```python
# settings.py
AI_SDK_AGENTS = [
    "your_app.agents.MyAgent",
    "your_app.agents.OtherAgent",
]
```

Each agent gets a stable UUID derived from its module and class name, so it never changes between restarts. Resolve agents by ID with `AgentService`:

```python
from django_ai_sdk.agents.services import AgentService

agent = await AgentService.get(agent_id)
```

Mark a class `abstract = True` to use it as a shared base without registering it, or `hidden = True` to keep it out of agent listings (useful for worker-only agents).

---

## Class configuration

These class attributes configure an agent's behavior:

| Attribute | Default | Purpose |
| --- | --- | --- |
| `name` | None | Display name |
| `description` | `None` | Short description, surfaced in agent listings |
| `model` | `None` | Model identifier passed to the generator |
| `llm` | `openai_responses_chat` | Generator factory from [`django_ai_sdk.generators`](../manual/generators.md), assigned uncalled |
| `llm_kwargs` | `None` | Vendor generation parameters, for example `{"reasoning": {"effort": "low"}}` |
| `instructions` | `"You are a helpful agent."` | System prompt, built with `prompt()` |
| `protocol` | `VercelProtocolHandler` | Protocol handler for message conversion |
| `storage_adapter` | `MemoryStorageAdapter` | Storage used when a thread isn't found elsewhere |
| `tools` | `[]` | Class-level tool providers |
| `agents` | `[]` | Subagents: `Agent` classes or instances, id or name strings, or `SubAgent` specs (see [Multi-Agent Swarms](#multi-agent-swarms)) |
| `max_agent_steps` | `6` | Loop limit when this agent runs as a subagent (`build_subagent`) |
| `max_tool_calls` | `6` | Tool-call cap as a subagent; `None` disables it |
| `tool_budgets` | `{}` | Calls allowed per tool per run, by tool name or `"*"` (see [Budgets](#budgets)) |
| `max_total_tokens` | `None` | Token budget per run; `None` uses `AI_SDK_MAX_TOTAL_TOKENS` (off when unset) |
| `remind_within_steps` | `None` | Tell the model how many steps are left over its last N steps; `None` is off |
| `backup_answer` | `False` | Write a short final answer when a run stops on its step or token budget |
| `integrations` | `[]` | Integration names whose tools reach this agent |
| `artifacts` | `[]` | `ArtifactSchema` subclasses exposed as submission tools |
| `rag_provider` | `None` | `RAGProvider` instance to enable RAG |
| `memories` | `[]` | Default connected memories |
| `permissions` | `None` | Permission classes gating agent operations; `None` or `[]` uses the `agent` domain default |
| `max_history` | `None` | Cap on messages sent to the model |
| `compaction` | `None` | Compact long conversations before they reach the model: `True`, a dict, `False`, or `None` for `AI_SDK_COMPACTION` (see [Long conversations](#long-conversations)) |
| `title_generation` | `True` | Auto-generate thread titles |
| `response_format` | `None` | Pydantic model for structured `run()` output |
| `structured_output_retries` | `2` | Correction turns for a structured reply that does not fit; `0` turns them off |
| `file_upload` | `False` | Enable file upload for threads |
| `file_pipelines` | `[]` | Per-file-type processing pipelines |
| `citation_formatter_class` | `DefaultCitationFormatter` | How RAG sources are rendered to the model |
| `suggestion_generator` | `None` | Generates follow-up suggestions after a reply |
| `oversight` | `None` | The [oversight](../oversight/oversight.md) policy every turn runs under: a `Policy` subclass, a policy's name, `None` (the `DEFAULT_POLICY`) or `False` (none) |
| `hidden` | `False` | Hide from registry listings |
| `abstract` | `False` | Shared base, not registered |
| `warmup_on_init` | `False` | Warm up RAG on agent initialization |

### The `prompt()` helper

Use `prompt()` to build instructions. It wraps your text in a `Prompt` and strips leading indentation, so multi-line instruction blocks stay clean:

```python
instructions = prompt("""\
    You are the team's workspace assistant.
    Answer from the internal docs and cite the page you used.
    - If the docs don't cover it, say so and suggest who to ask.
""")
```

With the indentation stripped, the model reads:

:::prompt[Workspace assistant instructions]{role="system"}
You are the team's workspace assistant.
Answer from the internal docs and cite the page you used.
- If the docs don't cover it, say so and suggest who to ask.
:::

### Long conversations

`compaction` keeps a long chat or tool run inside the model's context window. It is off by default. Turn it on for one agent, or for every agent with `AI_SDK_COMPACTION`:

```python
class SupportAgent(Agent):
    compaction = True

class ResearchAgent(Agent):
    compaction = {"context_window": 200_000, "model": "gpt-4.1-nano"}
```

Before each model call, Haystack's `CompactionHook` estimates the conversation's size. Once it passes `compact_at` of `context_window`, two steps bring it down to `compact_to`:

1. Old, bulky tool results are replaced with a short placeholder. The latest step's results stay.
2. If that is not enough, the oldest turns are summarised with `model`, or with the agent's own model when `model` is unset.

| Key | Default | Purpose |
| --- | --- | --- |
| `context_window` | `128_000` | The model's context window, in tokens |
| `compact_at` | `0.7` | The fraction of the window that triggers compaction |
| `compact_to` | `0.4` | The fraction of the window to compact down to |
| `model` | `None` | A cheaper model for the summaries, built with the agent's `llm` factory |

Compaction changes only what the model is sent. The thread's stored history keeps every message, so the chat UI still shows them all. It applies to streamed chat turns, durable runs, `Agent.run()` and subagents. Unlike `max_history`, which drops old messages, compaction keeps their substance in a summary.

---

## Adapters: Stream and Run

An agent exposes two adapter hooks. You implement them; the SDK uses them.

- **`get_pipeline_adapter(thread_id, user)`**: returns a `Stream` for streaming chat. `Agent.as_view()` calls this.
- **`get_run_adapter(thread_id, user)`**: returns a `Run` for non-streaming calls. `Agent.run()` calls this (title generation, structured extraction, background jobs). The default wraps the agent's own generator (`get_llm()`); override it only for something else.

:::note
Both have defaults that use the agent's `llm`, `tools` and limits. Override them only for another pipeline or generator.
:::

See the [Protocols guide](../serving/protocols.md) for the full `Stream` and `Run` API.

---

## Tools

Tools let the model call your Python functions. The SDK expects Haystack `Tool` objects. It derives the model's tool schema from them.

### Class-level tools

`Agent.get_tools()` runs every callable in the class-level `tools` list, passing context kwargs. Each provider may return one tool or a list:

```python
# your_app/tools.py
from haystack.tools import Tool

def get_datetime() -> dict:
    """Return the current date and time."""
    ...

def get_today(**kwargs) -> Tool:
    """Current date and time tool."""
    return Tool(
        name="get_today",
        parameters={},
        description="Get current date and time",
        function=get_datetime,
    )
```

```python
# your_app/agents.py
class MyAgent(Agent):
    ...
    tools = [get_today, get_memory_files]
```

Providers receive context about the current request:

```python
def get_memory_files(thread_id="", user_id="", **kwargs) -> Tool:
    """List files attached to the current thread."""
```

### Multi-agent swarms

A single agent can delegate sub-tasks to a team of subagent agents. Any `Agent` subclass can declare a crew with the `agents` class attribute:

```python
class CalendarAgent(Agent):
    """Finds free slots in the team calendar."""
    name = "Calendar"
    model = settings.AI_SDK_DEFAULT_MODEL
    hidden = True          # worker-only: never listed in the registry
    tools = [find_free_slots_tool]
    instructions = prompt("You manage the team calendar. ...")


class TicketLookupAgent(Agent):
    name = "Ticket Lookup"
    model = settings.AI_SDK_DEFAULT_MODEL
    hidden = True
    tools = [search_tickets_tool]
    instructions = prompt("You look up tickets in the issue tracker. ...")


class WorkspaceCoordinatorAgent(Agent):
    name = "Workspace Coordinator"
    model = settings.AI_SDK_DEFAULT_MODEL
    agents = [CalendarAgent, TicketLookupAgent]  # the crew
    instructions = prompt("You are the team's workspace coordinator. Delegate calendar and ticket tasks. ...")
```

When the coordinator builds its tools, each subagent becomes a tool the coordinator can call to delegate a sub-task:

- The subagent runs its own agent loop, with its own generator, tools and system prompt. Its final message goes back to the coordinator as the tool output. Subagents keep no state between calls. Only the coordinator's text streams to the client; the subagent's tool calls stream too (see [Observability](#observability)).
- The tool schema is a single `task` parameter. The SDK instructs the coordinator to delegate with a self-contained task description.
- The SDK derives subagent tool names from the subagent display name (slugified) and dedupes them on collision by appending the first 6 hex characters of the agent id (`_a1b2c3`).
- The SDK skips subagents the user lacks `VIEW_AGENT` permission on.
- The SDK detects cyclic crews (A delegates to B, B back to A) at build time and skips the back-edge.
- The coordinator's `get_system_prompt()` appends an `Available subagents:` roster.

The tool `WorkspaceCoordinatorAgent` gets for `TicketLookupAgent`, which sets no `description`:

:::tool
```json
{
  "name": "ticket_lookup",
  "description": "Delegate this task to Ticket Lookup.",
  "parameters": {
    "type": "object",
    "properties": {
      "task": {
        "type": "string",
        "description": "A self-contained description of the task to delegate to this subagent. Copy the user's request verbatim, do not paraphrase, autocorrect, or expand it."
      }
    },
    "required": ["task"]
  }
}
```
:::

A subagent with a `description` gets that as the tool's description instead.

### Subagent settings

Wrap an entry in `SubAgent` to set how the coordinator uses it:

```python
from django_ai_sdk import Agent, SubAgent


class WorkspaceCoordinatorAgent(Agent):
    name = "Workspace Coordinator"
    model = settings.AI_SDK_DEFAULT_MODEL
    agents = [
        SubAgent(
            agent=CalendarAgent,
            description="Use this when the user asks about free time or meetings.",
            max_tool_calls=10,
        ),
        TicketLookupAgent,
    ]
```

| Field | Default | Effect |
| --- | --- | --- |
| `agent` | required | An `Agent` class or instance, or a string: a registered agent's id or `name`, or a runtime agent's id |
| `description` | `""` | The delegation tool's description and the subagent's line in the `Available subagents:` roster. Empty keeps the subagent's own `description` |
| `max_tool_calls` | `None` | The most tool calls the subagent makes per delegated task. `None` keeps the subagent's own `max_tool_calls` |

A plain entry, such as `TicketLookupAgent` or `"ticket-lookup-id"`, works as `SubAgent(agent=...)` with these defaults. The SDK skips a string that names no agent and logs a warning. A subagent named by a string is not in the roster: its tool description introduces it.

### Subagents from the database

A runtime agent's own subagents are stored on its row, in `subagents` (see [Runtime-configured agents](../serving/views-and-routing.md#runtime-configured-agents)). The string form also works in code: `SubAgent(agent=str(row.id))`.

A `RuntimeAgent` is built from its `AgentSettings` row, so it also joins a crew as an instance. Override `get_agents(user)` to load the rows for the turn:

```python
from django_ai_sdk.agents.config import get_runtime_agent_class
from django_ai_sdk.agents.models import AgentSettings


class CoordinatorAgent(RuntimeAgent):
    async def get_agents(self, user=None):
        rows = AgentSettings.objects.filter(slug__in=["hr", "it"], active=True)
        return [get_runtime_agent_class(row.agent)(row) async for row in rows]
```

Each row is its own subagent: the SDK tells instances apart by their `agent_id`, and skips a row that is not `active`. The permission check, the cycle guards and tool naming work as for classes. The `Available subagents:` roster lists `self.agents` only; a subagent from `get_agents` introduces itself through its tool description.

Subagents are ordinary `Agent` subclasses with `hidden = True`. They keep the `name`/`description`/`model`/`tools`/`instructions` attributes, so they only need a `tools` list and an instructions prompt:

```python
class MySubagent(Agent):
    name = "My Subagent"
    description = "What it does"
    model = settings.AI_SDK_DEFAULT_MODEL
    hidden = True
    tools = [my_tool]
    instructions = prompt("You are a subagent. Complete delegated tasks concisely.")
```

Each `Agent` sets its own guardrails. A subagent caps its own loop with `max_agent_steps` and `max_tool_calls` (through `ToolCallBudgetHook`), both defaulting to `6`. `max_tool_calls = None` disables the cap. `SubAgent(max_tool_calls=...)` replaces the subagent's cap for one coordinator. The coordinator's `ToolAgentConfig` (`max_agent_steps`, `max_tool_calls`) caps its own turn the same way. See the demo [`app/studio/agents/workspace_coordinator.py`](https://github.com/django-ai-sdk/studio/tree/main/app/studio/agents/workspace_coordinator.py) (coordinator with two subagents) and [`app/studio/agents/deep_research.py`](https://github.com/django-ai-sdk/studio/tree/main/app/studio/agents/deep_research.py) (web-research worker using `duckduckgo-api-haystack` and `trafilatura`).

### Budgets

Every run gets the agent's budgets from `default_hooks(agent)`, which adds Haystack's budget hooks (Haystack 3.6, experimental) next to the SDK's own:

| Attribute | Hook | What happens at the limit |
| --- | --- | --- |
| `max_agent_steps` | Haystack's `max_agent_steps` | The run stops with `exit_reason="max_agent_steps"` |
| `max_tool_calls` | `ToolCallBudgetHook` (SDK) | Total tool calls across all tools. Further calls are skipped and the tools are taken from the next step, so the model answers |
| `tool_budgets` | `ToolBudgetHook` | Per tool: `{"web_search": 3, "*": 10}`. A call over budget gets an error result saying the budget is used up |
| `max_total_tokens` | `TokenBudgetHook` | The run stops before the next model call with `exit_reason="token_budget_exceeded"` |
| `remind_within_steps` | `StepBudgetReminderHook` | Over the last N steps the model gets a `<system-reminder>` with the steps left |
| `backup_answer` | `BackupAnswerHook` | A run that stopped on `max_agent_steps` or the token budget gets one extra call, without tools, that writes the answer from what was gathered |

All but `max_agent_steps` and `max_tool_calls` are off by default, so existing agents behave as before. The token budget counts the usage the model reports for the run, the same `token_usage` the tracer records, and only the agent's own model calls (not subagents or tools). `AI_SDK_MAX_TOTAL_TOKENS` sets a default for agents that leave `max_total_tokens` at `None`; `0` or unset turns it off. `backup_answer` builds the backup call's generator with `get_llm()`.

```python
class Researcher(Agent):
    max_agent_steps = 8
    max_tool_calls = 12
    tool_budgets = {"web_search": 4}
    max_total_tokens = 200_000
    remind_within_steps = 2
    backup_answer = True
```

### Observability

`LogToolCallsHook` (a `before_tool` hook) logs every tool call an agent makes, so you can confirm delegation from the server console even when the frontend doesn't render tool events:

```python
config = ToolAgentConfig(..., hooks={"before_tool": [LogToolCallsHook()]})
```

The two swarm agents in the [studio demo](https://github.com/django-ai-sdk/studio) wire it into both the coordinator and (through `build_subagent`) each subagent, so you'll see lines like these:

::::trace[A delegation in the server console]
:::step[Armed subagent tool 'ticket_lookup' ...]{icon="wrench"}
:::

:::step[Tool call: ticket_lookup args={...}]{icon="square-terminal"}
The coordinator delegating.
:::

:::step[Tool call: search_tickets args={...}]{icon="square-terminal"}
The subagent running its own tool.
:::
::::

Streaming clients receive `tool_call_start` / `tool_input` / `tool_output` SSE events for the coordinator's own calls and for the subagent's calls. Subagent tool events stream by default; set `stream_subagent_tools=False` on the coordinator's `ToolAgentConfig` to turn them off. The subagent's own text never streams. The SDK stores those events in the conversation history in the order the calls start, so the stored history matches the streamed one and subagent tool activity survives a page reload.

### Overriding `get_tools()`

For full control, override `get_tools()` on your agent. The default implementation combines:

1. Class-level `tools` providers
2. Integration tools (`integrations` list, resolved through the integrations registry)
3. Artifact submission tools (`artifacts` list)
4. Subagent agent tools (`agents` list, one `ComponentTool` per subagent)

```python
class MyAgent(Agent):
    async def get_tools(self, thread_id="", user=None):
        tools = await super().get_tools(thread_id=thread_id, user=user)
        tools.append(await self.get_custom_tool(thread_id))
        return tools
```

### Tools for uploaded files, and required tools

Two hooks answer two questions:

| | `get_attachment_tools(thread_id)` | `get_run_required_tools(messages)` |
| --- | --- | --- |
| Answers | Which tools *can* the model use? | Which of those *must* it have called before it answers this turn? |
| Returns | `Tool` objects, added to the toolset by `get_tools()` | Tool names |
| Decided | Per thread: a file uploaded three turns ago is still reachable | Per turn, from this turn's messages |
| Default | `ask_image`, when the agent takes uploads and a vision agent is set | `[]` |

`required_tools` (a class attribute) lists names that are required on every run; `get_run_required_tools()` adds names for one turn.

The SDK does not run a required tool for you. The model supplies the arguments, so the model calls it. When the model tries to answer without having called a required tool, the SDK tells it to call the tool now and gives it another turn. That happens at most twice per run.

:::caution
The SDK ignores a required name the run has no tool for, so a tool you require must also be added (`tools = [...]` or `get_attachment_tools()`).
:::

For example, always read an attached PDF with your own tool:

```python
class MyAgent(Agent):
    required_tools = ["get_today"]

    def get_attachment_tools(self, thread_id):
        # Keep ask_image, add a PDF reader for this thread's files.
        return [*super().get_attachment_tools(thread_id), read_pdf_tool(thread_id)]

    def get_run_required_tools(self, messages):
        last = next((m for m in reversed(messages) if m.role == "user"), None)
        if last and any(a.media_type == "application/pdf" for a in last.attachments):
            return ["read_pdf"]
        return []
```

To give the model a file's content without any tool call, override `format_attachment()` instead. Its text goes straight into the context line of the attachment.

### Integration tools

Declare `integrations = ["linear", "weather"]` and every tool that integration exposes reaches the model. Tools are namespaced (`linear_list_issues`) so unrelated integrations never collide. Unauthorized users' tools never reach the model. See the [Integrations guide](integrations.md).

### Artifact tools

Agents can submit structured results as artifacts. Each `ArtifactSchema` subclass in the `artifacts` list becomes a submission tool the model can call during a turn:

```python
from typing import ClassVar

from django_ai_sdk.artifacts.schemas import ArtifactModel, ArtifactSchema, ArtifactType


class ReleaseData(ArtifactModel):
    code: str
    label: str | None = None


class ReleaseTag(ArtifactSchema):
    artifact_type: ClassVar[ArtifactType] = ArtifactType.SNIPPET
    system_prompt_hint: ClassVar[str] = "Use it to show the release tag the user can copy."
    data: ReleaseData
```

`artifact_type` picks the frontend component that renders it, so it is one of the shipped `ArtifactType` values. The tool's arguments are the single `data` field, validated by its model.

```python
class MyAgent(Agent):
    artifacts = [MyArtifact]
```

### Artifacts after a tool

`tool_artifacts` shows an artifact every time a tool runs, without the model calling the artifact tool. It is keyed by tool name, so it also works for tools you didn't write (package or hidden tools):

```python
from django_ai_sdk.artifacts import FileArtifact, ToolArtifact
from django_ai_sdk.memories.models import EntryDocument
from django_ai_sdk.memories.tools import get_thread_file


async def looked_up_file(arguments, result, thread_id):
    # Artifact data from the tool call, or None for no artifact this time.
    doc = await EntryDocument.objects.filter(
        id=arguments["document_id"], memory__thread_files__id=thread_id
    ).afirst()
    return {"files": [get_thread_file(doc, thread_id)]} if doc else None


class MyAgent(Agent):
    tool_artifacts = {"lookup_file": ToolArtifact(FileArtifact, looked_up_file)}
```

When the stream sees the tool's result, the builder gets the tool's arguments and its result (a returned list or dict comes back as one). The SDK then stores the artifact and streams it right after the result as its own `artifact_*` tool part. The frontend renders it with the component it already has, and the SDK saves it with the message. The model only gets the tool's own result. The SDK logs and skips data the artifact rejects. Only streamed chats show it, and only from the agent that streams the chat: on a subagent it never fires, while the agent that streams fires it for its subagents' tools too. The artifact is stored on the thread, so a chat without a stored thread shows none. In `Agent.run()` the tool runs as usual. It works for any tool of the run: your own, package, MCP or RAG tools, including ones your `get_pipeline_adapter` adds after `get_tools()`.

A builder can also return a `BuiltArtifact` with files to store with the artifact, as the [image generation](images.md) tool does.

### Tool receipts

When [oversight](../oversight/oversight.md) withholds an answer, the SDK drops every tool call's arguments and result with it, because they could reveal what was withheld. A tool that starts something durable, such as a workflow run or a payout claim, can declare the keys of its result that identify it, its receipt. Those keys are kept, so the chat can still show the run and the person does not start a second one:

```python
from django_ai_sdk import with_receipt

start_run_tool = with_receipt(
    Tool(name="start_workflow_run", ...), "run_id", "workflow_id", "workflow", "status"
)
```

`with_receipt(tool, *keys)` sets `tool.receipt_keys` and returns the tool; setting the attribute yourself works the same. The result must be a dict (or its JSON).

:::details[How the receipt's values are screened]
The SDK keeps the declared keys but screens their values. It keeps only whole numbers and short id-like strings (letters, digits, `_ . : -`, up to 128 characters), and none that the built-in personal data or secret patterns find (an IBAN, an API key, or a kind you registered with `register_pii_kind`). It leaves anything else out. The stored call and its released card get `{**receipt, "withheld": true}` as the result. Arguments stay dropped. A failed call keeps nothing. The SDK reads receipts from the streaming agent's tools and its subagents', at any depth (`Stream`).
:::

---

## Retrieval-augmented generation (RAG)

RAG connects documents stored in memories to your agent. The `RAGProvider` caches pipelines per agent and memory and exposes a per-memory retrieval tool for the model to call.

### Enabling RAG

:::steps
1. Set `rag_provider = RAGProvider()` on the agent.
2. Override `get_rag_queryset()` to return the documents to index.
3. Implement `get_rag_pipeline()` (or one of the named variants) to return a RAG pipeline.
4. Link memories to threads. `get_rag_tools()` builds one tool per active memory.
:::

```python
from django_ai_sdk.memories.models import Entry
from django_ai_sdk.rags import (
    BM25QueryExpanderRAG,
    BM25QueryExpanderRAGConfig,
    QdrantBM25HybridRAG,
    QdrantBM25HybridRAGConfig,
)
from django_ai_sdk.rags.provider import RAGProvider

class MyAgent(Agent):
    rag_provider = RAGProvider()

    async def get_rag_queryset(self, memory_id=None):
        if memory_id:
            return Entry.objects.filter(memory_id=memory_id)
        return Entry.objects.all()

    async def get_rag_pipeline(self, memory_id=None):
        documents = await self.get_rag_documents(memory_id)
        if not documents:
            return None
        return BM25QueryExpanderRAG(
            documents=documents,
            config=BM25QueryExpanderRAGConfig(top_k=5, n_expansions=4),
        )
```

### Pipeline variants

| Variant | Retrieval |
| --- | --- |
| `BM25QueryExpanderRAG` | BM25 keyword retrieval with query expansion |
| `ChromaDBQueryExpanderRAG` | Dense embedding retrieval with ChromaDB |
| `QdrantBM25HybridRAG` | Hybrid SPLADE + BGE embeddings with RRF, stored in Qdrant |

Override `get_rag_pipeline()` to return one of the variants. You can factor each into its own method, for example `get_rag_pipeline_qdrant()`, and call it from `get_rag_pipeline()`. The base method returns `None`, which disables RAG.

### Lifecycle

- **Warm up.** `Agent.warmup(agent, memory_id)` pre-builds and caches pipelines.
- **Reindex.** `Agent.reindex(agent, memory_id, force_rebuild)` rebuilds indexes (persistent backends like Qdrant delete and recreate).
- **Clear cache.** `Agent.clear_rag_cache(agent)` drops cached pipelines.
- **CLI.** `python manage.py warmup_rag --agent <name>` warms up from the command line (see the [CLI guide](../operations/cli.md)).

### Citations

The SDK streams retrieved sources back as numbered citations. `get_citation_registry()` returns a fresh per-turn registry, and `citation_formatter_class` controls how sources are rendered for the model. The `DefaultCitationFormatter` numbers sources so the model can reference them inline.

---

## Storage

Conversations live in threads of messages. Two storage adapters ship with the SDK:

- `MemoryStorageAdapter`: in-memory, useful for tests and prototypes
- `DbStorageAdapter`: persists through the Django ORM

:::note
`MemoryStorageAdapter` is in-memory only. Use `DbStorageAdapter` whenever conversations must survive a restart.
:::

`get_storage_adapter(thread_id)` finds the adapter that holds a thread by querying all registered adapters, and returns that instance. It falls back to the agent's configured `storage_adapter`.

```python
class MyAgent(Agent):
    storage_adapter = DbStorageAdapter
```

Set `storage_adapter` (or `storage`; `storage_adapter` wins when both are set) to choose the adapter. It defaults to `MemoryStorageAdapter`.

---

## Structured output

`Agent.run()` returns a Pydantic model when a `response_format` is set:

```python
from pydantic import BaseModel

class Movie(BaseModel):
    title: str
    year: int

class MyAgent(Agent):
    response_format = Movie

    async def get_run_adapter(self, thread_id=None, user=None):
        return Run(generator=self.get_llm())

# agent.run(messages) -> Movie | str
```

Pass `response_format=None` explicitly to `run()` to disable structured output for a single call.

A reply without text raises `EmptyStructuredReplyError`, see
[Structured output](../manual/generators.md#structured-output).

`run()` also takes `tools` (default `False`). Pass `tools=True` and the agent resolves
its own `get_tools()` and runs them to completion headless: no streaming, one call in,
one final answer out. Resolving tools reaches every configured integration, so leave
it off for one-shot calls (title generation, structured extraction, a workflow step)
that need no tools.

With a `response_format` as well, the tools run first and `run()` returns the model
instead of text. See
[Structured output from a tool loop](../manual/generators.md#structured-output-from-a-tool-loop).

`get_run_adapter()` must return a `Run`; anything else raises `TypeError`. See
[Headless tool runs](../manual/stream-and-run.md#headless-tool-runs) for the details
and a diagram. The agent's own `max_agent_steps` and `max_tool_calls` cap the run.

---

## Oversight

With the [oversight](../oversight/oversight.md) app installed, the SDK checks and records every turn that an agent with a policy runs through the SDK's entry points, under that policy: chat, `run()`, the HTTP run endpoints and workflow steps alike ([the paths it does not guard](../oversight/oversight.md#limitations)).

```python
from django_ai_sdk.errors import Blocked


class SupportAgent(Agent):
    oversight = SupportPolicy          # a Policy subclass, or a registered policy's name

    async def get_oversight(self, *, channel, user, **kwargs):
        # Optional: choose per channel or per user. Returns `oversight` by default.
        signed_in = getattr(user, "is_authenticated", False)
        return self.oversight if signed_in else PublicSupportPolicy


try:
    answer = await agent.run(messages, user=request.user, channel="api")
except Blocked as blocked:
    answer = blocked.message           # the policy's text for the person asking
```

[The manual](../manual/oversight.md#agents-and-runs) documents `oversight`, `get_oversight()`, `run(channel=..., oversight=...)` and `Blocked`. [The guide](../oversight/oversight.md#every-sdk-entry-point-is-a-turn) covers what a turn checks, how nested runs and subagents join it, and what an override of `run()` must do to stay checked.

---

## Permissions

Each agent declares `permissions`: classes that gate operations like `CHAT`, `VIEW_THREAD`, and `USE_INTEGRATION`. The [studio demo](https://github.com/django-ai-sdk/studio) shows per-domain overrides:

```python
# settings.py
AI_SDK_PERMISSIONS = {
    "memory": ["apps.memories.permissions.AllowAnonymousMemoryPermission"],
    "thread": ["apps.agents.permissions.DemoThreadPermission"],
}
```

`Agent.as_view()` and `Agent.history()` check permissions before doing anything and raise `PermissionDenied` when the user lacks access. See the [Views and Routing guide](../serving/views-and-routing.md) for wiring.

---

## Files

Set `file_upload = True` to accept file uploads on threads. Leaving it `False` rejects uploads to the agent's threads with a `PermissionDenied`. Each `FilePipeline` pairs a processor, such as `TextFileProcessor`, with optional transforms, including LLM extraction agents, that run over the uploaded file:

```python
class MyAgent(Agent):
    file_upload = True
    file_pipelines = [
        FilePipeline(
            TextFileProcessor(),
            transforms=[DocumentExtractionTransform(DocumentExtractionAgent())],
        ),
    ]
```

See the [Files reference](../manual/files.md) for the shipped processors (Text, CSV, JSON, Docx, Pptx, Xlsx), transforms, the upload/processing lifecycle, and upload settings (`AI_SDK_MAX_UPLOAD_SIZE`, `AI_SDK_ALLOWED_FILES`, `AI_SDK_MEMORY_FILE_PIPELINE`).

---

## Suggestions

Set `suggestion_generator` to stream follow-up questions after the assistant's reply:

```python
from django_ai_sdk.adapters.suggestions import DefaultSuggestionGenerator

class MyAgent(Agent):
    suggestion_generator = DefaultSuggestionGenerator
```

---

## Reference agents

The demo project ships seven agents in [`app/studio/agents/`](https://github.com/django-ai-sdk/studio/tree/main/app/studio/agents/), each showing a different pattern:

| Agent | Pattern |
| --- | --- |
| `WorkspaceAssistantAgent` | Full-featured agent: RAG, tools, integrations, citations, suggestions, files |
| `WorkspaceCoordinatorAgent` | Coordinator and hidden subagents (`agents = [...]`) |
| `DeepResearchAgent` | Coordinator and hidden web-research subagent |
| `DefaultRuntimeAgent` | Base for DB-configured runtime agents |
| `WorkspaceAgent` | Artifact-based workspace workflows |
| `DocumentExtractionAgent` | Structured extraction used inside file pipelines |
| `ResearchPlannerAgent` | Hidden web-research worker (search and fetch tools) |

Browse them in the repository for working examples of everything in this guide.
