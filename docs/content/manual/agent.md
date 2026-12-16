---
title: Agent
sidebar:
  order: 102
---

The `Agent` class: what it configures and which hooks the SDK calls.

:::note
To build an app, see the [Agents guide](../agents/agents.md). This page is the internal reference.
:::

## Responsibilities

The `Agent` is the coordinator. It:

- Declares the model setup: `name`, `model`, `instructions`
- Picks a protocol handler and a storage adapter
- Provides the adapter hooks that build `Stream` and `Run`
- Has lifecycle hooks for RAG warmup, citations and suggestions

## Configuration

The main class attributes are below. The [Agents guide](../agents/agents.md) has the full table.

| Variable | Default | Purpose |
| --- | --- | --- |
| `name` | None | Display name |
| `model` | `None` | Model identifier passed to the generator |
| `llm` | `openai_responses_chat` | Generator factory, assigned uncalled |
| `llm_kwargs` | `None` | Vendor generation parameters for that factory |
| `instructions` | built-in prompt | System prompt, built with `prompt()` |
| `protocol` | `VercelProtocolHandler` | Wire-format handler class |
| `storage_adapter` | `MemoryStorageAdapter` | Fallback storage class |
| `tools` | `[]` | Class-level tool providers |
| `integrations` | `[]` | Integration names whose tools reach this agent |
| `artifacts` | `[]` | `ArtifactSchema` subclasses exposed as submission tools |
| `rag_provider` | `None` | `RAGProvider` instance for RAG |
| `memories` | `[]` | Default connected memories |
| `max_history` | `None` | Cap on messages sent to the model |
| `compaction` | `None` | Compact long conversations before each model call; `None` uses `AI_SDK_COMPACTION`. See [Long conversations](../agents/agents.md#long-conversations) |
| `response_format` | `None` | Pydantic model for structured `run()` output |
| `structured_output_retries` | `2` | Correction turns for a structured reply that does not fit; `0` turns them off |
| `title_generation` | `True` | Auto-generate thread titles |
| `oversight` | `None` | Oversight policy: a `Policy` subclass, a name, `None` (`DEFAULT_POLICY`) or `False`; see [Oversight](oversight.md#agents-and-runs) |
| `permissions` | `None` | Permission classes gating operations; `None` or `[]` uses the `agent` domain default |
| `warmup_on_init` | `False` | Warm up RAG on instantiation |
| `hidden` / `abstract` | `False` | Registry behavior flags |

`Agent.__init__` instantiates `self.protocol()` into `self.protocol_handler`.

## Per-turn instructions

`get_system_prompt()` is the agent's fixed prompt: the agent-info endpoints show it and oversight fingerprints it. For text that depends on the user or the thread, such as what the agent remembers about the user, override `get_turn_instructions(thread_id, user)`. It is async, so it can read the database, and it returns `""` by default.

```python
class SupportAgent(Agent):
    instructions = "You help Acme customers with their orders."

    async def get_turn_instructions(self, thread_id="", user=None) -> str:
        if user is None or not user.is_authenticated:
            return ""
        plan = await Subscription.objects.filter(user=user).values_list("plan", flat=True).afirst()
        return f"The customer is on the {plan or 'free'} plan."
```

Each turn sends `await get_turn_prompt(thread_id, user)`: the system prompt, a blank line, then the turn's instructions. The default chat pipeline, `run()` without a `system_prompt`, and a delegated subagent all use it. An exception in `get_turn_instructions` fails the turn.

## Adapter hooks

The SDK calls two adapter hooks. By default, `get_pipeline_adapter` returns a `Stream` over a `ToolAgent` built from the agent's generator, tools and prompt. `get_run_adapter` returns `Run(generator=self.get_llm())` by default and must return a `Run`.

| Hook | Returns | Used by |
| --- | --- | --- |
| `get_pipeline_adapter(thread_id, user)` | `Stream` | `Agent.as_view()` (streaming chat) |
| `get_run_adapter(thread_id, user)` | `Run` | `Agent.run()` (titles, extraction, jobs) |

```python
async def get_pipeline_adapter(self, thread_id=None, user=None):
    generator = self.get_llm()
    citation_registry = self.get_citation_registry()
    tools = [
        *await self.get_turn_tools(thread_id=thread_id or "", user=user),
        *await self.get_rag_tools(
            thread_id or "",
            citation_registry=citation_registry,
            citation_formatter=self.get_citation_formatter(),
            user=user,
        ),
    ]
    tool_agent = ToolAgent(
        config=ToolAgentConfig(
            model=self.get_model(),
            system_prompt=await self.get_turn_prompt(thread_id or "", user),
            tools=tools,
            max_agent_steps=self.max_agent_steps,
            hooks=default_hooks(self),
        ),
        generator=generator,
    )
    return Stream(
        pipeline=tool_agent.pipeline(),
        generator=generator,
        storage_adapter=await self.get_storage_adapter(thread_id),
        citation_registry=citation_registry,
    )
```

The default `get_pipeline_adapter()` is this Stream over a `ToolAgent` with `get_llm()`, the agent's tools, its RAG tools, a per-turn citation registry and its limits. Override it for another pipeline, and keep `max_agent_steps` and `hooks=default_hooks(self)` (from `django_ai_sdk.agents.tool_agent`): without them the step limit and the budgets (see [Budgets](../agents/agents.md#budgets)) do nothing.

## Storage resolution

`get_storage_adapter(thread_id)` asks every registered adapter for the thread and returns a bound instance. If no adapter has the thread, it uses the agent's `storage_adapter`. See [Storage](storage.md).

## Tool assembly

`get_tools(thread_id, user)` combines, in order:

1. Class-level `tools` providers, each called with `thread_id` and `user` keyword arguments
2. Integration tools from the `integrations` list
3. Artifact submission tools from `artifacts`
4. Subagent tools from the `agents` list, one `ComponentTool` per subagent

`get_turn_tools(thread_id, user)` is what a turn hands the model: `get_tools()`, then `load_skill` and `read_skill_file` when the agent has [skills](../agents/skills.md).

`get_rag_tools(thread_id, user)` appends one retrieval tool per active memory when `rag_provider` is set. See [RAG](rag.md).

## Subagent delegation

::image[Subagent Flow]{src="../images/graphs/subagent_flow.svg" caption="A coordinator delegating tasks to its subagents."}

`agents = [SubagentA, SubagentB]` on an `Agent` turns each subagent into a Haystack `ComponentTool` the coordinator can delegate to. The list holds `Agent` subclasses or instances, id or name strings, or `SubAgent(agent=..., description=..., max_tool_calls=...)` specs; a plain entry is `SubAgent(agent=entry)`. A `RuntimeAgent` adds the specs stored in its row's `subagents`. A `RuntimeAgent` needs its `AgentSettings` row, so it goes in as an instance, usually from `get_agents(user)`. `hidden = True` on a subagent is a convention, and the SDK does not enforce it.

- `get_agents(user)` returns the subagents for this turn: `self.agents` by default. Override it to pick them per user or load them from the database.
- `get_agent_tools(thread_id, user)` builds them, per entry of `get_agents(user)`. `resolve_subagent()` first turns a string into a registered class (by id, then `name`) or an active runtime agent (by id); a string that matches nothing is skipped with a warning, and a runtime agent instance whose row is not `active` is skipped too. Then:
  1. **Cycle guard, declaration-level.** Skip the coordinator itself and any subagent already seen this call. `subagent_key()` tells them apart: a class by its path, an instance by its `agent_id`, so two `RuntimeAgent` rows are two subagents and a row is never its own subagent.
  2. **Permission check.** `AgentService.has_perms(user, Operation.VIEW_AGENT, agent=entry)`. On `PermissionDenied` it skips the subagent instead of failing the whole tool list.
  3. **Build it.** `build_subagent(entry, thread_id, user, max_tool_calls=spec.max_tool_calls)` returns `(HaystackAgent, Agent)`, or `None` for a cyclic graph (see below). The `Agent` is the SDK agent, and its policy guards the delegation.
  4. **Name the tool.** `subagent_tool_name(entry)` slugifies the display name. On a collision it appends a short suffix from the colliding class's `agent_id`, such as `research_planner_7f3a2c`. `get_rag_tools()` uses the same pattern for a memory tool name collision.
  5. **Wrap it** as a `ComponentTool` with a single `task` string parameter. Its description is the spec's `description`, else the subagent's, else `Delegate this task to <name>.`. The coordinator delegates a task, it does not call the subagent's tools remotely.
- `build_subagent(cls_or_agent, thread_id, user)` in `django_ai_sdk.agents.subagent` instantiates a class (an instance is used as is) and builds the subagent with its own generator, tools and prompt, plus a `task` user variable. It has a second cycle guard: a `ContextVar` that tracks the chain of subagents (by `subagent_key()`) being built on this asyncio task. This guard catches a graph cycle the declaration-level check misses, such as A delegating to B and B delegating to A several hops apart. Loop limits and hooks come from `default_hooks(subagent)` in `agents/tool_agent.py`. It always adds `LogToolCallsHook`, adds `ToolCallBudgetHook` with the `max_tool_calls` passed in, else `subagent.max_tool_calls`, when that is set (default `6`, `None` disables the cap), and sets `max_agent_steps=subagent.max_agent_steps` (default `6`). [`Agent.run(tools=True)`](stream-and-run.md#headless-tool-runs) uses the same function for a headless run, so a subagent class gets the same limits when it is delegated to live and when it runs by itself. A `FinalResponseHook` (`after_run`) asks for a written response when the loop ended without one. When the subagent runs, `run_with_oversight` adds the oversight hooks, and oversight's finish runs after `FinalResponseHook`, so finish judges the written response.
- `outputs_to_string` turns the subagent's response into the tool output. [Handoff output](#handoff-output) describes what it contains and how the SDK recovers a run that was cut short. Only the coordinator streams *text*. The subagent's tool calls and results stream to the client through `stream_subagent_tools` (on by default) and are persisted in the conversation history. `SubagentStreamFilter` forwards only tool chunks, in the order they happen.
- The coordinator's `get_system_prompt()` appends an `Available subagents:` roster of the classes and instances in `self.agents`, with a spec's `description` when it has one. Subagents named by a string, and those that only `get_agents(user)` returns, are not in it: their tool descriptions introduce them.

The tool for a subagent named Research Planner, as `get_agent_tools()` builds it. The description is the subagent's `description`, or `Delegate this task to <name>.` without one (the class name when it has no `name`):

:::tool
```json
{
  "name": "research_planner",
  "description": "Delegate this task to Research Planner.",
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

### Handoff output

The SDK builds the coordinator's tool output from the subagent's **whole
conversation**, not only its last message, so the results survive when a
subagent runs out of budget or steps *after* doing the work.

`subagent_response()` (`django_ai_sdk/agents/subagent.py`) returns one of:

1. **The response.** This is the subagent's final written answer, which names
   its own sources.
2. **A digest.** Only when there is no response, it lists each call the
   subagent made with the gathered result, under `"The run was cut short before
   a response was finished."`. The coordinator then presents the results as
   partial instead of as a finished answer. `AI_SDK_SUBAGENT_DIGEST_LIMIT` caps
   the digest (default `6000` characters, `0` disables). The limit is shared
   across all results, so one large page cannot push out the rest.

Before it falls back to the digest, `FinalResponseHook` makes **one LLM call
without tools** that asks the subagent to write its response from what it
already gathered. The call runs once and only on that path. If it fails, the SDK uses the digest and does
not raise the error. It adds `FINAL_PROMPT` (`django_ai_sdk/agents/subagent.py`)
as a user message:

:::prompt[FINAL_PROMPT]{role="user" open="false"}
You are not able to continue due to agent limitations.
Write your final response now, from what you have already gathered above.
Do not ask for more tools.
:::

`ToolCallBudgetHook` *answers* a call it refuses. The pending
`assistant(tool_calls)` message stays, each call gets a stub `tool` result, and
no tool runs. The client sees the call resolve.

### Attribution

Every stored tool call records who ran it, so the coordinator's own tool calls
stay apart from its subagents' calls:

| Key on the stored `tool_call` | Meaning |
| --- | --- |
| `handoff` | The coordinator delegating **to** the named subagent. |
| `agent` | A tool the named subagent called **itself** (`search_web`, …). |
| neither | An ordinary tool the coordinator called directly. |

`SubagentStreamFilter` tags each chunk it forwards with the subagent's name, as
`django_ai_sdk.subagent` in `StreamingChunk.meta`. `Stream` reads that tag and
the handoff tool names it finds in the pipeline, and `StreamWriter` writes both
onto the tool call. Both keys are optional, so history written before they
existed still loads.

This attribution is by name, on stored tool calls, for display. It is separate
from the tracing span's `agent_id` and `agent_name` columns, see
[Subagents in a trace](tracing.md#subagents-in-a-trace). Those columns are
keyed by id.

:::details[The same keys in the browser]
The browser gets the same keys. The Vercel handler sends them as AI SDK
provider metadata on `tool-input-start` and `tool-input-available`, and the
client stores them as `callProviderMetadata`. That value stays through the
transition to `output-available`, so a tag on the call start labels the call
until it finishes:

```json
{ "providerMetadata": { "sdk": { "agent": "Research Planner" } } }
```

`from_chat_messages` sends it again as `callProviderMetadata`, so the label stays
after a page reload. A tool the coordinator called itself carries no such key, and its
payload is unchanged.
:::

### Handoff history

A subagent's report comes back as the tool *result* of the delegation call, and
the SDK persists that result. On the next turn `Stream.get_messages` rebuilds
each handoff as the original assistant and tool message pair, so the model gets
the report itself:

::::chat[A replayed handoff]
:::user
Research Example Company B.V.
:::

:::assistant[assistant]
`(tool_calls=[research_planner(task=…)])`
:::

:::assistant[tool]
Full report: …  (the subagent's findings, verbatim)
:::

:::user
Which city?
:::
::::

Only calls marked `handoff` replay. A subagent's own tool calls stay in history
for the UI and traces, but the model does not get them again. `AI_SDK_HISTORY_TOOL_OUTPUT_LIMIT` caps each replayed
result (default `4000` characters, `0` disables), so one large research turn
cannot fill the context window.

A tool message has to follow its call directly, so a handoff message is never
merged into its neighbours. `merge_messages` applies to the plain-text messages
around it.

## RAG lifecycle hooks

These classmethods delegate to `rag_provider` and do nothing without a provider:

| Hook | Effect |
| --- | --- |
| `MyAgent.warmup(agent, memory_id)` | Pre-build and cache pipelines |
| `MyAgent.reindex(agent, memory_id, force_rebuild)` | Drop cache entry and rebuild |
| `MyAgent.clear_rag_cache(agent)` | Drop all cached instances |

## Citations and suggestions

| Hook | Returns |
| --- | --- |
| `get_citation_registry()` | Fresh per-turn `CitationRegistry`; `None` turns citations off |
| `get_citation_formatter()` | From `citation_formatter_class` |
| `get_suggestion_generator()` | `self.suggestion_generator(agent=self)` |

## Generator

| Hook | Returns |
| --- | --- |
| `get_llm(**kwargs)` | A chat generator built by the `llm` factory (default `openai_responses_chat`), with this agent's model and `llm_kwargs` applied. See [Generators](generators.md). |

## Entry point

`as_view(protocol_messages, thread_id=None, user=None)`:

:::steps
1. Checks `CHAT` permissions.
2. Converts protocol messages with `self.protocol_handler.to_chat_messages()`.
3. Resolves attachments against the thread's files, and there are none without a thread. When a policy applies, it then opens the oversight turn on channel `chat`. Under a policy that masks the question, a stored thread's history replaces the client's copy. A client copy that matches the stored thread stays. `gate_history` judges any other history. The gate then judges the question and may refuse it, in which case nothing is stored, or mask it. A failure before the stream takes over the turn still closes the turn.
4. Stores the newest user message when a thread is active.
5. Builds the pipeline adapter and returns a `StreamingHttpResponse`.
:::

`run(messages, system_prompt=None, response_format=..., thread_id=None, user=None, tools=False, *, channel=None, oversight=<the agent's own>)` is also one turn under the agent's policy. It is recorded on `channel`, a name you pick, and `None` records `default`. It raises `django_ai_sdk.errors.Blocked` when the policy refuses. `messages` are `ChatMessage`s or dicts such as `{"role": "user", "content": "..."}`, and an override of `run()` gets `ChatMessage`s either way. `async get_oversight(*, channel, user, **kwargs)` chooses the policy per turn and returns `oversight` by default. The turn opens inside `super().run()`. Oversight checks an override that calls `super().run()`, and does not check one that calls its own model. Run such a model call through `run_with_oversight()`.

```python
response = await agent.as_view(payload.messages, thread_id=..., user=request.user)
```

Next: [Agent Registry](agent-registry.md), registration and stable-ID resolution.
