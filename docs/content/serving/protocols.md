---
title: Protocols
sidebar:
  order: 2
---

The SDK separates how a model runs from how messages are formatted on the wire. Two adapters cover how a model runs; protocol handlers cover the wire format.

- **`Stream`**: streaming chat, built on a Haystack `Pipeline`
- **`Run`**: non-streaming calls with optional structured output
- **Protocol handlers**: convert protocol messages, for example the Vercel AI SDK's, to internal `ChatMessage`s and back

:::note
Contributor? Full API references live in the [Developer Manual](../manual/index.md): [Stream and Run](../manual/stream-and-run.md), [Stream Events](../manual/stream-events.md), [Protocol Handler](../manual/protocol-handler.md), [Protocol Parts](../manual/protocol-parts.md).
:::

```
                    +--------------------- agent.py ---------------------+
Client (SSE) <----> | VercelProtocolHandler |  ChatMessage  |  Stream    |----> Haystack Pipeline
                    | OpenAIProtocolHandler |               |  Run       |----> generator
                    +------------------------------------------------------+
```

## The intermediate format: `ChatMessage`

Regardless of protocol, agents talk internally in `django_ai_sdk.common.ChatMessage`. Protocol handlers translate on both sides of the boundary:

- `to_chat_messages(protocol_messages)`: inbound
- `from_chat_messages(chat_messages)`: outbound (history, ratings)
- `sse(adapter, messages)`: format a streamed run into SSE bytes

---

## Stream

`Stream` wraps a Haystack pipeline and emits normalized streaming events. It's the return value of `get_pipeline_adapter()`.

```python
from django_ai_sdk.adapters.base import Stream

stream = Stream(
    pipeline=pipeline,            # haystack.Pipeline (required)
    generator=generator,          # chat generator, e.g. self.get_llm() (required)
    store=True,                   # persist the assistant message
    storage_adapter=storage,      # where to persist it
    citation_registry=registry,   # citation numbering (RAG)
    suggestion_generator=gen,     # follow-up questions
)
```

`Stream` requires an actual `haystack.Pipeline`. A bare generator isn't enough. `ToolAgent` builds the typical pipeline:

```python
from django_ai_sdk.agents import ToolAgent, ToolAgentConfig

tool_agent = ToolAgent(
    config=ToolAgentConfig(
        model=self.get_model(),
        system_prompt=await self.get_turn_prompt(thread_id or "", user),
        tools=tools,  # list[haystack.Tool]
    ),
    generator=generator,
)
pipeline = tool_agent.pipeline()
```

Any Haystack pipeline works. The only requirement is that it accepts `messages` and streams `StreamingChunk`s through a callback. If the pipeline's first component is a Haystack `Agent`, `Stream` detects it and runs it directly, which handles tool loops. Otherwise it runs the pipeline as is.

### Streaming lifecycle

`await stream.stream(messages)` is an async generator of `StreamEvent`s:

:::steps
1. **`MessageStartEvent`**: carries the `message_id`, generated once here as a UUID
2. **`DataEvent` (`oversight`)**: what the oversight gate did to the question, when an [oversight](../oversight/oversight.md) rule acted
3. **`TextChunkEvent`**: one per chunk from the model
4. **`ToolCallStartEvent`** / **`ToolInputCompleteEvent`** / **`ToolOutputEvent`**: tool calls as they happen
5. **`SourceEvent`**: RAG sources, streamed with citation indices
6. **`DataEvent` (`oversight`)**: what oversight's finish did to the answer, such as text to show instead
7. **`TextEndEvent`**: the answer's text is complete; citations are placed after it
8. **`MessageEndEvent`**: after the message is finalized; `finish_reason` is `content-filter` when oversight blocked the question or withheld the answer, and `error`, after an `ErrorEvent` with code `oversight_unavailable`, when it did so only because its checks could not run
9. **`SuggestionEvent`**: optional follow-up suggestions
10. **`StreamEndEvent`**: the run is done
11. **`ErrorEvent`**: pipeline failures, instead of a hanging stream
:::

Events carry structured data, so protocol handlers render them into their own format.

:::note
When `store=True` and a `storage_adapter` is set, a `StreamWriter` accumulates chunks into a `ChatMessage` and persists it with the same `message_id` the frontend saw. One ID runs through SSE, storage and later operations like rating or deleting the message.
:::

### Running a Stream directly

You don't usually call `stream()` yourself. `agent.as_view()` calls it. But it's a plain async generator, so it works anywhere:

```python
async for event in stream.stream(messages):
    if isinstance(event, TextChunkEvent):
        print(event.content)
```

---

## Run

`Run` wraps a generator for non-streaming calls. It's the return value of `get_run_adapter()` and powers `agent.run()`: title generation, structured extraction, background jobs.

```python
from django_ai_sdk.adapters.base import Run

run = Run(generator=generator)
reply = await run.run(messages)                # -> str | None
```

### Structured output

Pass a Pydantic model as `response_format` and the reply comes back as an instance:

```python
from pydantic import BaseModel

class Movie(BaseModel):
    title: str
    year: int

movie = await run.run(messages, response_format=Movie)
```

`Run` passes the Pydantic model to the generator with the keyword argument that generator wants, `text_format` on the OpenAI Responses API or `response_format` on Chat Completions. Vendors without a run-time schema parameter (Ollama, Anthropic, Hugging Face) get no keyword. Haystack's `StructuredOutputHook` validates the reply for every generator and asks for up to two corrections. See [Generators](../manual/generators.md#structured-output).

### Tools

`Run` itself has no notion of tools. It only wraps a plain generator. Pass
`tools=True` to `Agent.run()` instead. It resolves `self.get_tools()` and runs them to
completion through `ToolAgent.build_agent`, the same assembly a streamed subagent
delegation uses (`build_subagent`). This agent's own `max_agent_steps` and
`max_tool_calls` (as a `ToolCallBudgetHook`) govern the run, never a generic default:

```python
reply = await agent.run(messages, tools=True)   # -> str | None
```

The flag defaults to `False` so a one-shot call (title generation, structured
extraction) never reaches every configured integration unless it asks to.

:::caution
Passing a `response_format` skips tool resolution whatever `tools` says. The SDK
doesn't support structured output and tool use together yet. See
[Structured output from a tool loop](../manual/generators.md#structured-output-from-a-tool-loop)
for the two-call alternative.
:::

See [Headless tool runs](../manual/stream-and-run.md#headless-tool-runs)
for the full call chain and a diagram.

---

## Protocol handlers

Protocol handlers translate between your frontend's wire format and internal `ChatMessage`s. `Agent.as_view()` uses `agent.protocol_handler`, set from the class-level `protocol` attribute.

### VercelProtocolHandler (default)

Agents default to `VercelProtocolHandler`, which implements the [Vercel AI SDK Data Stream Protocol](https://sdk.vercel.ai/docs/ai-sdk-ui/stream-protocol). Any Vercel-compatible frontend (`@ai-sdk/react`, `useChat`) works without backend changes.

Inbound (`to_chat_messages`) parses Vercel `Message` objects; outbound (`from_chat_messages`) renders `ChatMessage`s back to that shape for history loads. The handler emits streams as SSE:

```
data: {"type":"start","messageId":"msg_abc123"}
data: {"type":"text-start","id":"text_001"}
data: {"type":"text-delta","id":"text_001","delta":"Hello"}
data: {"type":"tool-input-start","toolCallId":"call_1","toolName":"get_today"}
data: {"type":"finish","finishReason":"stop"}
data: [DONE]
```

```python
class MyAgent(Agent):
    protocol = VercelProtocolHandler
```

### OpenAIProtocolHandler

`OpenAIProtocolHandler` implements the OpenAI Chat Completions streaming format, useful when your frontend is built around OpenAI's protocol instead of Vercel's. It sends no `data-*` parts (so no `data-oversight`), and reports an answer oversight withheld with OpenAI's finish reason `content_filter`.

```python
from django_ai_sdk.protocols.openai import OpenAIProtocolHandler

class MyAgent(Agent):
    protocol = OpenAIProtocolHandler
```

### Custom handlers

Subclass `BaseProtocolHandler` and implement the three methods:

```python
from django_ai_sdk.protocols.base import BaseProtocolHandler

class MyProtocolHandler(BaseProtocolHandler):
    def to_chat_messages(self, protocol_messages):
        ...

    def from_chat_messages(self, chat_messages):
        ...

    async def sse(self, adapter, messages):
        ...
```

`StreamEvent`s are your inputs for `sse()`: render them into whatever stream format your frontend speaks. Assign the handler to `protocol` on your agent and every view uses it.

---

## `stream_response`

`django_ai_sdk.responses.stream_response` is the generic helper that turns any streamable adapter into an SSE `StreamingHttpResponse`:

```python
from django_ai_sdk.responses import stream_response

response = await stream_response(
    adapter,                 # Stream or an async factory returning one
    messages,                # list[ChatMessage]
    protocol_handler,        # e.g. VercelProtocolHandler()
)
```

`agent.as_view()` uses this internally. Use it directly when you want a custom view that assembles its own adapter, for example an endpoint that builds a one-off pipeline per request. It opens no [oversight](../oversight/oversight.md#limitations) turn.
