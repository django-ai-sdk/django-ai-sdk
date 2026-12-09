---
title: Protocol Parts
sidebar:
  order: 108
---

Wire-format reference for protocol handlers, for contributors who work on handlers or adapters.

Protocol handlers convert internal `StreamEvent`s into wire-format parts. `VercelProtocolHandler` implements the Vercel AI SDK Data Stream Protocol. `OpenAIProtocolHandler` implements the OpenAI chat-completions streaming format. All Vercel parts are Pydantic models in `django_ai_sdk.protocols.vercel`, serialized as SSE `data:` lines with `exclude_none=True, by_alias=True`.

## Message lifecycle

| Part | When | JSON |
| --- | --- | --- |
| `MessageStartPart` | Stream begins | `{"type":"start","messageId":"msg-123"}` |
| `FinishPart` | Message complete | `{"type":"finish","finishReason":"stop"}` |
| `DonePart` | Stream terminated | `data: [DONE]` |

## Text blocks

| Part | When | JSON |
| --- | --- | --- |
| `TextStartPart` | Text block begins | `{"type":"text-start","id":"text-456"}` |
| `TextDeltaPart` | Text content | `{"type":"text-delta","id":"text-456","delta":"Hello"}` |
| `TextEndPart` | Text block ends | `{"type":"text-end","id":"text-456"}` |

The `id` is generated once per block when the first text chunk arrives, so every delta in a block shares an `id`.

## Reasoning blocks

For models that expose thinking:

| Part | When | JSON |
| --- | --- | --- |
| `ReasoningStartPart` | Reasoning begins | `{"type":"reasoning-start","id":"reason-789"}` |
| `ReasoningDeltaPart` | Reasoning content | `{"type":"reasoning-delta","id":"reason-789","delta":"Let me think..."}` |
| `ReasoningEndPart` | Reasoning ends | `{"type":"reasoning-end","id":"reason-789"}` |

A reasoning block opens on the first `reasoning_chunk` event and closes when text starts or the message ends.

## Tool calls

| Part | When | JSON |
| --- | --- | --- |
| `ToolInputStartPart` | Tool call begins | `{"type":"tool-input-start","toolCallId":"tool-1","toolName":"search_tickets"}` |
| `ToolInputDeltaPart` | Incremental args | `{"type":"tool-input-delta","toolCallId":"tool-1","inputTextDelta":"{\"query\":\"VP"}` |
| `ToolInputAvailablePart` | Args complete | `{"type":"tool-input-available","toolCallId":"tool-1","toolName":"search_tickets","input":{"query":"VPN"}}` |
| `ToolOutputAvailablePart` | Tool result | `{"type":"tool-output-available","toolCallId":"tool-1","output":{"tickets":["IT-142"]}}` |

`ToolOutputAvailablePart.output` is unwrapped from Haystack's `{result, origin, error}` envelope so the frontend receives the actual return value.

## Sources and files

| Part | When | JSON |
| --- | --- | --- |
| `SourceUrlPart` | External URL | `{"type":"source-url","sourceId":"url-1","url":"https://..."}` |
| `SourceDocumentPart` | RAG document | `{"type":"source-document","sourceId":"doc-1","mediaType":"file","title":"Guide","providerMetadata":{"citation":{"index":1}}}` |
| `FilePart` | File attachment | `{"type":"file","url":"...","mediaType":"image/png"}` |

`SourceDocumentPart` carries the citation index in `providerMetadata.citation.index` so clients map inline citations to sources by index, not by emission order.

## Steps and control

| Part | When | JSON |
| --- | --- | --- |
| `StartStepPart` | Step begins | `{"type":"start-step"}` |
| `FinishStepPart` | Step ends | `{"type":"finish-step"}` |
| `ErrorPart` | Error occurred | `{"type":"error","errorText":"API timeout"}` |
| `AbortPart` | Stream aborted | `{"type":"abort","reason":"..."}` |

## Custom data

| Part | When | JSON |
| --- | --- | --- |
| `DataPart` | Custom structured data | `{"type":"data-suggestions","data":{"suggestions":["..."]}}` |

`DataPart.type` is dynamic and must start with `data-`. Suggestions are emitted as `data-suggestions`.

## Oversight parts

When an [oversight](../oversight/oversight.md) rule acts on a turn, the stream says so, and the notices are stored with the message:

```
{"type":"data-oversight","data":{"turn_id":"...","stage":"gate","outcome":"masked","input":"Mail me at [EMAIL]"}}
{"type":"data-oversight","data":{"turn_id":"...","stage":"finish","outcome":"blocked","message":"...","replace":"..."}}
{"type":"finish","finishReason":"content-filter"}
```

`input` is the question as the gate masked it. `replace` is the text to show instead of the streamed answer. `message` is the policy's text when it blocked. A blocked question or withheld answer ends with finish reason `content-filter`. When the checks could not run, the notice has `"unchecked": true` and the message ends as an `oversight_unavailable` error: `data-error`, `error`, then finish reason `error`. The stream sends rule names only with `CLIENT_DETAIL` `full`. See [Client notices](oversight.md#client-notices).

## Warmup parts

Before the reply streams, the chat opens its knowledge bases and loads its integrations. `Agent.warmup_progress()` names each one as it is opened, so a client can show what the wait is on. All warmup parts are transient. The SDK never stores them with the message:

```
{"type":"data-warmup","data":{"status":"start"}}
{"type":"data-warmup","data":{"status":"start","stage":"knowledge","detail":"HR Knowledge"}}
{"type":"data-warmup","data":{"status":"start","stage":"integrations","detail":"Zendesk"}}
{"type":"data-unavailable","data":{"stage":"integrations","detail":"Zendesk"}}
{"type":"data-warmup","data":{"status":"ready"}}
```

- `data-warmup` marks the wait: `start`, then `ready` or `failed`. A part with a `stage` (`knowledge` or `integrations`) and a `detail` says what is being opened now, and keeps `status: "start"` so a client that ignores `stage` still shows its wait indicator.
- Knowledge bases open one after another, each named before it opens.
- Integrations load together. One part names all that are still pending, such as `GitHub, Linear`, and the stream sends it again with fewer names as each finishes. When the warmup is over, a plain `{"status":"start"}` follows, so the client does not show the build under the name of a finished step.
- `data-unavailable` names an integration whose `get_status()` is `DEGRADED`, so the reply goes without its tools. The stream does not report an integration that needs setup (`DISCONNECTED`) or whose credential lapsed (`EXPIRED`). A degraded integration is reported on every message until it recovers.
- What the warmup opens is cached, so the build that follows finds it ready. Integrations are opened with `get_status()`, which makes the real attempt when none is on file.

## Event to part mapping

`VercelProtocolHandler.handle_stream()` maps events to parts:

| Event | Part(s) |
| --- | --- |
| `MessageStartEvent` | `MessageStartPart` (requires `message_id`) |
| `ReasoningChunkEvent` | `ReasoningStartPart` (once) + `ReasoningDeltaPart` per chunk |
| `TextChunkEvent` | `TextStartPart` (once) + `TextDeltaPart` per chunk |
| `ToolCallStartEvent` | `ToolInputStartPart` |
| `ToolInputCompleteEvent` | `ToolInputAvailablePart` |
| `ToolOutputEvent` | `ToolOutputAvailablePart` |
| `DataEvent` | `DataPart(type="data-{data_type}")` |
| `SuggestionEvent` | `DataPart(type="data-suggestions")` |
| `SourceEvent` | `SourceDocumentPart` with citation index |
| `ErrorEvent` | `ErrorPart` |
| `TextEndEvent` | close open reasoning/text blocks, so the text shows as done while citations are placed |
| `MessageEndEvent` | close open reasoning/text blocks + `FinishPart` |
| `StreamEndEvent` | `DonePart` |

If the stream is interrupted, `sse()` emits closing `ReasoningEndPart` / `TextEndPart` for any open blocks before terminating.

## SSE format

`format_sse()` (in `django_ai_sdk.protocols.utils`) wraps each payload:

```
data: {"type":"start","messageId":"msg-abc123"}

data: {"type":"text-start","id":"text-456"}

data: {"type":"text-delta","id":"text-456","delta":"Hello"}

data: {"type":"text-end","id":"text-456"}

data: {"type":"finish","finishReason":"stop"}

data: [DONE]
```

The format follows three rules:

- Each part is on its own `data:` line, as JSON with `ensure_ascii=False`.
- `\n\n` separates events.
- `[DONE]` terminates the stream.

## Message object format

`from_chat_messages()` converts stored `ChatMessage`s back into the Vercel message shape. The history endpoints use it:

```json
{
  "id": "msg-123",
  "role": "assistant",
  "parts": [
    {"type": "text", "text": "Hello!"},
    {"type": "source-document", "sourceId": "doc-1", "mediaType": "file",
     "title": "Guide", "providerMetadata": {"citation": {"index": 1}}}
  ],
  "finish_reason": "stop",
  "tool_calls": [],
  "processing_time_ms": 1250,
  "has_errors": false,
  "feedbacks": [],
  "created_at": "..."
}
```

## OpenAI protocol handler

`OpenAIProtocolHandler` (in `django_ai_sdk.protocols.openai`) emits OpenAI-compatible `chat.completion.chunk` SSE lines instead of Data Stream Protocol parts. It buffers text and tool calls into delta objects and ends the stream with `data: [DONE]`.

## References

- [Vercel AI SDK Data Stream Protocol](https://ai-sdk.dev/docs/ai-sdk-ui/streaming-protocol)
- [Stream and Run](stream-and-run.md): event emission
- [Protocol Handler](protocol-handler.md): the handler interface
