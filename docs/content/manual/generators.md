---
title: Generators
sidebar:
  order: 123
---

`django_ai_sdk.generators` holds one factory per Haystack chat generator class. Each
factory fills the provider credentials and base URL from vendor-specific Django
settings, then passes every other keyword straight through to the Haystack class.

```python
from django_ai_sdk.generators import openai_responses_chat

generator = openai_responses_chat(model="gpt-5-mini")
```

Each factory name is the Haystack class name without `Generator`, in snake case. For example,
`OpenAIResponsesChatGenerator` becomes `openai_responses_chat`. `groq_chat` is the
exception: Groq ships no Haystack integration of its own, so the factory returns an
`OpenAIChatGenerator` pointed at Groq's OpenAI-compatible endpoint.

## Available factories

| Factory | Haystack class | Install |
| --- | --- | --- |
| `openai_chat` | `OpenAIChatGenerator` | included |
| `openai_responses_chat` | `OpenAIResponsesChatGenerator` | included |
| `groq_chat` | `OpenAIChatGenerator` | included |
| `azure_openai_chat` | `AzureOpenAIChatGenerator` | included |
| `azure_openai_responses_chat` | `AzureOpenAIResponsesChatGenerator` | included |
| `anthropic_chat` | `AnthropicChatGenerator` | `django-ai-sdk[anthropic]` |
| `mistral_chat` | `MistralChatGenerator` | `django-ai-sdk[mistral]` |
| `ollama_chat` | `OllamaChatGenerator` | `django-ai-sdk[ollama]` |
| `huggingface_api_chat` | `HuggingFaceAPIChatGenerator` | `django-ai-sdk[huggingface]` |
| `transformers_chat` | `TransformersChatGenerator` | `django-ai-sdk[huggingface]` |
| `openrouter_chat` | `OpenRouterChatGenerator` | `django-ai-sdk[openrouter]` |

A factory whose integration package is missing raises `ImportError` naming the extra
that provides it. See [Settings Reference](settings.md#provider-credentials)
for the settings each vendor reads.

## Using a generator on an agent

Set `llm` to the factory itself and do not call it. `get_llm()` calls it and passes
the agent's model:

```python
from django_ai_sdk import Agent
from django_ai_sdk.generators import openai_responses_chat


class MyAgent(Agent):
    name = "My Agent"
    model = "gpt-5-mini"
    llm = openai_responses_chat

    async def get_run_adapter(self, thread_id=None, user=None):
        return Run(generator=self.get_llm())
```

`llm` defaults to `openai_responses_chat`, so an agent that talks to OpenAI can omit
it. Switching provider takes one line:

```python
class MyAgent(Agent):
    llm = anthropic_chat
```

## Reasoning and other generation parameters

The factories never enable reasoning on their own. Put the vendor's own parameters in
`llm_kwargs`. The SDK passes them as Haystack's `generation_kwargs`:

::::tabs
:::tab[OpenAI]
```python
class MyAgent(Agent):
    llm = openai_responses_chat
    llm_kwargs = {"reasoning": {"effort": "low", "summary": "auto"}}
```
:::

:::tab[Anthropic]
```python
class MyAgent(Agent):
    llm = anthropic_chat
    llm_kwargs = {"thinking": {"type": "enabled", "budget_tokens": 2048}, "max_tokens": 4096}
```
:::

:::tab[Ollama]
Ollama is the exception. There `think` is an init parameter, not a generation kwarg.
`ollama_chat` moves it out of `llm_kwargs`, so `llm_kwargs` works the same for every vendor:

```python
class MyAgent(Agent):
    llm = ollama_chat
    llm_kwargs = {"think": True}
```
:::
::::

Keyword arguments passed to `get_llm()` override `llm_kwargs`. One agent can use this to
build a cheaper generator for a side task:

```python
generator = self.get_llm(generation_kwargs={})
```

## Structured output

`Agent.run(response_format=Schema)` and `Run.run(response_format=Schema)` are
vendor-neutral, but each provider takes the schema in a different way. `Run` looks the
keyword up in the `SCHEMA_KWARGS` table in `django_ai_sdk/generators/schema.py`, keyed
by generator class name. A subclass uses its parent's row.

| Generator | How a schema is passed | Works with `response_format=` |
| --- | --- | --- |
| `OpenAIResponsesChatGenerator`, `AzureOpenAIResponsesChatGenerator` | `text_format` in `generation_kwargs`, a Pydantic model | yes |
| `OpenAIChatGenerator`, `AzureOpenAIChatGenerator` | `response_format` in `generation_kwargs`, a Pydantic model | yes |
| `MistralChatGenerator`, `OpenRouterChatGenerator` | inherited from `OpenAIChatGenerator` | yes |
| `OllamaChatGenerator` | `response_format` **at construction**, a JSON schema | yes, checked by the hook |
| `AnthropicChatGenerator`, `HuggingFaceAPIChatGenerator`, `TransformersChatGenerator` | no schema parameter | yes, checked by the hook |

Every generator also gets Haystack's `StructuredOutputHook`. It reads the final reply as
JSON (a markdown code fence around it is fine), validates it against the schema, and,
when it does not fit, asks the model to correct it up to `structured_output_retries`
times, two by default. When the last reply still does not fit, `run()` raises pydantic's `ValidationError`. The corrections are extra model calls, so they cost tokens and
count toward `max_agent_steps`. Oversight's finish step checks only the last reply.

A final reply without text (empty, refused or cut off) raises
`django_ai_sdk.errors.EmptyStructuredReplyError` instead. Its `finish_reason` holds the
provider's reason, and a `content_filter` finish carries the `content_filtered` error code.

A generator in the last two rows gets no schema keyword, because its client would reject
one, so the hook alone does the work. Say in the prompt that you want JSON. Ollama can
also take the schema when the generator is built, which constrains the reply:

```python
generator = self.get_llm(response_format=Answer.model_json_schema())
answer = await Run(generator=generator).run(messages, response_format=Answer)
```

Citations keep the schema out of the generation kwargs, because some OpenAI-compatible
providers reject it, and rely on the hook alone.

`Run` treats an unlisted generator class as OpenAI-compatible and passes it `response_format`.

### Structured output from a tool loop

Pass `tools=True` with a `response_format`, or `tools=True` on an agent that sets one,
and `run()` returns the validated model after the tool loop:

```python
report = await agent.run(messages, response_format=ResearchSummary, tools=True)
```

The model calls its tools as usual. When it stops, `StructuredOutputHook` checks the final
reply against the schema and asks for up to `structured_output_retries` corrections, as
described above. Each correction is one more agent step, so tool calls and corrections
share `max_agent_steps`: a loop that spends its steps on tools has fewer left to correct
the reply, and `run()` raises `ValidationError` before the retries run out. A loop that
runs out of steps while the model still calls tools ends on a tool result instead of a
reply, and `run()` raises `EmptyStructuredReplyError` with `finish_reason` set to `None`.
Raise `max_agent_steps` on the agent when its tool loops are long. A
generator in the table that takes a schema keyword also gets the schema on every step of
the loop. A provider that rejects a schema next to tools can run inside
`withhold_native_schema()` from `django_ai_sdk.adapters.run`, and the hook alone does the
work. Pass `response_format=None` to get plain text back on an agent that sets one, see
[Tools](../serving/protocols.md#tools).

## Adding a vendor

Everything a vendor needs is in its own module. To add DeepSeek:

:::steps

1. Create `django_ai_sdk/generators/deepseek.py`. One module per vendor keeps the
   extra optional, so import the integration at the top:

   ```python
   from haystack_integrations.components.generators.deepseek import DeepSeekChatGenerator

   from django_ai_sdk.generators.base import build_kwargs, resolve_secret, resolve_setting


   def deepseek_chat(**kwargs: Any) -> DeepSeekChatGenerator:
       """DeepSeek chat generator wired to Django settings."""
       return DeepSeekChatGenerator(
           **build_kwargs(
               {
                   "api_key": resolve_secret("DEEPSEEK_API_KEY"),
                   "api_base_url": resolve_setting("DEEPSEEK_API_URL"),
               },
               kwargs,
           )
       )
   ```

2. Add `deepseek = ["deepseek-haystack>=..."]` to `[project.optional-dependencies]`
   in `pyproject.toml`, and to the `all` extra.
3. Add `deepseek_chat` to `_LAZY` and `__all__` in
   `django_ai_sdk/generators/__init__.py` so it resolves on first use, and add a
   `SCHEMA_KWARGS` row in `schema.py` only if DeepSeek's structured-output keyword
   differs from `response_format`.
:::

Nothing in `Run`, `Agent`, or the adapters changes.

## Token usage while streaming

The generator the factory built is the one that runs, so usage reporting for
[token accounting](tracing.md) is set on the generator. The two OpenAI APIs differ:

- `openai_responses_chat` reports usage on a streamed response by default.
- `openai_chat` (Chat Completions) reports no usage unless you request `stream_options`.
  That option is only valid on a streaming call, so it is not a factory default.
  Declare it on the agents that stream:

  ```python
  class MyAgent(Agent):
      llm = openai_chat
      llm_kwargs = {"stream_options": {"include_usage": True}}
  ```

Other vendors have no equivalent switch. A generator that reports no usage leaves the
token columns null.

## Custom factories

A factory is a plain callable that returns a Haystack chat generator. Any function
works, including one that reads your own settings:

```python
from django.conf import settings
from django_ai_sdk.generators import openai_chat


def cheap_openai_chat(**kwargs):
    """Local fine-tune served behind an OpenAI-compatible endpoint."""
    kwargs.setdefault("api_base_url", settings.LOCAL_LLM_URL)
    return openai_chat(**kwargs)


class MyAgent(Agent):
    llm = cheap_openai_chat
```

A factory for a vendor that ships in its own package imports that package at module
scope, like the built-in factories. Keep the factory in its own module, so only
importing that module requires the package:

```python
# myapp/generators/vertex.py
from haystack_integrations.components.generators.anthropic import (
    AnthropicVertexChatGenerator,
)

from django_ai_sdk.generators import build_kwargs


def vertex_chat(**kwargs):
    """Anthropic on Vertex AI. Needs django-ai-sdk[anthropic]."""
    return AnthropicVertexChatGenerator(**build_kwargs({"region": "europe-west1"}, kwargs))
```

## Helpers

| Helper | Purpose |
| --- | --- |
| `merge_generation_kwargs(base, extra)` | Shallow merge where `extra` wins. |
| `schema_kwargs(generator, schema)` | The structured-output generation kwargs for that generator, from the `SCHEMA_KWARGS` table in `generators/schema.py`, or `{}` when it takes none at run time. `Run` calls it for you. |
