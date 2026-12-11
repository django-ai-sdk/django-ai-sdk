---
title: Decisions
description: Route a text to one of a set of named decisions and run the handler for that decision.
sidebar:
  order: 4
---

A decision agent asks a Decisions model to pick one of your labels for a text, then runs the handler you attached to that label. It runs on Haystack's `OpenAIDecisionsTextRouter` and works with any OpenAI-compatible Decisions API, such as Nebul.

## Settings

| Setting | Default | Used for |
| --- | --- | --- |
| `DECISIONS_API_KEY` | `OPENAI_API_KEY` | API key |
| `DECISIONS_API_URL` | `OPENAI_API_URL` | Base URL, e.g. `https://api.inference.nebul.io/v1` |
| `DECISIONS_MODEL` | Haystack's default | Decisions model, e.g. `Qwen/Qwen3-0.6B` |

## Write a decision agent

Subclass `DecisionAgent` and list a `Decision` per label:

```python
from haystack import Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage

from django_ai_sdk.decisions import Decision, DecisionAgent
from django_ai_sdk.generators import openai_chat


@component
class OpenRefund:
    @component.output_types(ticket=str)
    def run(self, text: str) -> dict[str, str]:
        return {"ticket": f"REFUND: {text}"}


def build_bug_report() -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_component(
        "prompt",
        ChatPromptBuilder(
            template=[ChatMessage.from_user("Write a short bug report for: {{ text }}")],
            required_variables=["text"],
        ),
    )
    pipeline.add_component("llm", openai_chat())
    pipeline.connect("prompt.prompt", "llm.messages")
    return pipeline


class SupportTriage(DecisionAgent):
    instructions = "Which team should handle this support ticket?"
    decisions = (
        Decision("refund", "Wants money back for an order", handler=OpenRefund),
        Decision("bug", "Reports something broken", handler=build_bug_report, input="text"),
        Decision("question", "Asks how something works"),
    )
    min_confidence = 0.6
```

`Decision` takes:

- `label`: the name the model picks. `low_confidence` and `refused` are reserved.
- `description`: what the label means, sent to the model.
- `handler`: what runs when the label is picked. Pass a component class, a `functools.partial` of one, or a function that returns a component or a `Pipeline`. Leave it out to only route.
- `input`: the handler input that receives the text. Leave it out when the handler has one matching input.

`DecisionAgent` takes these as class attributes or constructor arguments:

- `decisions`: the decisions, at least two.
- `instructions`: the question the model answers.
- `model`: the Decisions model; overrides `DECISIONS_MODEL`.
- `min_confidence`: below this confidence the text goes to `low_confidence` instead of a label.
- `low_confidence`: the handler for uncertain texts. Needs `min_confidence`.
- `refused`: the handler for texts the model refuses to label.
- Any other keyword (`api_key`, `api_base_url`, `timeout`, `max_retries`) goes to the router.

## Run it

```python
triage = SupportTriage()
result = triage.run("I was charged twice, please give my money back.")
result.decision  # "refund"
result.outputs   # {"ticket": "REFUND: I was charged twice, please give my money back."}
```

A ticket below 0.6 confidence returns `decision == "low_confidence"`; set `low_confidence` to a handler to act on it. `run_async` takes the same text and returns the same result.

`DecisionResult` has:

- `decision`: the picked label, `low_confidence` or `refused`.
- `text`: the text you passed.
- `outputs`: what that decision's handler returned, or `{}` when it has no handler.

A decision agent without a subclass:

```python
from django_ai_sdk.decisions import Decision, DecisionAgent

agent = DecisionAgent(
    [Decision("spam", "Unwanted advertising"), Decision("ham", "A real message")],
    model="Qwen/Qwen3-0.6B",
)
agent.run("Win a free cruise!").decision  # "spam"
```

`agent.pipeline` is the Haystack `Pipeline` it runs: the router is named `router` and each handler is named after its label.

## The router on its own

`openai_decisions_router(labels, **kwargs)` returns an `OpenAIDecisionsTextRouter` with the key, URL and model taken from the settings above. Use it in your own pipelines:

```python
from django_ai_sdk.decisions import openai_decisions_router

router = openai_decisions_router({"billing": "Payments", "technical": "Bugs"}, min_confidence=0.5)
```
