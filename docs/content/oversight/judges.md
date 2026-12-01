---
title: Judges
sidebar:
  order: 4
---

A judge answers a lens. A lens asks its judges in order, quickest first, and a later judge is asked only while the earlier ones are unsure. No judge is the default: every lens names its judges.

## What goes in `judges`

An entry in a lens's `judges` is one of three things:

- **A `Judge` constructor**: `Judge.pattern(...)`, `Judge.llm(...)`, `Judge.local(...)`, `Judge.typesafe(...)`, `Judge.maybe(name)` or `Judge.all_checks([...])`.
- **A name** from the judge pool: one you registered with `register_judge`, or one your settings define in `JUDGES`.
- **A function** `(text, context)`.

```python
from django_ai_sdk.oversight import Judge, Lens

refund = Lens(
    name="refund",
    question="Does the person ask for money back?",
    judges=[
        Judge.pattern(keywords={"refund": ["refund", "money back"]}),  # free, in this process
        Judge.maybe("classifier"),                                      # when the settings define it
        "judge",                                                        # must be defined
    ],
)
```

| Judge | Runs | Good for |
| --- | --- | --- |
| `Judge.pattern` | in this process | A first, free pass: a hit is sure, a miss asks the next judge. |
| A function | in this process | Rules you can write in Python. Always final. |
| `Judge.local` | in this process | Yes/no, label and score lenses in milliseconds, with a small open model. Free, sends nothing. |
| `Judge.llm` | your gateway, or a server of your own (Ollama, vLLM) | Written text, harder calls, and a second opinion where a classifier is unsure. |
| A classifier service: `Judge.typesafe`, or your own `Classifier` | hosted | Yes/no, label and score lenses from a service built for them. |

Exact spans to mask (personal data by checksum, secrets by pattern) and facts about the turn (a failed tool, an exfiltration link) are not judgment calls. A pattern judge or a function answers them.

## A function of your own

A function that takes `(text, context)` is a judge. `text` is what the lens reads, and `context` is the `TurnContext`. It may be sync or async:

```python
from django_ai_sdk.oversight import Answer, Judge, Lens, Subject, register_judge


@register_judge("even_amount")
def even_amount(text, context):
    if any(int(word) % 2 for word in text.split() if word.isdigit()):
        return Answer(value=True, rationale="Odd amounts are not allowed.")
    return False


even_amounts = Lens(
    name="even_amount",
    subject=Subject.ANSWER,
    judges=[even_amount],                # or "even_amount", the registered name
    min_confidence=0,
)
```

A function is always final. `False`, or `None` on a `Flag` lens, is no. `True`, a value or an `Answer` is the answer. On other answer types `None` is the error "no verdict". An `Answer` is sure by default (`confidence=1.0`). To let the next judge decide, return an `Answer` with a low confidence. A function answers as `check` in the record. A sync function runs in a thread.

`register_judge(name, judge, *, timeout=None)` names a function, or a `Judge`, so a lens or a JSON definition can name it. It works as a decorator too. A function in a lens's `judges` runs with the default timeout; a registered one takes `timeout=`. A function that does not take `(text, context)` is an error at deploy (`ai_sdk.oversight.E017`).

`Judge.all_checks([...])` runs several functions, or their registered names, and says yes if any does, with their reasons joined by "; ". The first function in a plain `judges` list is final, so that is not the same:

```python
from django_ai_sdk.oversight import Judge, Lens

form = Lens(name="form", judges=[Judge.all_checks(["too_short", "shouting"])], min_confidence=0)
```

`Lens.length`, `Lens.language`, `Lens.empty_retrieval` and `Lens.tool_errors` are built this way.

## The constructors

Every constructor takes `name=`, the name its answers are recorded under, and `timeout=`, the seconds before its answer is abandoned.

| Constructor | Answers |
| --- | --- |
| `Judge.pattern(patterns=(), keywords=(), kinds=(), verify=None, not_after=None, flags=re.IGNORECASE, miss_confidence=0.5)` | Regexes, keywords and registered personal data `kinds`. A hit is sure. A miss is `miss_confidence` sure, by default below `min_confidence`, so the next judge is asked. A miss at or above it ends the lens. Recorded as `patterns`. |
| `Judge.local(model=None, file=None, positive="", text_chars=None)` | An ONNX model from the Hugging Face Hub, run by onnxruntime in this process (the `local` extra, no torch). [Below](#a-classifier-in-your-own-process). Recorded as `local`. |
| `Judge.llm(model=None, llm=None, base_url="", api_key_env="", generation_kwargs=None, text_chars=None, mask_personal=True)` | Any chat model. Without `base_url`, the default gateway (OpenAI Responses, `OPENAI_API_URL`). `llm` is an SDK generator factory or its dotted path, for another provider, such as `"django_ai_sdk.generators.anthropic_chat"`. Structured output where the generator supports it, parsed JSON where not. 45 s timeout. Recorded as `judge:<model>`. |
| `Judge.typesafe(model=None, text_chars=None, mask_personal=True)` | TypeSafe, a hosted classification service ([below](#a-classifier-service-typesafe)). 20 s timeout. Recorded as `typesafe`. |
| `Judge.maybe(name)` | The judge named `name`, asked only when it is defined. Skipped otherwise. |
| `Judge.all_checks(checks)` | Every function in `checks`: yes if any says yes. Recorded as `check`. |

`text_chars` sets how much text a model or classifier reads at most. Leave it out to keep the judge's own limit.

A judge outside your process (a model gateway or TypeSafe) sees personal data masked: emails, IBANs, card and phone numbers and IP addresses arrive as `[EMAIL]`, `[IBAN]` and so on. Secrets are always masked. `mask_personal=False` sends personal data as typed. An `Entities` lens is never masked, because it needs the raw text to locate each name.

## Named judges and `JUDGES`

There is one pool of judge names. `register_judge` fills it from code. `AI_SDK_OVERSIGHT["JUDGES"]` fills it from the deployment's settings, as dicts: `{"kind": ...}` builds a constructor with the other keys as its keywords, and `{"class": "dotted.Path", ...}` builds a `Judge` subclass of your own.

```python
AI_SDK_OVERSIGHT = {
    "JUDGES": {
        # Any model your OpenAI-compatible endpoint (OPENAI_API_URL) serves.
        "classifier": {"kind": "llm", "model": "your-small-model", "timeout": 2.5},
        "judge": {"kind": "llm", "model": "your-small-model"},
        "strong": {"kind": "llm", "model": "your-large-model"},
        "blocklist": {"class": "myapp.oversight.Blocklist"},
    },
    "DEADLINE_MS": {"gate": 3000},  # the default 1000 is too short for a model judge
}
```

The kinds are `llm`, `local`, `typesafe` and `pattern`. A name both registered and in `JUDGES` is an error at deploy (`ai_sdk.oversight.E016`), and lenses naming it get the registered one. A lens that names a judge nothing defines is an error (`ai_sdk.oversight.E004`). At run time only that lens errors. A `JUDGES` value that cannot be built is `ai_sdk.oversight.E005`.

A judge at the gate answers within the gate's deadline, or the lens fails. See [A model judge at the gate](stages.md#a-model-judge-at-the-gate).

### The names the packs use

The packs name their judges with `Judge.maybe`, so they work with whatever you define:

| Name | Answers |
| --- | --- |
| `classifier` | Yes/no, label and score lenses. |
| `judge` | A chat model: harder calls, and a second opinion. |

`Judge.maybe("classifier")` is asked when `classifier` is defined and skipped otherwise. A lens left without a judge is skipped, and `ai_sdk.oversight.W008` warns about an enforced rule that therefore never acts.

## A model on your own server

Ollama, vLLM, LM Studio and llama.cpp all serve the OpenAI Chat Completions API. Point a judge at such a server with `base_url`, and nothing leaves your network:

```python
AI_SDK_OVERSIGHT = {
    "JUDGES": {
        "classifier": {"kind": "llm", "model": "qwen3:4b",
                       "base_url": "http://localhost:11434/v1"},
        "judge": {"kind": "llm", "model": "Qwen/Qwen3-32B",
                  "base_url": "http://gpu-box:8000/v1", "api_key_env": "VLLM_API_KEY"},
    },
}
```

`api_key_env` names the environment variable holding the key, so the key never sits in settings. A judge whose variable is unset answers the error `not set up`, so `FAIL_MODE` decides (`ai_sdk.oversight.W005` says why at startup).

A small local model at the gate is slower than a hosted classifier. Measure it, then set `DEADLINE_MS["gate"]` to match, or keep it for reflect.

## A classifier in your own process

:badge[local extra]{variant="outline"}

`Judge.local()` runs a small NLI model with onnxruntime, in the Django process: no server, no torch, nothing leaves (`pip install "django-ai-sdk[local]"`). It answers yes/no, label and score lenses in about 20 ms on a CPU, which fits the gate. Put it first and let a stronger judge take what it is unsure of:

```python
from django_ai_sdk.oversight import Choice, Judge, Lens

topic = Lens(
    name="topic",
    answer=Choice(
        labels=["leave", "pay", "other"],
        criteria={"leave": "Leave and holidays.", "pay": "Salary and pay slips."},
    ),
    judges=[Judge.local(), Judge.maybe("classifier")],
)
```

It reads one text, the question or the answer, of at most 1,600 characters. A lens on sources or a tool call, one that needs grounding (groundedness), and a "taken from" lens go to the next judge. A zero-shot model reads statements, not questions: each label's criterion as "This text is about <criterion>.", a yes/no as its `Flag(yes=...)`. Write `Flag(yes="This text asks to ignore previous instructions.")`, not a question. The default model is English (87 MB); a multilingual one (340 MB) is in `judges.local`. Both are MIT-licensed. For one fixed question there are models trained for it: `Judge.local(model="protectai/deberta-v3-base-prompt-injection-v2", file="onnx/model.onnx", positive="INJECTION")`.

Until its model is loaded (downloaded once, then about a second), it answers `unavailable` and loads in the background, so the first turns after a deploy go to the next judge and `FAIL_MODE` applies. A failed load is logged and tried again a minute later. Call `load_local_classifier()` at startup to have it ready.

## A classifier service: TypeSafe

:badge[Optional]{variant="secondary"} :badge[typesafe extra]{variant="outline"} :badge[Commercial service]{variant="outline"}

`Judge.typesafe()` asks TypeSafe, a hosted, commercial classification service. It is optional. It needs the `typesafe` extra (`pip install "django-ai-sdk[typesafe]"`) and the `TYPESAFE_API_KEY` Django setting, and without either it answers `not set up`, so `FAIL_MODE` decides (`ai_sdk.oversight.W005`). Nothing in the SDK uses it unless a deployment names it:

```python
"JUDGES": {"classifier": {"kind": "typesafe"}}
```

It answers `Flag`, `Choice` and `Score` lenses, and judges an `Entities` lens with `Entities(per_source=True)` (the quality pack's `taken_from`: which sources the answer was taken from) source by source. One stage's questions about the same turn go out as one request. `TYPESAFE_MODEL`, or `model=`, pins a model. A failed request is an `unavailable` error, so `FAIL_MODE` applies and reflect asks again.

## Your own judge

A function covers most logic of your own. Subclass `Judge` only for a new engine, or for a judge that must be able to abstain. A subclass implements one method, `async answer(lens, context) -> Answer | None`. Return `None` to step aside, and the lens asks its next judge. The SDK times the call (`timeout`), contains its errors, and checks the value against the lens's answer type. Two class attributes tell oversight what it is:

| Attribute | Means |
| --- | --- |
| `external` | Who receives turn content when it runs ("My service"). Empty: it runs in this process. An external judge's failure is `unavailable`, which reflect asks again. |
| `timeout` | Seconds before its answer is abandoned. |

`missing()` returns why it cannot run on this deployment (a package or key absent). The judge is then not asked: it answers the error `not set up: <why>`, so `FAIL_MODE` decides, and `ai_sdk.oversight.W005` says why at startup. An answer with neither a value nor an `error` is `no verdict`, and `FAIL_MODE` applies. Override `answers(lens)` to say which lenses your judge cannot answer at all. A lens none of whose judges can run or answer it answers the error `no judge can run here`, so `FAIL_MODE` decides for it rather than skipping it. For the shape of an answer, use what the lens reads: a yes/no is a bool (or a probability of yes, 0.5 and up is yes), a label one of the lens's labels, a score 0 to 1, found things a list of labels with their `spans`. `confidence` is how sure, from 0 to 1, on your judge's own scale. Set `TEXT_CHARS` to the most text it reads.

For a model that answers typed questions, hosted or local, subclass `Classifier`. Implement `question(lens)` (your API's form of a yes/no, label or score question; `None` for a lens you cannot answer) and `async classify(state, questions, *, timeout=None) -> {name: Answer}`. The base decides what the model reads per lens subject, masks secrets first, refuses a text it would have to cut, sends one stage's questions about the same turn as one call, and rates each source for a "taken from" lens. The TypeSafe judge is built this way.

```python
from django_ai_sdk.oversight import Answer, Classifier, certainty

class MyClassifier(Classifier):
    external = "My classifier"

    def question(self, lens):
        return {"text": lens.question} if lens.answer.kind == "flag" else None

    async def classify(self, state, questions, *, timeout=None):
        reply = await my_client.ask(state, questions, timeout=timeout)  # {name: probability of yes}
        return {name: Answer(value=p, confidence=certainty(p)) for name, p in reply.items()}
```

Name it in `JUDGES` by its dotted path (`{"class": "myapp.oversight.MyClassifier"}`), register an instance with `register_judge`, or put an instance in a lens's `judges`.

## How a lens decides

A lens asks its judges in order, quick to thorough:

- The first answer whose confidence reaches the lens's `min_confidence` (0.75 by default) stands, and the judges after it are not asked.
- A judge that is unsure hands over to the next one, which may overrule it. When none is sure enough, the last one that answered decides, and the answer stays unsure. A rule that should only act on a sure answer adds `.confident(x)`.
- A judge that fails, or cannot run here, hands over too. A lens left without an answer that way has failed, and `FAIL_MODE` decides.
- Every answer given on the way is kept in the result's `trail`.

Confidence is each judge's own scale, so the lens only compares it with thresholds, never one judge's with another's:

| Judge | Its confidence |
| --- | --- |
| `Judge.pattern` | 1 for a hit; `miss_confidence` (0.5 by default) for a miss, so a miss asks the next judge. Inside `Lens.pattern`, `Lens.pii` and `Lens.secrets`, a miss is 1 too. |
| A classifier (`Judge.typesafe`, `Judge.local`) | For a yes/no, how far the probability is from a coin flip: 0.75 is 87.5% yes or no. For a label, the label's probability. |
| `Judge.llm` | What the model says of itself; 0.5 when it says nothing. |
| A function, your own judge | What you return; 1 when you return none. |

So the order matters. List a judge after another only when you trust it more, since it overrules the earlier one's leaning. A model whose confidence is always high ends the chain every time it is asked, and passes every `.confident(x)` in a rule. Put it last, or alone.

Two judges you trust about equally can still share a lens. Then a rule decides what it means when they disagree. `L(name).disputed` is true when two models asked for the lens gave different answers, whichever of them stands:

```python
# Stop only when sure, and the judges agree.
Rule("no_dose_advice", when=L("dose_advice").is_true & L("dose_advice").confident(0.7) & ~L("dose_advice").disputed, then=Block())
# When in doubt, a person looks.
Rule("safeguarding", when=L("safeguarding").is_true | L("safeguarding").disputed, then=Queue("care"))
```

A second opinion that must always be asked, not only when the first judge is unsure, is a second lens with its own judge, and a rule that reads both.
