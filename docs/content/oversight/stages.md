---
title: Stages
sidebar:
  order: 7
---

A turn passes four stages. A lens runs at the stages its `stages` names, by default where its subject is first there to judge.

| Stage | Label | Runs | A rule can |
| --- | --- | --- | --- |
| `gate` | Before the model | On the question, before the model sees it | Block it, mask parts of it or take tools away |
| `tool` | While it works | On each tool call before it runs, and on each tool result before the model reads it | Block the tool call, take tools away, or mask the result |
| `finish` | Before the user sees it | On the finished answer; the stream is fixed when it ends | Mask or replace the answer, or block it |
| `reflect` | Afterwards | In the background, seconds after the reply | Queue the turn for review, notify, or mask the stored copy |

Gate reads the question, the tool stage reads tool calls, finish reads the answer, the exchange and the sources, and reflect reads all but tool calls.

Reflect and notifications run as `django-tasks` tasks on the `default` queue. Configure a worker backend so they run off the request. `manage.py check --deploy` warns when they run inline or never (`ai_sdk.oversight.W014`).

## Deadlines

Each inline stage has a deadline, `DEADLINE_MS`: the milliseconds it may add. The defaults are 1000 at the gate, 1000 per tool call and 2000 at finish. That is room for patterns, functions and a fast classifier. `None` means no limit. A judge still running at the deadline is abandoned. The lens fails, keeps the best answer it has for the record, and reflect asks again later. A dict value merges with the default, so `{"DEADLINE_MS": {"gate": 3000}}` keeps the other stages' deadlines.

## A model judge at the gate

A gate lens still running at the gate's deadline fails, and a failed lens counts as a match for the enforced rules that block, mask or take tools away. So the turn is blocked. Patterns before a model judge do not avoid this. A pattern miss is unsure (below the lens's `min_confidence`), so the judge is asked on every question the patterns let through, which is most of them. A slow judge then blocks ordinary questions.

When a model judge or a classifier service answers a lens an enforced gate rule reads, do one of these:

- Raise `DEADLINE_MS["gate"]` to the judge's timeout.
- Give the judge a timeout within the gate's deadline.
- Answer the lens with `Judge.local()`, which fits the gate.
- Move the lens to reflect.

```python
AI_SDK_OVERSIGHT = {
    "JUDGES": {
        "classifier": {"kind": "llm", "model": "your-small-model", "timeout": 2.5},
    },
    "DEADLINE_MS": {"gate": 3000, "tool": 3000},
}
```

The same holds for a tool-call lens against `DEADLINE_MS["tool"]`. `manage.py check --deploy` reports an enforced gate or tool rule that reads a lens whose external judge has a longer timeout than the stage's deadline (`ai_sdk.oversight.E013`).

## When things fail

A lens has failed when its judge raised, timed out, missed the stage's deadline, or was handed more text than it reads. Under `FAIL_MODE` `"closed"`, the default, an enforced rule that blocks, masks or takes tools away counts as matched when a lens it reads failed. A judge's outage then blocks the turns its rules guard rather than let them through unjudged. `"open"` lets them through and records the failure. A policy may set its own `fail_mode`. Anything but `"open"` is closed.

A block that only failed lenses made does not look like a content block. The person reads "Safety checks are unavailable right now, so this wasn't answered. Try again shortly." (the `oversight_unavailable` [error code](../serving/errors.md)), and in chat the message ends as an error: an `error` part with that code and finish reason `error`, not `content-filter`. The `data-oversight` notice says `"unchecked": true`. The same holds when a stage itself raised or the policy could not load. A block on what a lens did answer stays a content block, also when another rule failed beside it. Each such block logs one warning naming the turn, stage, policy, rules and what their lenses failed on:

```text
Oversight blocked turn 3f2c... on gate: policy studio, rule injection_in_question could not be checked (injection_question: classifier unavailable: APIConnectionError (ConnectError))
```

An external judge's failure is recorded as `unavailable: <error> (<the error it wraps>)`, never with the error's text, which may hold a URL or a key. A model judge's client does not retry: retries inside a judge's short timeout would only end in `timeout` and hide the cause.

`manage.py check` reports a broken policy, an unknown judge name or a deadline a judge cannot meet before a turn does. The [manual](../manual/oversight.md#system-checks) lists every check.

## When a turn breaks

A turn is written when its gate ends, before the model runs, with status `open` and what the gate decided. The SDK updates it when it closes. So a turn whose worker is killed, or whose response is never read, still leaves its row and its gate decisions. Reflection is queued when a turn closes and claimed by a worker under a lease, so a task delivered twice reflects it once. After three failed attempts it is `failed`. Schedule the sweep for both kinds of leftover:

```bash
python manage.py oversight_sweep --stale-after 30m --reflect-after 10m --limit 500
```

It marks turns still `open` after `--stale-after` as `interrupted` (a turn still running is closed as usual when it ends), and queues reflection again for turns whose task was lost or whose worker died holding the lease ([Commands](../manual/oversight.md#commands)).

A turn that ends in an error of its run (the model failed mid-stream, a tool raised, the client went away before finish) is closed with that error (`"disconnected"` for a client gone) and a blank outcome, unless a rule had already acted: it allowed nothing through.

Every notification has a stable `id`, the same however often a task sends it. A receiver drops repeats by it (the webhook's `webhook-id`).
