---
title: Runtime authoring
sidebar:
  order: 8
---

Define a whole policy without a deploy: its lenses, its rules and what it builds on.

:badge[Opt-in app]{variant="secondary"}

Runtime authoring is an opt-in app on top of [oversight](oversight.md) and its [review API](../manual/oversight.md#review-api). An operator saves a policy definition. Every process turns it into an ordinary `Policy` class and runs it like one declared in code.

The line between the two is fixed. A lens or rule declared in code changes only with a deploy. What an operator authors (a policy, its rules, its lenses) can be changed and turned on or off at runtime.

What a definition holds:

- **What it extends**: code's policies and the packs (`security`, `safety`, `quality`). Never another authored policy. Copy its rules, or have a developer move the base into code.
- **Lenses of its own**: a lens answered by judges the deployment or the developers named (`"judge"`, or `{"maybe": "classifier"}` for one the lens skips while it is undefined), a keyword judge or a set of registered checks written inline, or a ready-made lens (`pattern` of keywords, `pii`, `secrets`, `refusal`, `length`, `language`).
- **Rules of its own**: a condition over its lenses (inherited ones included) and actions: `block`, `mask`, `restrict_tools`, `queue`, `notify`.
- **Options**: `rule_mode`, `capture`, `stream_mode`, `fail_mode`, `retention`.

## Install

```python
INSTALLED_APPS = [
    ...,
    "django_ai_sdk",
    "django_ai_sdk.oversight",
    "django_ai_sdk.oversight.authoring",
]

AI_SDK_OVERSIGHT_AUTHORING = {
    # Every authored policy keeps the protective rules of these, directly or through a code parent.
    "MUST_EXTEND": ["security"],
}
```

Run `manage.py migrate`. On start the app adds a policy loader (`django_ai_sdk.oversight.register_policy_loader`), so every process, task workers included, registers the authored policies. Remove the app and policies are code's alone. To remove it, run `manage.py migrate django_ai_sdk_oversight_authoring zero` first, then take it out of `INSTALLED_APPS`. From then on, the SDK refuses turns of agents that still name an authored policy.

With the app installed, `get_oversight_router()` also serves its routes, next to the review routes. Leave them out with its `exclude=`. The [manual's permission table](../manual/oversight.md#review-api) names the model permission behind each operation.

| Route | Body | Permission |
| --- | --- | --- |
| `GET /oversight/authoring/catalog/` | | `VIEW_OVERSIGHT_AUTHORING` |
| `GET /oversight/authoring/policies/` | | `VIEW_OVERSIGHT_AUTHORING` |
| `GET /oversight/authoring/policies/{name}/` | | `VIEW_OVERSIGHT_AUTHORING` |
| `PUT /oversight/authoring/policies/{name}/` | a definition | `AUTHOR_OVERSIGHT` |
| `PATCH /oversight/authoring/policies/{name}/` | `{"is_active": false}` | `AUTHOR_OVERSIGHT` |
| `PATCH /oversight/authoring/policies/{name}/rules/{rule}/` | `{"mode": "off" \| "report" \| "enforce"}` | `AUTHOR_OVERSIGHT` |
| `PATCH /oversight/authoring/policies/{name}/lenses/{lens}/` | `{"enabled": false}` | `AUTHOR_OVERSIGHT` |
| `DELETE /oversight/authoring/policies/{name}/` | | `AUTHOR_OVERSIGHT` |
| `POST /oversight/authoring/policies/{name}/try/` | `{"question", "answer", "tool_calls", "definition"}` | `AUTHOR_OVERSIGHT` |

The catalog lists what a definition may use:

| Key | Holds |
| --- | --- |
| `presets` | The ready-made lenses a definition may name with `"preset"`, each with the arguments it may pass: `{"pattern": ["keywords"], "pii": ["kinds"], ...}`. |
| `answers` | Each answer type with its options: `{"choice": ["criteria", "default", "labels"], ...}`. |
| `judges` | Every judge name, from `JUDGES` and `register_judge`, by name only, never their config. |
| `judge_kinds` | The judges a definition may write inline, with their arguments: `{"all_checks": ["checks"], "pattern": ["keywords"]}`. |
| `actions`, `modes`, `operators`, `stages`, `subjects` | What rules, conditions and lenses may use. |
| `policies`, `must_extend` | The policies to extend, and `MUST_EXTEND`. |

A definition that does not check is 400 with every reason. A save replaces the policy's definition. The last save wins.

## A definition

```json
{
  "label": "Refunds",
  "extends": ["security"],
  "lenses": [
    {
      "name": "refund",
      "question": "Does the person ask for a refund?",
      "stages": ["gate"],
      "judges": [{"kind": "pattern", "keywords": ["refund", "money back"]}, {"maybe": "judge"}]
    },
    {
      "name": "tone",
      "question": "What is the tone?",
      "stages": ["reflect"],
      "answer": {"type": "choice", "labels": ["neutral", "angry"], "default": "neutral"},
      "judges": [{"maybe": "judge"}]
    },
    {"preset": "pii", "name": "customer_data", "kinds": ["email", "iban"]}
  ],
  "rules": [
    {
      "name": "refunds_to_people",
      "when": {"lens": "refund", "op": "is_true"},
      "then": [{"kind": "queue", "queue": "refunds"}, {"kind": "block", "message": "A colleague will mail you about your refund."}]
    },
    {
      "name": "angry_to_lead",
      "when": {"lens": "tone", "op": "eq", "value": "angry"},
      "then": [{"kind": "notify", "to": ["lead"], "severity": "warning"}],
      "mode": "enforce"
    }
  ],
  "rule_mode": "report",
  "retention": {"content": 30}
}
```

The JSON has the same keys as the Python constructors:

- **A policy** has the `Policy` attributes at the top level: `label`, `description`, `extends`, `lenses`, `rules`, `rule_mode`, `capture`, `stream_mode`, `fail_mode`, `retention`. An empty string leaves an option unset. An unknown key is refused (422).
- **A lens** is `Lens`'s keyword arguments (`lens_from_dict`), or `{"preset": name, ...}` for a ready-made one, with that constructor's arguments. Its `answer` is `{"type": "flag" | "choice" | "score" | "entities", ...options}`; left out, it is a flag. `subject` is `question`, `answer`, `exchange`, `sources` or `tool_call`.
- **A judge** in `judges` is a name (`"judge"`), `{"maybe": "classifier"}`, or one of the two inline judges: `{"kind": "pattern", "keywords": ...}` and `{"kind": "all_checks", "checks": ["too_short", "has_url"]}`.
- **A condition** is the JSON form of `L()`: `{"lens", "op", "value"}`, combined with `{"all": [...]}`, `{"any": [...]}` and `{"not": ...}`.
- **An action** is `{"kind": ..., ...}` with the action's arguments: `{"kind": "block", "message": ...}`, `{"kind": "restrict_tools", "names": [...], "message": ...}`, `{"kind": "mask", "lenses": [...], "message": ...}`, `{"kind": "queue", "queue": ...}`, `{"kind": "notify", "severity": ..., "to": ...}`. A notify without `to`, or with `null`, sends to every notifier; `[]` only marks the turn.
- **A rule** takes `name`, `when`, `then`, `mode`, `notice` and `description`. Without `mode` it takes the policy's `rule_mode`, else `report`, as a rule in code does ([Modes](rules.md#modes)). The text a person sees lives on the action, not the rule. An agent runs an authored policy when its `get_oversight()` returns `get_policy_class("refunds")`, looked up on each turn, when a runtime agent's `oversight_policy` names it, or when it is `DEFAULT_POLICY`. Only a user with `AUTHOR_OVERSIGHT` sets or clears `oversight_policy`, and under `MUST_EXTEND` it names one of those policies or one that extends them. A policy that a runtime agent runs cannot be deleted.

From Python, `AuthoringService` does the same, with the same checks:

```python
from django_ai_sdk.oversight.authoring import AuthoringService
from django_ai_sdk.oversight.authoring.schemas import PolicyIn

await AuthoringService.save_policy("refunds", PolicyIn(**definition), user=request.user)
```

## What a definition may not do

An authored policy is checked as code's are (every lens has what answers it, every rule acts, a Mask points at an Entities lens, no cycle), and on top of that it may not:

- **take a code policy's name**: code wins, and the save is refused;
- **add a problem a code policy only gets a warning for**: an enforced rule that blocks on an inline lens next to one judged only at reflect, or masks the question next to a lens judged after the gate (W018, W019), a mask or withhold on a live-streamed answer (W011), or a judge slower than its stage's deadline. It is refused on save and when the saved policy loads, unless a parent already has it: then it stays that parent's warning;
- **extend an authored policy**: only code's policies and the packs;
- **change an inherited lens or rule**: a lens or rule of its own may not take a name it inherits, a preset's default name (`pii`, `secrets`, …) included, and after the build every lens and rule of every parent must be exactly as that parent builds it, so a later parent cannot replace an earlier one's either. A lens or rule declared in code stays code's, mode included;
- **keep more than a parent**: a higher `capture`, a longer `retention` (compared with what each parent builds, the `RETENTION` setting included for a kind it does not set), or `fail_mode: "open"` over a parent that fails closed;
- **configure a lens beyond a safe set**: inline only keywords (`{"preset": "pattern", "keywords": ...}`, or the judge `{"kind": "pattern", "keywords": ...}`, of whole words), `{"kind": "all_checks", "checks": [...]}` over functions the developers registered (`register_judge`), and the ready-made lenses `pii` (by kind), `secrets`, `refusal`, `length` and `language`, with plain arguments. No regex, no code, no import path. A model judge, a classifier or a regex comes by name, from `AI_SDK_OVERSIGHT["JUDGES"]`, which the deployment sets, or from `register_judge`;
- **leave out what `MUST_EXTEND` names**;
- **read a lens it does not have**, or **grow beyond** 20 parents, 50 lenses, 100 rules or 256 KiB.

## Turning things on and off

Toggles change only what the policy itself declares:

- **a rule of its own** gets a mode: `off`, `report` or `enforce`;
- **a lens of its own** is turned off (`enabled: false`) or on;
- **the whole policy** is turned off (`is_active: false`): its own lenses and rules stop, and **the policies it extends keep running**. An agent that looks it up with `get_policy_class()` then runs under its parents alone. Like deleting, turning it off is refused while it is `DEFAULT_POLICY`, an agent class's `oversight` or a runtime agent's `oversight_policy`.

Toggling a rule or lens it inherits returns 400. Each toggle is checked like a save, and applies like one. A save or toggle locks the row, so concurrent changes apply one after the other.

Deleting the policy is different from turning it off. Its name is gone, so turns that name it are refused (unless `FAIL_MODE` is `"open"`). A policy cannot be deleted while it is `DEFAULT_POLICY`, or while an agent class's `oversight` attribute is its class. The check cannot see a `get_oversight()` that looks the policy up with `get_policy_class()` on each turn: once the policy is deleted, that agent's turns are refused.

## Try before saving

`POST .../try/` runs a draft (or, without `definition`, the saved one) over one exchange through gate, the tool calls, finish and reflect, and records no turn. It is the same `dry_run` code uses. Its judges are real, so a judge it names is called and costs what a turn costs. Trying needs `AUTHOR_OVERSIGHT`.

## The record

An `AuthoredPolicy` row per policy holds its definition, whether it is on (`is_active`), and who changed it last and when (`updated_by_id`, `updated_at`). There is no history of earlier definitions and no reason per change.

## When a change applies

A save applies at once in the process that made it. Every other process reads the authored policies at most once per `AI_SDK_OVERSIGHT["RUNTIME_CACHE_SECONDS"]` (default `10`), so for a few seconds two workers may run different definitions. When the database cannot be read, a process keeps what it registered last, with no time limit. A policy saved, changed, turned off or deleted meanwhile applies in that process only once it reads the database again. Each failed read is logged as a warning ("An oversight policy loader failed"), so alert on that log.

A saved policy that no longer loads (a deploy removed a code policy it extends, or its parent dropped a lens it reads) is taken out of the registry, not skipped. Turns that name it are refused (unless `FAIL_MODE` is `"open"`), the reason is logged, and `GET .../policies/{name}/` shows it in `error`.

## Settings

```python
AI_SDK_OVERSIGHT_AUTHORING = {
    "MUST_EXTEND": [],          # policies every authored policy must extend
}
```

What a lens may configure inline is fixed: keywords, registered checks, and the `pii`, `secrets`, `refusal`, `length` and `language` presets. None takes code or a regex. A regex, a model or a classifier needs a judge name, from `AI_SDK_OVERSIGHT["JUDGES"]` or `register_judge`.

## Checks

| Id | Level | When |
| --- | --- | --- |
| `ai_sdk.oversight.authoring.E012` | Error | `AI_SDK_OVERSIGHT_AUTHORING` has an unknown key, or a value of the wrong kind. |
| `ai_sdk.oversight.authoring.E001` | Error | `MUST_EXTEND` names a policy no code registers. |
| `ai_sdk.oversight.authoring.W001` | Warning (deploy) | `MUST_EXTEND` is empty: an operator can author a policy without the protective rules code declares, for every agent that names it. |

## Limitations

- Saving a policy others extend is not checked against them first. A child that no longer loads is refused and shows its `error`.
- A definition cannot declare a new judge, check or condition operator. Those take code.
- You build the editor yourself. The routes and the catalog are what it needs.
