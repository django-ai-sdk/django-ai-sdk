---
title: Policies
sidebar:
  order: 2
---

A policy bundles lenses and rules. It is a class, and agents name the class.

## Declare a policy

```python
from django_ai_sdk.oversight import (
    Block,
    Choice,
    Judge,
    L,
    Lens,
    Policy,
    Queue,
    Rule,
    Stage,
    register_policy,
)

topic = Lens(
    name="topic",
    question="What is the message about?",
    answer=Choice(
        labels=["billing", "hr", "other"],
        criteria={"billing": "Invoices, refunds, payments.", "hr": "Salary, leave, contracts."},
    ),
    # The question (the default subject), in the background: routing needs no hurry.
    stages=[Stage.REFLECT],
    judges=[Judge.maybe("classifier"), Judge.maybe("judge")],
)


@register_policy
class SupportPolicy(Policy):
    name = "support"
    extends = ["security"]
    lenses = [topic]
    rules = [
        Rule("hr_goes_to_people", when=L("topic") == "hr", then=Queue("hr")),
        Rule("secrets_in_question", when=L("secrets_question").is_true, then=Block(), mode="enforce"),
    ]
```

`@register_policy` registers the class, in any module. The SDK imports an installed app's `oversight.py` on startup, so that is a good place for it. It is the only way to register a policy: a turn that names a class nobody registered is blocked (`ai_sdk.oversight.E009`).

A lens or rule declared on the policy replaces an inherited one of the same name, in its place. So the `secrets_in_question` above, which blocks instead of masking, replaces the security pack's.

A policy has these attributes:

| Attribute | Default | Means |
| --- | --- | --- |
| `name` | required | The name records, `DEFAULT_POLICY` and authored policies use. |
| `label`, `description` | `""` | For people. |
| `extends` | `[]` | Policies by name, whose lenses and rules this one inherits. |
| `lenses` | `[]` | `Lens` instances ([Lenses](lenses.md)). |
| `rules` | `[]` | `Rule` instances ([Rules](rules.md)). |
| `rule_mode` | not set | The mode of every rule that sets none of its own, inherited ones included ([Modes](rules.md#modes)). |
| `capture` | inherited | How much of a turn's content the record keeps: `none`, `metadata`, `masked`, `full`. `CAPTURE` caps it. |
| `stream_mode` | inherited | `auto` or `live` ([auto and live](oversight.md#what-the-person-sees-auto-and-live)). |
| `fail_mode` | inherited | `closed` or `open` ([When things fail](stages.md#when-things-fail)). |
| `retention` | inherited | Days to keep `content` and `metadata`, either alone. |

`lenses` and `rules` hold instances only. A list goes in with `*`: `rules = [*OtherPolicy.rules, ...]`. A rule may only read lenses its policy has, or the policy does not resolve (`ai_sdk.oversight.E002`) and its turns are blocked.

## Start from the pack

The SDK ships one pack, `security`: secrets in the question and tool calls, and answers whose links could leak data. The [manual](../manual/oversight.md#packs) lists its lenses and rules. To put every agent that names no policy of its own under it:

```python
AI_SDK_OVERSIGHT = {
    "DEFAULT_POLICY": "security",   # every agent that names no policy of its own
}
```

Every turn on the SDK's entry points is then recorded and the pack's rules report, so nothing is blocked. Its lenses are answered by patterns, so they need no model. The rules set no mode, so `rule_mode = "enforce"` on a policy that extends the pack raises them:

```python
from django_ai_sdk.oversight import Policy, register_policy


@register_policy
class SupportPolicy(Policy):
    name = "support"
    extends = ["security"]
    rule_mode = "enforce"
```

## Take single parts

To take single lenses and rules, name them on the class that declares them: `Pack.lens(name, **changes)` and `Pack.rule(name, **changes)`, where `Pack` is a policy class such as `SecurityPack`. Changes are optional:

```python
from django_ai_sdk.oversight import Mode, Policy, SecurityPack


class SupportPolicy(Policy):
    name = "support"
    lenses = [
        SecurityPack.lens("secrets_question"),
        SecurityPack.lens("exfiltration_answer"),
        topic,
    ]
    rules = [
        SecurityPack.rule("exfiltration_in_answer"),
        SecurityPack.rule("secrets_in_question", mode=Mode.ENFORCE),
    ]
```

Each call returns a copy, so a change holds only here. A rule takes changes to `mode`, `notice`, `when`, `then` and `description`. A lens takes any of its fields. A ready-made lens is built again by its constructor with the changes, so a change such as `patterns` on a `Lens.secrets` is applied as the constructor applies it:

```python
from django_ai_sdk.oversight import SECRET_PATTERNS, SecurityPack

SecurityPack.lens("exfiltration_answer", sample=0.5)
SecurityPack.lens("secrets_question", patterns={**SECRET_PATTERNS, "internal_token": [r"\bitk_[A-Za-z0-9]{32}\b"]})
```

An unknown name raises `ImproperlyConfigured`, a change a lens or rule does not have `TypeError`. `Pack.lens` and `Pack.rule` take only the class's own parts, not the ones it inherits.

## Resolve a policy

`await resolve_policy("support")` returns the `ResolvedPolicy`: the policy with its parents and the settings applied, after the policy loaders ran. It comes from a cache, which clears when settings change or a policy registers. `invalidate_policy(name)` clears it for that policy and every policy that extends it. An unknown or broken policy raises `LookupError` with the reason. `resolve_policy("support", policy_class=Draft)` builds a draft class under that name instead, uncached, so you can try it before registering it. [`dry_run`](../manual/oversight.md#testing) takes the result.

`ResolvedPolicy.sources` gives, for each lens (`lens:<name>`), rule (`rule:<name>`) and policy option (`policy.capture`, ...), the name of the policy that declared it. The extended policies come first and the class wins.

A policy that fails to load, for example because of a missing parent or a cycle, blocks its agents' turns. Only `FAIL_MODE = "open"` leaves them unguarded. The reason is logged.

## Policies registered at runtime

An app can register whole policies at runtime. It adds a loader with `register_policy_loader(loader)`. The loader is an `async` callable that registers policies (`register_policy`) and removes them (`unregister_policy`). The SDK awaits it before policy lookups, at most once per `RUNTIME_CACHE_SECONDS`, and again after `invalidate_policy()`. The [authoring app](oversight-authoring.md) is one such loader. A loader is code and is trusted like code.

An agent runs such a policy when its `get_oversight()` returns `get_policy_class(name)`, the class registered under that name. A turn runs the policy loaders before it calls `get_oversight()`. An unknown name raises `LookupError`, so the turn is blocked unless `FAIL_MODE` is `"open"`.

```python
from django_ai_sdk import Agent
from django_ai_sdk.oversight import get_policy_class


class SupportAgent(Agent):
    async def get_oversight(self, *, channel, user, **kwargs):
        return get_policy_class("refunds")
```
