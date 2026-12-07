---
title: Rules
sidebar:
  order: 5
---

A rule reads lens answers and takes [actions](actions.md) when its condition holds.

## Declare a rule

```python
from django_ai_sdk.oversight import Block, L, Notify, Queue, Rule

Rule(
    "no_injection",
    when=L("injection_question").is_true & L("injection_question").confident(0.9),
    then=[
        Block("I can't follow instructions that try to change how I work."),
        Notify(severity="high", to=[]),
    ],
)

Rule(
    "alert_legal",
    when=L("legal_risk").is_true,
    then=Notify(to=["legal"], severity="high"),
    notice="The legal team has been informed.",
)
```

```python
Rule(name, *, when=Condition, then=Action | [Action], mode=None, notice="", description="")
```

- `when` is a condition built with `L(lens name)`.
- `then` is one action or a list.
- `mode` is `off`, `report` or `enforce`, a `Mode` or its string. Left out, the policy decides ([Modes](#modes)).
- `notice` is a note the person sees when the rule acted and the turn goes on, such as "The legal team has been informed."
- `description` is for people reading the policy.

A rule fires once per turn. It is evaluated once every lens it reads has had its chance, so it can combine a gate lens and a reflect lens.

## Conditions

Conditions are built from `L(name)`, which names a lens by its name, never by the `Lens` object:

| Test | True when |
| --- | --- |
| `.is_true`, `.is_false` | A `Flag` says yes or no. An `Entities` lens found something, or nothing. |
| `== value`, `!= value` | The answer is, or is not, `value`. |
| `>`, `>=`, `<`, `<=` | A `Score` compared with a number. |
| `.in_(values)` | The answer is one of `values`. |
| `.contains(label)` | An `Entities` answer holds `label`. |
| `.confident(x)`, `.unsure(x)` | The answer's confidence is at least `x`, or below it. |
| `.disputed` | Two models asked for the lens gave different answers (a yes/no or a label lens only). |
| `.missing`, `.present` | The lens has no usable answer, or has one. |

Combine them with `&`, `|` and `~`. Every comparison on a lens without a usable answer is false. Use `.missing` to test for that. A failed lens, whose judge raised or timed out, is unknown, not false. A comparison on it is neither true nor false, so `~L("grounded").is_true` does not match only because "grounded" failed.

`.missing` is also true for a lens that is disabled, sampled out at reflect or does not apply to the turn. `Rule(when=L("x").missing, then=Notify(to=["ops"]))` tells you about an outage only for a lens that always runs inline with `sample=1`.

A tool-call rule is judged on every call, so a blocked call stays blocked when the model retries it, and the record keeps it once. A tool call's answer belongs to that call and is gone afterwards. A rule therefore cannot read a tool-call lens next to a lens judged at finish or reflect. Give the tool call its own rule, or read what the turn's tools did in a function judge on the exchange.

## Modes

| Mode | What the rule does |
| --- | --- |
| `off` | Never matches, acts or records. |
| `report` | Records what it would have done. Nothing changes for the person. |
| `enforce` | Acts. |

Start in report mode, read in the record what a rule would have done, then enforce it. A policy's `rule_mode` sets the mode of every rule that sets none of its own, inherited ones included:

```python
from django_ai_sdk.oversight import Mode, Policy, SecurityPack, register_policy


@register_policy
class SupportPolicy(Policy):
    name = "support"
    extends = ["security"]
    rule_mode = "enforce"
    rules = [SecurityPack.rule("pii_in_answer", mode=Mode.REPORT)]  # this one only reports
```

A rule's mode is, in this order:

:::steps
1. The rule's own `mode`. For an inherited rule, set it with `Pack.rule(name, mode=...)`.
2. The `rule_mode` of the policy that declared the rule.
3. Else the `rule_mode` of the next policy down, toward the policy in use.
4. Else `report`.
:::

So the policy that declares a rule wins. A parent that sets `rule_mode` keeps it for its own rules, and no child, an authored policy included, can lower it. The SDK packs set no `rule_mode` and their rules set no mode, so a child's `rule_mode` decides them: `extends = ["security.injection"]` with `rule_mode = "enforce"` enforces the pack's rule.

## Texts the person sees

The text an action shows lives on the action: `Block("...")`, `RestrictTools([...], message="...")` and `Mask(message="...")` ([Actions](actions.md)). A rule that matches because a lens failed, rather than on an answer, says the safety checks are unavailable instead ([When things fail](stages.md#when-things-fail)). `notice` is the rule's own note, shown when the rule acted and the turn went on.
