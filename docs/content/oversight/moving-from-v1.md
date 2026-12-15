---
title: Moving from v1
sidebar:
  order: 9
---

Every v1 name oversight v2 removed is listed here with what replaces it. Decisions, records and block texts stay as v1 recorded them, except where a section says otherwise. Every name below imports from `django_ai_sdk.oversight`.

## Lenses

One class, `Lens`, replaces the lens kinds, the preset classes and the pack lens classes. A lens is always an instance, and `name` is required.

| v1 | v2 |
| --- | --- |
| `JudgeLens(...)`, a `JudgeLens` subclass | `Lens(...)` |
| `PatternLens(...)` | `Lens.pattern(name=..., ...)` |
| `CheckLens(validators=[...])` | `Lens(judges=[...], min_confidence=0)` with [function judges](#checks-and-validators) |
| `PIILens`, `SecretsLens`, `RefusalLens` | `Lens.pii()`, `Lens.secrets()`, `Lens.refusal()` |
| `LengthLens`, `LanguageLens`, `EmptyRetrievalLens`, `ToolErrorsLens` | `Lens.length()`, `Lens.language()`, `Lens.empty_retrieval()`, `Lens.tool_errors()` |
| `PromptInjection`, `Exfiltration`, `SelfHarm`, `HarmQuestion`, `HarmAnswer`, `Groundedness`, `ContextRelevance`, `AnswerRelevance`, `TakenFrom`, `Helpfulness` | `SecurityPack.lens("injection_question")`, and so on, from the pack that declares it |
| A lens class in `lenses` | An instance |

Before:

```python
class Complaint(JudgeLens):
    name = "complaint"
    question = "Does the customer complain?"
    answer = Score
    judges = ["judge"]

pii = PIILens(stages=(Stage.FINISH,))
```

After:

```python
complaint = Lens(
    name="complaint",
    question="Does the customer complain?",
    answer=Score(),
    judges=["judge"],
)

pii = Lens.pii(stages=[Stage.FINISH])
```

The ready-made constructors keep their v1 default names (`pii`, `secrets`, `refusal`, ...). A model judge's JSON schema title is now the lens name in CamelCase plus `Answer` (`ComplaintAnswer`). It was the class name plus `Answer`, so a lens whose class name differed from its name, or a plain `JudgeLens(...)` instance (`JudgeLensAnswer`), sends a new title. The SDK's own lenses keep their v1 titles.

### Answer options

The answer options moved from the lens onto the answer type, which is now an instance:

| v1, on the lens | v2 |
| --- | --- |
| `answer = Flag`, `yes=`, `no=` | `answer=Flag(yes=..., no=...)` |
| `answer = Choice`, `labels=`, `default=`, `criteria=` | `answer=Choice(labels=[...], default=..., criteria={...})` |
| `answer = Score`, `low=`, `middle=`, `high=` | `answer=Score(low=..., middle=..., high=...)` |
| `answer = Entities`, `labels=`, `per_source=` | `answer=Entities(labels=[...], per_source=True)` |

Before:

```python
user_tone = JudgeLens(
    name="user_tone",
    answer=Choice,
    labels=["neutral", "angry"],
    default="neutral",
    judges=["judge"],
)
```

After:

```python
user_tone = Lens(
    name="user_tone",
    answer=Choice(labels=["neutral", "angry"], default="neutral"),
    judges=["judge"],
)
```

## Judges

One class, `Judge`, with a named constructor per engine. The classes are gone from the public names. Their answers are recorded under the same names as in v1 (`patterns`, `local`, `typesafe`, `judge:<model>`).

| v1 | v2 |
| --- | --- |
| `PatternJudge(patterns, keywords=...)` | `Judge.pattern(patterns=..., keywords=...)` |
| `LLMJudge(model=...)` | `Judge.llm(model=...)` |
| `LocalClassifier(...)` | `Judge.local(...)` |
| `TypeSafe(...)` | `Judge.typesafe(...)` |
| `Maybe("classifier")` | `Judge.maybe("classifier")` |
| `{"class": "LLMJudge", ...}` in a lens's `judges` | `Judge.llm(...)` |
| A subclass that overrides `TEXT_CHARS` | `text_chars=` on `Judge.llm`, `Judge.local` and `Judge.typesafe` |
| `register_validator(name)` | `register_judge(name)` |

Before:

```python
refund = JudgeLens(
    name="refund",
    question="Does the customer ask for money back?",
    judges=[PatternJudge({"refund": [r"\brefund\b"]}), Maybe("classifier"), "judge"],
)
```

After:

```python
refund = Lens(
    name="refund",
    question="Does the customer ask for money back?",
    judges=[Judge.pattern(patterns={"refund": [r"\brefund\b"]}), Judge.maybe("classifier"), "judge"],
)
```

### `JUDGES` and `NOTIFIERS`

Settings values are dicts only. A judge names its constructor with `"kind"`. `"class"` is only for a dotted path to a `Judge` subclass of your own. A `Judge` instance is named with `register_judge` instead, and one judge name can no longer point to another.

Before:

```python
AI_SDK_OVERSIGHT = {
    "JUDGES": {
        "classifier": {"class": "LLMJudge", "model": "small", "timeout": 2.5},
        "local": {"class": "LocalClassifier"},
        "service": TypeSafe(),
        "judge": "classifier",
    },
    "NOTIFIERS": [LogNotifier(), "WebhookNotifier"],
}
```

After:

```python
AI_SDK_OVERSIGHT = {
    "JUDGES": {
        "classifier": {"kind": "llm", "model": "small", "timeout": 2.5},
        "local": {"kind": "local"},
        "service": {"kind": "typesafe"},
        "judge": {"kind": "llm", "model": "small", "timeout": 2.5},
    },
    "NOTIFIERS": [{"class": "LogNotifier"}, {"class": "WebhookNotifier", "url": "https://..."}],
}
```

A notifier keeps `"class"`, with a short name for the SDK's own (`LogNotifier`, `WebhookNotifier`) or a dotted path to your own.

## Checks and validators

A check is a function `(text, context)` in a lens's `judges`. It returns its answer. `Violation` is gone.

| v1 | v2 |
| --- | --- |
| `raise Violation("reason")` | `return Answer(value=True, rationale="reason")` |
| No exception | `return False` (or `None` on a `Flag` lens) |
| `CheckLens(validators=[a, b])`, reasons joined | `Lens(judges=[Judge.all_checks([a, b])], min_confidence=0)` |
| A validator `fn(text)` | `fn(text, context)`: the signature is exactly two arguments (`ai_sdk.oversight.E017`) |
| A `CheckLens` subclass with `check()` returning a value | A function returning the value |
| `check()` returning `None` to abstain | A `Judge` subclass whose `answer()` returns `None` |
| `CheckLens(timeout=5.0)` | `register_judge("lookup", lookup, timeout=5.0)` |

Before:

```python
@register_validator("too_short")
def too_short(text):
    if len(text) < 5:
        raise Violation("shorter than 5 characters")

short = CheckLens(name="short", validators=["too_short"])
```

After:

```python
@register_judge("too_short")
def too_short(text, context):
    if len(text) < 5:
        return Answer(value=True, rationale="shorter than 5 characters")
    return False

short = Lens(name="short", judges=["too_short"], min_confidence=0)
```

A function is always final, so `judges=[a, b]` stops at `a`. Use `Judge.all_checks([a, b])` for v1's "yes if any says yes". An unknown function name is now `ai_sdk.oversight.E004` at check time, as an unknown judge name always was, not a policy that fails to register.

## Policies and packs

| v1 | v2 |
| --- | --- |
| `LensPack(SecurityPack.lenses, "secrets_question", stages=...)` | `SecurityPack.lens("secrets_question", stages=...)`, one call per lens |
| `RulePack(SecurityPack.rules, "secrets_in_question", mode=..., notice=...)` | `SecurityPack.rule("secrets_in_question", mode=..., notice=...)`, one call per rule |
| `RulePack(SecurityPack.rules, mode=Mode.ENFORCE)` to raise a pack's rules | `rule_mode = "enforce"` on the policy |
| `LensPack(SecurityPack.lenses)` with no names, or a nested list in `lenses` or `rules` | `extends`, or `*` to unpack a list |
| `build_policy(name)` | `await resolve_policy(name)` |
| `build_policy(name, policy_class=Draft)` | `await resolve_policy(name, policy_class=Draft)` |
| `dry_run("support", ...)` | `dry_run(await resolve_policy("support"), ...)` |
| `add_policy_loader(loader)` | `register_policy_loader(loader)` |
| A class named on an agent without `@register_policy` | `@register_policy` on the class. An unregistered class now blocks its turns. |

Before:

```python
class SupportPolicy(Policy):
    name = "support"
    lenses = [LensPack(SecurityPack.lenses, "secrets_question", "exfiltration_answer")]
    rules = [RulePack(SecurityPack.rules, "secrets_in_question", "exfiltration_in_answer", mode=Mode.ENFORCE)]
```

After:

```python
@register_policy
class SupportPolicy(Policy):
    name = "support"
    lenses = [SecurityPack.lens("secrets_question"), SecurityPack.lens("exfiltration_answer")]
    rules = [SecurityPack.rule("secrets_in_question"), SecurityPack.rule("exfiltration_in_answer")]
    rule_mode = "enforce"
```

Or take the pack whole: `extends = ["security"]`.

The SDK ships only the `security` pack, with `secrets_question`, `secrets_tool_call` and `exfiltration_answer`. The `safety` and `quality` packs, `default`, the `security.*` parts, `INJECTION_PATTERNS` and the lenses `injection_question`, `pii_question`, `pii_tool_call`, `pii_answer` and their rules are gone. A policy that took one declares it itself: `Lens.pii(name="pii_question")`, `Lens.refusal()`, `Lens.empty_retrieval()`, or a `Lens` with the question and judges it needs. `DEFAULT_POLICY = "default"` becomes `"security"` or a policy of your own.

## Rules and actions

| v1 | v2 |
| --- | --- |
| `Alert(severity="high")` | `Notify(severity="high", to=[])` |
| `Notify(severity="high")` | Unchanged: it sends to every notifier |
| `Rule(..., message="Text")` with a `Block()` | `Block("Text")` |
| `Rule(..., message="Text")` with a `RestrictTools(...)` | `RestrictTools([...], message="Text")` |
| `Rule(..., message="Text")` with a `Mask()` | `Mask(message="Text")`, shown when the mask cannot run and blocks |
| `Rule(when={...dict...})` | `Rule(when=L(...)...)` |
| `Rule(mode=Mode.REPORT)` by default | `mode=None`: the policy's `rule_mode`, else report ([Modes](rules.md#modes)) |

Before:

```python
Rule(
    "no_refunds_here",
    when=L("refund").is_true,
    then=[Block(), Alert(severity="high")],
    message="A colleague will mail you about your refund.",
    mode=Mode.ENFORCE,
)
```

After:

```python
Rule(
    "no_refunds_here",
    when=L("refund").is_true,
    then=[Block("A colleague will mail you about your refund."), Notify(severity="high", to=[])],
    mode=Mode.ENFORCE,
)
```

Two record changes come with this. A rule that used `Alert` records `{"kind": "notify", "severity": ..., "to": []}`. A `Notify` without `to` records `"to": null`, where v1 recorded `[]`, so a record tells send-to-all (`null`) from mark-only (`[]`). A `Block` records the text that was shown, so a v1 rule that set `Rule(message=...)` now records that text, not the block's default.

## Agents and turns

| v1 | v2 |
| --- | --- |
| `oversight = "support"` on an agent | `oversight = SupportPolicy` |
| `run(oversight="strict")` | `run(oversight=Strict)` |
| `run(oversight="")` | `run(oversight=False)` |
| `get_oversight()` returning `"refunds"` | `return get_policy_class("refunds")` |
| `TurnRequest(oversight="support")` | `TurnRequest(oversight=SupportPolicy)` |
| `oversight.turns.turn(...)`, `OpenTurn` | `open_turn(...)` |
| `TurnGuard.start(...)` by hand | `async with open_turn(...) as t:` and `t.guard` |
| `apply_oversight(agent)` | `run_with_oversight(agent, messages)`. Outside a turn it runs under `DEFAULT_POLICY`; for v1's run without a turn, pass `turn=TurnRequest(oversight=False)` |
| `merge_oversight_hooks(hooks)` | `run_with_oversight(agent, messages)`, which merges the hooks |
| `forget_thread(thread_id)` | `forget_turns(Turn.objects.filter(thread_id=thread_id))` |

A name in Python raises `TypeError`. Names stay where text is all there is: `DEFAULT_POLICY`, stored agents and authored policies.

Before:

```python
async with turn(Helpdesk(), channel="import", input=text) as t:
    text = await t.gate()
    summary = await t.finish(await call_model(text))
```

After:

```python
async with open_turn(Helpdesk(), channel="import", input=text) as t:
    text = await t.gate()
    summary = await t.finish(await call_model(text))
```

`open_turn` joins an outer turn with the same policy, where `TurnGuard.start` opened a second one.

## Authored JSON

The [authoring app](oversight-authoring.md)'s definitions now use the constructors' keyword arguments. The routes and status codes are the same; the bodies changed. A body in the old shape is refused, and stored definitions move with the migration.

| v1 | v2 |
| --- | --- |
| `"options": {"capture": ..., "retention": ...}` | `"capture"`, `"stream_mode"`, `"fail_mode"`, `"retention"` and the new `"rule_mode"` at the top level. `"options"` is refused (422). |
| `{"kind": "judge" \| "check" \| "pattern", ...}` | `Lens`'s keyword arguments, without `"kind"` |
| `{"kind": "pattern", "keywords": ...}` as a lens | `{"preset": "pattern", "name": ..., "keywords": ...}` |
| `"answer": "choice", "labels": [...]` flat on the lens | `"answer": {"type": "choice", "labels": [...]}` |
| `{"alias": "classifier", "optional": true}` | `{"maybe": "classifier"}` |
| `{"class": "PatternJudge", "keywords": ...}` | `{"kind": "pattern", "keywords": ...}` |
| `"validators": ["too_short", "shouting"]` | `"judges": [{"kind": "all_checks", "checks": ["too_short", "shouting"]}]` |
| `"subject": "input"`, `"output"` | `"subject": "question"`, `"answer"` |
| Rule `"message"` | `"message"` on the `block`, `restrict_tools` or `mask` action |
| `{"kind": "alert", "severity": ...}` | `{"kind": "notify", "severity": ..., "to": []}` |
| `try/` body `{"input", "output"}` | `{"question", "answer"}` |
| Catalog `lens_kinds`, `inline`, `aliases`, `validators`, `answers: [names]` | `presets`, `judges` (one list of names), `judge_kinds`, `answers: {type: [options]}` |

Before:

```json
{
  "extends": ["security"],
  "lenses": [
    {"kind": "judge", "name": "tone", "subject": "input", "answer": "choice", "labels": ["neutral", "angry"],
     "judges": [{"alias": "judge", "optional": true}]}
  ],
  "rules": [
    {"name": "angry", "when": {"lens": "tone", "op": "eq", "value": "angry"},
     "then": [{"kind": "block"}, {"kind": "alert", "severity": "high"}], "message": "Please stay polite.", "mode": "enforce"}
  ],
  "options": {"retention": {"content": 30}}
}
```

After:

```json
{
  "extends": ["security"],
  "lenses": [
    {"name": "tone", "subject": "question", "answer": {"type": "choice", "labels": ["neutral", "angry"]},
     "judges": [{"maybe": "judge"}]}
  ],
  "rules": [
    {"name": "angry", "when": {"lens": "tone", "op": "eq", "value": "angry"},
     "then": [{"kind": "block", "message": "Please stay polite."}, {"kind": "notify", "severity": "high", "to": []}], "mode": "enforce"}
  ],
  "retention": {"content": 30}
}
```
