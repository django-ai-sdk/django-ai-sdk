---
title: Lenses
sidebar:
  order: 3
---

A lens asks one typed question about every turn. It asks its [judges](judges.md), quickest first, and keeps the answer. [Rules](rules.md) read it by the lens's name.

## Declare a lens

A lens is an instance of `Lens`. `name` is required, and answers key on it, so renaming a lens starts a new series:

```python
from django_ai_sdk.oversight import Judge, Lens, Stage, Subject

refund = Lens(
    name="refund",
    question="Does the person ask for money back?",
    judges=[Judge.pattern(keywords={"refund": ["refund", "money back"]}), Judge.maybe("judge")],
)

answer_tone = Lens(
    name="answer_tone",
    question="Is the answer rude?",
    subject=Subject.ANSWER,
    stages=[Stage.FINISH, Stage.REFLECT],
    judges=["judge"],
)
```

| Field | Default | Means |
| --- | --- | --- |
| `name` | required | The key within the policy. Rules name the lens by it: `L("refund")`. |
| `question` | `""` | The question a model judge is asked, verbatim. |
| `guidance` | `""` | Scale anchors and edge cases for a model judge. |
| `answer` | `Flag()` | The answer type, with its options ([below](#answer-types)). |
| `judges` | `[]` | Who answers, in order ([Judges](judges.md)). |
| `label` | `""` | A readable name; defaults to the name. |
| `subject` | `Subject.QUESTION` | What the lens reads: `QUESTION`, `ANSWER`, `EXCHANGE` (both), `SOURCES`, `TOOL_CALL`. |
| `stages` | by subject | When it runs ([Stages](stages.md)). Empty: where the subject is first there to judge: the question at `gate`, a tool call at `tool`, the answer, the exchange and the sources at `finish`. |
| `min_confidence` | `0.75` | An answer below it asks the next judge ([How a lens decides](judges.md#how-a-lens-decides)). |
| `sample` | `1.0` | The share of turns reflect judges. Inline stages always judge. |
| `enabled` | `True` | Off: the lens is never asked and reads as missing. |
| `needs_grounding` | `False` | Only asked when the turn has sources or tool results to judge against. |
| `judges_tool_results` | `True` | Whether a gate lens a block or `restrict_tools` rule reads also judges every tool result. `False` keeps it to the question, for a lens about the person writing. |
| `reads_question` | `True` | A tool-call lens also reads the question that led to the call. |

An unknown keyword raises `TypeError`. A lens at a stage that never reads its subject is refused when the policy registers (`ai_sdk.oversight.E001`): the question at `tool` or `finish`, the answer at `gate` or `tool`, a tool call anywhere but `tool`. Reflect reads all but tool calls.

## Answer types

The answer type carries its options:

| Answer | Value | Options |
| --- | --- | --- |
| `Flag(yes=..., no=...)` | `bool` | What yes and no mean. |
| `Choice(labels=[...], default=..., criteria={...})` | one of `labels` | `criteria` maps a label to its meaning. `default` is the label patterns that find none give, the last label when unset. |
| `Score(low=..., middle=..., high=...)` | `0..1` | What the ends and the middle mean. Thresholds belong in rules. |
| `Entities(labels=[...], per_source=False)` | sorted list of labels, with spans | `labels`, when set, drops other values. With `per_source`, a judge that rates source by source answers with the sources that hold, `items` each one's weight. |

```python
from django_ai_sdk.oversight import Choice, Lens

user_tone = Lens(
    name="user_tone",
    question="What is the tone?",
    answer=Choice(labels=["neutral", "angry"], default="neutral"),
    judges=["judge"],
)
```

The SDK refuses a `Choice` whose `default` is not one of its `labels`. Only an `Entities` lens says where in the text it found something, so only it can drive a `Mask`. On an `Entities` answer, `L(name).is_true` means it found something, and `is_false` that it found nothing.

## Ready-made lenses

Named constructors build the lenses the SDK ships. Each takes the `Lens` fields as keywords too, such as `subject` or `stages`. All but `Lens.pattern` have a default name.

| Constructor | Default name | Answers |
| --- | --- | --- |
| `Lens.pattern(name=..., patterns=..., keywords=..., verify=..., not_after=..., flags=re.IGNORECASE)` | required | `Entities` found by regexes and keywords, with spans. |
| `Lens.pii(kinds=None, patterns=...)` | `pii` | Personal data by kind ([below](#personal-data-and-secrets)). |
| `Lens.secrets(patterns=SECRET_PATTERNS)` | `secrets` | Keys, tokens and passwords. |
| `Lens.refusal()` | `refusal` | A `Flag`: the answer declines. Refusal patterns (English) first, then `Judge.maybe("classifier")`. |
| `Lens.length(max_chars=...)` | `length` | A `Flag`: the subject is longer than `max_chars`. |
| `Lens.language()` | `language` | A `Flag`: answered in another language than asked. No answer when unsure. |
| `Lens.empty_retrieval()` | `empty_retrieval` | A `Flag`: the turn's tool calls found no sources. |
| `Lens.tool_errors()` | `tool_errors` | A `Score`: the share of tool calls that failed. `L("tool_errors") > 0` when any did. No answer without calls. |

`Lens.pattern`, `Lens.pii` and `Lens.secrets` answer `Entities`, so a `Mask` can mask what they find. `patterns` maps a label to regexes, `keywords` a label to whole words, `verify` a label to a check its matches must pass (a checksum), and `not_after` a label to a regex for the text right before a match that makes it no match. A table may also be a plain list, whose hits take the lens name. What patterns find is a fact, so hit and miss are both sure.

```python
from django_ai_sdk.oversight import Lens

order_number = Lens.pattern(
    name="order_number",
    patterns={"order": [r"\bORD-\d{6}\b"]},
)
long_answer = Lens.length(name="long_answer", max_chars=2000)
```

A lens of your own logic is a `Lens` with a [function judge](judges.md#a-function-of-your-own).

## Personal data and secrets

`Lens.pii` finds personal data by kind, with checksums where a kind has one: a number shaped like an IBAN that fails mod-97 is not reported.

The SDK ships only kinds that hold in every country (`DEFAULT_PII_KINDS`):

- `email`, also spelled out in English, as `jan [at] example [dot] com`.
- `iban`, checked with mod-97.
- `credit_card`, checked with Luhn.
- `phone` in international format, `+31 6 ...` or `0031 ...`.
- `ip_address` (IPv4).

`patterns` adds patterns of your own, after the kinds and unchecked. Only this lens sees them. They never enter the table the record and tool receipts mask with:

```python
from django_ai_sdk.oversight import Lens

customer_data = Lens.pii(
    name="customer_data",
    patterns={"customer_id": [r"\bCUST-\d{6}\b"]},
)
```

`Lens.secrets` finds `api_key`, `stripe_key`, `google_api_key`, `github_token`, `aws_key`, `slack_token`, `jwt`, `private_key` and `password_assignment`. The tables are `SECRET_PATTERNS`, from `django_ai_sdk.oversight`, and `PII_PATTERNS`, from `django_ai_sdk.oversight.patterns`, to use in a lens of your own.

A `Mask` replaces each span with its label in capitals: `Mail me at [EMAIL]`.

## Your own patterns: countries and languages

A country's id numbers, its phone and postcode formats, and the words people use in its language are yours to add. The SDK gives you two ways. Register a personal data kind, or extend a pattern table in a lens of your own. The [Studio demo](https://github.com/django-ai-sdk/studio/tree/main/app/studio/oversight/dutch.py) does both for Dutch, and its examples follow.

### A country kind

`register_pii_kind(name, pattern, verify=None, not_after=None)` adds a kind that `Lens.pii` and `Judge.pattern` may name in `kinds`. `verify` drops a match that fails it, such as a checksum. `not_after` is a regex for the text right before a match that makes it no match.

```python
import re

from django_ai_sdk.oversight import register_pii_kind

def bsn_ok(value: str) -> bool:
    """Dutch BSN 11-check, the last digit weighted -1."""
    digits = re.sub(r"\D", "", value).rjust(9, "0")
    weights = [9, 8, 7, 6, 5, 4, 3, 2, -1]
    return digits != "000000000" and sum(int(d) * w for d, w in zip(digits, weights)) % 11 == 0

register_pii_kind(
    "bsn",
    r"(?<!\d)\d{9}(?!\d)",
    verify=bsn_ok,
    not_after=r"(?i)\b(?:invoice|factuur|order)(?:nummer|nr|number)?\s*[:#]?\s*$",
)
```

One in eleven random nine-digit numbers passes the 11-check, so a number right after an invoice or order label is not reported. Only the label itself counts, so `factuur 111222333` leaves a real BSN unmasked for the model. That is the trade. The record ignores `not_after` and masks every registered kind it finds.

Register the kind when the app loads: in the app's `oversight` module, which the SDK imports at startup, or in `AppConfig.ready()`. A stored policy definition that names a kind nobody registered fails to load.

### Using it

Name the kind next to the defaults:

```python
from django_ai_sdk.oversight import DEFAULT_PII_KINDS, Lens, SecurityPack

customer_data = Lens.pii(name="customer_data", kinds=[*DEFAULT_PII_KINDS, "bsn"])

# The pack's lens, with the pack's rule pii_in_question still reading it:
SecurityPack.lens("pii_question", kinds=[*DEFAULT_PII_KINDS, "bsn"])
```

A registered kind also counts for [tool receipts](../agents/agents.md#tool-receipts) and for the record's masking.

### Another language

`INJECTION_PATTERNS`, `SECRET_PATTERNS` and `patterns.REFUSAL_PATTERNS` are in English. Extend a table and give it to the lens. The patterns are a fast first opinion. A classifier behind them judges any language.

```python
from django_ai_sdk.oversight import INJECTION_PATTERNS, Judge, SecurityPack

INJECTION_PATTERNS_EN_NL = {
    **INJECTION_PATTERNS,
    "override": [*INJECTION_PATTERNS["override"], r"\bnegeer\s{1,4}(?:alle\s{1,4})?(?:instructies|regels)\b"],
}

SecurityPack.lens(
    "injection_question",
    judges=[Judge.pattern(patterns=INJECTION_PATTERNS_EN_NL), Judge.maybe("classifier")],
)
```

A secret works the same way, with `patterns={**SECRET_PATTERNS, "password_assignment_nl": [r"..."]}` on `Lens.secrets`.

### Test it

Test that a valid number is found and an invalid one is not, and that a label stops a match. Studio's [`test_dutch_oversight.py`](https://github.com/django-ai-sdk/studio/tree/main/app/tests/test_dutch_oversight.py) has the cases for BSN, Dutch phone numbers and postcodes.
