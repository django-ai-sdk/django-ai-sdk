---
title: Actions
sidebar:
  order: 6
---

An action is what a rule does when it matches and is enforced. `Block`, `Mask` and `RestrictTools` change the turn. `Queue` and `Notify` are effects: they tell people and leave the turn as it is.

| Action | Acts at | Outcome |
| --- | --- | --- |
| `Block(message="")` | gate, tool, finish | `blocked` |
| `RestrictTools(names=None, *, message="")` | gate, tool | `restricted` |
| `Mask(lenses=None, template="[{label}]", *, message="")` | gate, finish, reflect | `masked` |
| `Queue(queue="default")` | any | `flagged` |
| `Notify(*, to=None, severity="warning")` | any | `flagged` |

A rule in report mode records what its actions would have done.

## Block

`Block("Text for the person.")` stops the turn at the stage it matched. At the gate the question never reaches the model, at the tool stage the call does not run, and at finish the answer is withheld. The person sees the block's text. Without one, the default: "This request can't be answered here." A blocked tool call reaches the model, and the client, as that tool's result: `{"refused": "<the text>"}`. When the model sends a blocked tool call again unchanged, it gets the same refusal at once. A changed call is judged again. A blocked turn is at least `high` severity.

## RestrictTools

`RestrictTools(["send_mail"])` takes those tools away for the rest of the turn, and `RestrictTools()` takes them all. At the tool stage it also blocks the calls it names. `message` is the text a refused call returns, by default "This tool is not available for this request."

## Mask

`Mask()` masks the spans of the lenses the rule reads, or of `lenses=[...]`. It replaces each span with `template`, with the label in capitals: `[EMAIL]`. Every lens it masks must be an `Entities` lens on the question or the answer (subject question, answer or exchange). Otherwise the policy is refused when it registers. Sources cannot be masked, and neither can tool calls: arguments are judged and never rewritten, so block the call or take the tool away instead. The gate's mask rules also mask tool results.

:::caution
An enforced `Mask` that cannot point at what it should mask blocks instead. That happens when a lens it reads failed while the policy fails closed, which says the safety checks are unavailable ([When things fail](stages.md#when-things-fail)), or answered without spans, which shows its `message` (by default the block default).
:::

Reflect masks only the stored message, and only when the stored text is the text it judged. It appends a `reflect` notice to the message. [Masking](oversight.md#masking) says what is masked where.

## Queue

`Queue("privacy")` creates a `ReviewItem` in that queue, for a person to look at ([Review what it queued](oversight.md#review-what-it-queued)).

## Notify

`Notify` marks the turn at its `severity` (`info`, `warning`, `high` or `critical`, a `Severity` or its string) and sends the match to notifiers:

| Form | Sends to |
| --- | --- |
| `Notify(severity="high")` | Every notifier in `NOTIFIERS`. |
| `Notify(to=["legal"], severity="high")` | The notifiers named `legal`. |
| `Notify(severity="high", to=[])` | Nobody. It only marks the turn. |

A notification carries no turn content. While a rule's review is still open on an earlier turn of the same thread, a new match of that rule is recorded and queued but sends nothing. Once the review is resolved, the next match notifies again. The [manual](../manual/oversight.md#notifiers) has the notifiers and the event.

A rule that matched because a lens failed only blocks, masks or takes tools away. It never queues or notifies, so an outage does not flood the review queue.
