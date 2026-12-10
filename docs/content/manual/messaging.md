---
title: Messaging
sidebar:
  order: 125
---

**Messaging** lets any integration that can post to a chat platform message people and groups, not only answer a [webhook](webhooks.md). It lives in `django_ai_sdk.integrations.messaging`. There is no bus or extra app: an integration joins by implementing the `MessengerIntegration` mixin.

## Sending a message

```python
from django_ai_sdk.integrations.messaging import NotDelivered, Recipient, send

await send(Recipient(integration="slack", conversation_id="C0123"), "**Deploy done.** 3 services up.")
```

A `Recipient` says where a message goes:

| Field | Meaning |
| --- | --- |
| `integration` | The registry name, such as `"slack"` or an [account row](webhooks.md#bots-stored-as-rows) like `"telegram-support"`. |
| `conversation_id` | The chat or channel id. A user id means a direct message. |
| `thread_ref` | Optional. The Slack thread, or the Telegram message to reply to. |

A `Recipient` is a Pydantic model, so it can be stored as JSON or put on a queue. `send()` takes Markdown. The integration formats it for its platform and splits it into messages that fit. `send()` raises `NotDelivered`, a `UserError`, when the name is unknown, the integration cannot message, or the platform refuses.

## Adding your own messenger

A new platform needs one integration package of its own and no change to the SDK: a class that implements the `MessengerIntegration` mixin, an app that registers it, and, when the platform needs a library, an extra that installs it. How replies are formatted is the integration's own business, so put the conversion from Markdown in a method of the class that a host can override.

```python
from django_ai_sdk.integrations.messaging import MessengerIntegration, Recipient, split_text
from django_ai_sdk.integrations.webhooks import WebhookIntegration


class DiscordIntegration(WebhookIntegration, MessengerIntegration):
    name = "discord"
    max_chunk_length = 2000

    def format_reply(self, markdown: str) -> str:
        return markdown

    async def send(self, to: Recipient, text: str) -> bool:
        for chunk in split_text(text, max_length=self.max_chunk_length):
            ...  # POST /channels/{to.conversation_id}/messages with self.format_reply(chunk)
        return True
```

Its app registers the class when Django starts:

```python
from django_ai_sdk.integrations.apps import IntegrationAppConfig


class DiscordConfig(IntegrationAppConfig):
    default = True
    name = "myproject.discord"
    integration = "myproject.discord.integration.DiscordIntegration"
```

Every member has a default, and the defaults degrade rather than raise:

| Member | Default |
| --- | --- |
| `send(to, text) -> bool` | Logs and returns `False`. Implement it: format, split at `max_chunk_length` (3,500 by default) and post. |
| `get_recipient(event) -> Recipient` | The event's own conversation and thread, so a reply lands where the question was. |
| `ask(to, text, choices) -> bool` | Sends `text` with one button per `(label, value)` choice. The default sends the text alone. |

`split_text(text, max_length)` from `django_ai_sdk.integrations.messaging` cuts text into pieces at a paragraph, line or word.
