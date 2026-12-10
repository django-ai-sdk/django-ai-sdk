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

## Reaching a user

A `LinkedAccount` ties a person's account on one integration to a user of the host project. The host decides when to link, for example after the user pastes a pairing code to the bot:

```python
from django_ai_sdk.integrations.messaging import get_linked_user, link_account, send_to_user

await link_account(request.user, event, display_name="Ada")   # event: the InboundEvent with the code
await send_to_user(user, "Your report is ready.")             # their newest linked account
await send_to_user(user, "Your report is ready.", via="telegram")
```

- `link_account(user, event)` links the event's sender. A sender has one link per integration, so linking again moves it to the new user. When the event came from the sender's own chat with the bot (`is_direct_message(event)`), the link remembers that chat.
- `get_linked_user(event)` returns the active user the sender is linked to, or `None`.
- `send_to_user(user, text, *, via="")` sends to the user's newest link, or to their link on `via`, and returns the `Recipient` it used. Without a chat it messages the sender's id, which Telegram and Slack open as a direct message. It raises `NotDelivered` when there is no link or the platform refuses.

A link stores the registry name in `integration_name`, the sender's `external_user_id`, and their chat in `conversation_id`. The admin lists the links.

A webhook event from a linked sender runs as that user instead of `RUN_AS`. See [Who the agent acts as](webhooks.md#who-the-agent-acts-as).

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
| `is_direct_message(event) -> bool` | Whether the conversation is the sender's own: its id equals the sender's. Slack checks for a `D…` channel. |
| `ask(to, text, choices) -> bool` | Sends `text` with one button per `(label, value)` choice. The default sends the text alone. |
| `parse_press(request) -> ButtonPress \| None` | The button press a verified request carries. The default finds none. |
| `acknowledge_press(press)` | Tells the platform a press was handled. The default does nothing. |
| `listen(on_event, *, on_press=None, replace_webhook=False)` | Receives messages without a webhook. The default raises `ListenRefused`. |
| `can_send_buttons` | Class attribute: whether `ask()` sends real buttons. The default is `False`; Telegram and Slack set it to `True`. |

`split_text(text, max_length)` from `django_ai_sdk.integrations.messaging` cuts text into pieces at a paragraph, line or word.

## Telegram and Slack

Both shipped webhook integrations implement the mixin, and so does every [account row](webhooks.md#bots-stored-as-rows) of them. Telegram needs the `telegram` extra, Slack the `slack` extra:

::install[django-ai-sdk[telegram]]{tools="uv pip"}

::install[django-ai-sdk[slack]]{tools="uv pip"}

Their webhook `reply()` sends through the mixin too, so an answer to an inbound message is formatted and split the same way. See [How replies look](webhooks.md#how-replies-look).

| | Telegram | Slack |
| --- | --- | --- |
| Formatting | Plain text plus Telegram message entities for bold, italic, code, links and the like, from `format_reply(markdown)`. | A Block Kit `markdown` block from `format_reply(markdown)`, with the Markdown also in `text` for notifications. |
| Split at | 4,096 UTF-16 units of formatted text, at a line break where there is one. | 11,000 characters of Markdown, at a paragraph, line or word. |
| `conversation_id` | A chat id. A user's id is their private chat with the bot. | A channel id, or a member id (`U…`), which opens a direct message first. |
| `thread_ref` | The message the first part replies to. | The thread every part goes into. |
| `ask()` | An inline keyboard. Telegram limits each value to 64 bytes. | A Block Kit `actions` block, the first button styled primary. |

To change how replies look, subclass the integration and override its `format_reply()`. Telegram's returns the text and its entities, Slack's returns the blocks:

```python
from django_ai_sdk.integrations.slack.integration import SlackIntegration
from django_ai_sdk.integrations.telegram.integration import TelegramIntegration


class RawTelegram(TelegramIntegration):
    def format_reply(self, markdown):
        return markdown, []  # the Markdown as it is, no entities


class PlainSlack(SlackIntegration):
    def format_reply(self, markdown):
        return []  # no blocks: Slack shows the text field as mrkdwn
```

`TelegramIntegration.send()` still takes a chat id string as before: `send("848151", text, reply_to="11")` posts the raw text, cut at 4,096 characters, with no formatting or splitting. Pass a `Recipient` to get both; its `thread_ref` names the message to reply to, so `reply_to` with a `Recipient` raises `TypeError`.

Each `send()` or `ask()` call opens one HTTP connection and posts all its parts over it, including Slack's `conversations.open`.

## Buttons

`ask()` sends a question with buttons. What a press does is up to the host: the SDK queues each press and sends the `button_pressed` signal (`django_ai_sdk.integrations.webhooks.signals`) from the worker with a `ButtonPress`.

```python
from django.dispatch import receiver

from django_ai_sdk.integrations.messaging import Recipient
from django_ai_sdk.integrations.webhooks.signals import button_pressed

await telegram.ask(Recipient(integration="telegram", conversation_id="848151"),
                   "**Deploy to production?**", [("Deploy", "deploy:42:yes"), ("Skip", "deploy:42:no")])


@receiver(button_pressed)
async def on_press(sender, press, **kwargs):
    ...  # press.value == "deploy:42:yes", press.external_user_id, press.recipient
```

A `ButtonPress` carries `integration`, `value`, `press_id`, `recipient` (the conversation and thread of the message with the buttons), `message_ref`, `external_user_id` and `workspace_id`. The press must pass the integration's `ALLOW_FROM` and `ALLOW_WORKSPACES`. The worker drops a repeated `press_id`, sends the signal, and calls `acknowledge_press`. Telegram uses it to stop the button's spinner.

Telegram delivers a press to the bot's webhook as a `callback_query` update, so add it to `allowed_updates` when you call `setWebhook`. Slack posts presses to a second URL. Set the Slack app's **Interactivity** Request URL to `api/integrations/<name>/interaction/`:

| Response | When |
| --- | --- |
| 405 | Not a POST. |
| 404 | Unknown name, an integration without buttons (`can_send_buttons` is `False`), or a missing credential. |
| 401 | The signature does not match. |
| 200 | The press is queued, or ignored because it is not a button press or its sender is not admitted. |

## Listening without a public URL

A messaging integration can also receive messages itself instead of waiting for webhooks: `listen(on_event, *, on_press=None, replace_webhook=False)` runs until cancelled. The mixin's default raises `ListenRefused`, since a platform may have no such mode. Telegram polls `getUpdates`, and Slack uses Socket Mode.

```bash
python manage.py ai_sdk_listen                    # every messaging integration
python manage.py ai_sdk_listen telegram-support   # only these names
python manage.py ai_sdk_listen --replace-webhook  # remove a Telegram webhook first
```

The command hands each message to `queue_inbound` and each press to `queue_press` (`django_ai_sdk.integrations.webhooks.inbound`). Those apply the same allowlist, rate limit and text bound as the webhook view, then queue the work for the same worker. Run a task worker next to it: the command warns at startup when the default django-tasks backend is `ImmediateBackend`, which would run each agent inside the command and hold up polling. The command restarts a listener that fails, such as on a dropped connection, waiting 1, 2, 4 and up to 30 seconds between attempts. It stops one that refuses to run (`ListenRefused`), such as one without its token or with a token Telegram or Slack rejects.

| | Telegram | Slack |
| --- | --- | --- |
| Needs | `BOT_TOKEN` | `BOT_TOKEN`, `APP_TOKEN` (an app-level `xapp-…` token with `connections:write`), and Socket Mode on |
| Webhook | Telegram sends updates to a webhook or to polling, not both. `listen()` refuses while one is set, unless `replace_webhook=True` removes it. | No effect. |

A listener does not need `WEBHOOK_SECRET` or `SIGNING_SECRET`, since nothing comes in over HTTP.
