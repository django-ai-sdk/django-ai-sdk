---
title: Integration accounts
description: Shared keys, owned accounts, per-user MCP connections and linked chat users, step by step.
sidebar:
  order: 3
---

An integration runs with credentials. This page shows where those credentials live for the common setups:

| Scenario | Credentials live in | Who uses them |
| --- | --- | --- |
| [One shared key](#one-shared-key-in-settings) | `AI_SDK_INTEGRATIONS` | Every allowed user |
| [A second shared account](#a-second-account-stored-as-a-row) | An `IntegrationAccount` row | Every allowed user |
| [An account owned by one user](#an-account-owned-by-one-user) | An `IntegrationAccount` row with `owner` | Its owner |
| [An MCP server with a shared token](#an-mcp-server-with-a-shared-token) | An `MCPServerConfig` row | Every allowed user |
| [An MCP server each user connects](#an-mcp-server-each-user-connects) | One `MCPOAuthToken` per user | Each user, with their own token |
| [A user's own MCP server or API](#a-users-own-mcp-server-or-api) | An `MCPServerConfig` or `OpenAPIIntegrationConfig` row with `owner` | Its owner |
| [A chat bot per user](#a-chat-bot-per-user) | An `IntegrationAccount` row with `owner` | Senders the bot admits |
| [A chat user linked to an app user](#a-chat-user-linked-to-an-app-user) | A `LinkedAccount` row | That app user |

Every secret stored in a row is encrypted with [`SECRET_KEY`](../manual/settings.md#encrypted-values).

## Names

Every integration answers on one registry name. An agent lists those names:

```python
class SupportAgent(Agent):
    integrations = ["linear", "linear-team"]
```

A name comes from one of three places:

- A code-registered integration: the app in `INSTALLED_APPS`, such as `linear`.
- An `IntegrationAccount` row: its `name`, such as `linear-team`.
- An `MCPServerConfig` row: its `name`, such as `wiki`.

A name is unique across all three. A code-registered integration wins a clash, then an `MCPServerConfig` row. `full_clean()` and the admin refuse a clashing row.

Saving, disabling or deleting a row updates the registry at once.

## One shared key in settings

Use this when the whole project shares one account on a service.

:::steps
1. **Install the integration.**

   ```python
   # settings.py
   INSTALLED_APPS = [
       ...,
       "django_ai_sdk.integrations.linear",
   ]
   ```

2. **Set the key.**

   ```python
   # settings.py
   AI_SDK_INTEGRATIONS = {
       "linear": {"TOKEN": env("LINEAR_TOKEN")},
   }
   ```

3. **Opt the agent in.**

   ```python
   class SupportAgent(Agent):
       integrations = ["linear"]
   ```
:::

Every user allowed to [use the integration](integrations.md#permissions) gets its tools.

## A second account stored as a row

Use this for another account on the same service, such as a second Linear workspace, without a deploy.

```python
from django_ai_sdk.models import IntegrationAccount

account = IntegrationAccount(
    integration_type="linear",   # the code-registered integration it runs
    name="linear-team",          # the registry name it answers on
    label="Linear (team)",
)
account.set_secrets({"TOKEN": token})
account.full_clean()
await account.asave()
```

Then list `"linear-team"` in an agent's `integrations`. Its tools reach the model as `linear-team_...`.

The row takes the same keys as an `AI_SDK_INTEGRATIONS` entry. It reads each key from its own secrets first, then from `AI_SDK_INTEGRATIONS["linear-team"]`. It never reads `AI_SDK_INTEGRATIONS["linear"]`.

To manage rows by hand, open **Integration accounts** in the Django admin. The admin shows which keys a row stores, never their values. Leave its Secrets box blank to keep them, or enter `{}` to clear them.

| Field | Purpose |
| --- | --- |
| `integration_type` | Name of a code-registered integration, such as `linear` or `telegram`. Its app must be installed. |
| `name` | Registry name and URL part, such as `linear-team`. |
| `label` | Display name. Empty uses the integration's own label. |
| `secrets` | Encrypted keys. Write them with `set_secrets()`, read them with `get_secrets()`. |
| `enabled` | Unchecked removes the row from the registry. |
| `owner` | Optional user. See [the next section](#an-account-owned-by-one-user). |

## An account owned by one user

Use this when a user brings their own key, for example from a settings page.

```python
account = IntegrationAccount(
    integration_type="linear",
    name=f"linear-{request.user.pk}",
    label="My Linear",
    owner=request.user,
)
account.set_secrets({"TOKEN": form.cleaned_data["token"]})
account.full_clean()
await account.asave()
```

A row with an `owner` is usable only by that owner and superusers. For anyone else:

- The integrations list (`GET /integrations/`) leaves it out.
- An agent that lists its name gets no tools from it.
- Connect, reconnect and disconnect are refused.

A row without an `owner` is usable by everyone allowed to use the integration.

Deleting the owner keeps the row and clears `owner`, so everyone can then use it. Delete the user's rows with the user when that is not what you want:

```python
await IntegrationAccount.objects.filter(owner=user).adelete()
```

## An MCP server with a shared token

Use this to add any MCP server at runtime with one token for everyone. Install the MCP app first:

```python
# settings.py
INSTALLED_APPS = [..., "django_ai_sdk.integrations.mcp"]
```

```python
from django_ai_sdk.integrations.mcp.models import MCPServerConfig

server = MCPServerConfig(
    name="wiki",
    label="Company wiki",
    hint="Company wiki, HR docs and engineering runbooks.",
    url="https://mcp.wiki.example.com/mcp",
    auth="token",
    tools=["search", "get_page"],   # empty: every tool
)
server.set_token(token)
await server.asave()
```

Then list `"wiki"` in an agent's `integrations`. Saving refuses a URL that points at a local or private address. Use `auth="static"` for a server without auth.

## An MCP server each user connects

Use this when each user signs in to the service with their own account. Every user gets their own token, and the agent acts as them.

:::steps
1. **Serve the OAuth callback.**

   ```python
   # urls.py
   urlpatterns = [
       path("api/", api.urls),
       path("api/integrations/", include("django_ai_sdk.integrations.mcp.urls")),
   ]
   ```

2. **Declare the server once.** In settings:

   ```python
   AI_SDK_INTEGRATIONS = {
       "notion": {
           "TYPE": "oauth",
           "URL": "https://mcp.notion.com/mcp",
           "OAUTH_SUCCESS_URL": "/settings/integrations",
       },
   }
   ```

   Or as a row:

   ```python
   await MCPServerConfig.objects.acreate(
       name="notion", url="https://mcp.notion.com/mcp", auth="oauth"
   )
   ```

   A server that advertises OAuth discovery needs nothing else. For one that does not, set `client_id`, `client_secret` (with `set_client_secret()`), `authorization_endpoint` and `token_endpoint`.

3. **Let the user connect.** Your settings page posts to the connect endpoint and sends the browser to the returned URL:

   ```http
   POST /api/integrations/notion/connect/
   ```

   ```json
   {"redirect_url": "https://api.notion.com/v1/oauth/authorize?..."}
   ```

   After the user approves, the callback stores their token and redirects to `OAUTH_SUCCESS_URL` (default `AI_SDK_MCP_OAUTH_SUCCESS_URL`).

4. **Opt the agent in.**

   ```python
   class NotesAgent(Agent):
       integrations = ["notion"]
   ```
:::

The integrations list reports `connected: true` for a user with a valid token. A user who has not connected gets no tools from this server. The SDK refreshes each token before it expires.

| Request | Effect |
| --- | --- |
| `POST /api/integrations/<name>/connect/` | Starts the OAuth flow, returns `redirect_url`. |
| `POST /api/integrations/<name>/reconnect/` | Tests the connection, returns `status`. |
| `POST /api/integrations/<name>/disconnect/` | Deletes the user's token. 404 when they had none. |

## A user's own MCP server or API

Use this when users add servers or APIs themselves, next to the ones staff set up for everyone. `MCPServerConfig` and `OpenAPIIntegrationConfig` take an `owner`, like `IntegrationAccount`:

```python
await MCPServerConfig.objects.acreate(
    name=f"notes-{user.pk}", url="https://mcp.notes.example.com/mcp", auth="oauth", owner=user
)
```

Only the owner (and superusers) can use, list, connect or test it. Deleting the user deletes their rows. `GET /integrations/` marks the user's own rows with `owned: true`.

An agent lists integrations by name, so the owner's rows reach it in one of two ways: list the name, or set `owned_integrations = True` on the agent to give every user all of their own enabled rows in every turn. `get_owned_integrations(user)` in `django_ai_sdk.integrations.registry` returns them.

A runtime agent takes only names that exist and are everyone's or its editor's own. Creating or updating one with another user's row raises `UserError`; names it already lists stay.

## A chat bot per user

Use this when a user runs their own Telegram or Slack bot. It is an `IntegrationAccount` row of a webhook integration, with an `owner`:

```python
account = IntegrationAccount(
    integration_type="telegram",
    name=f"telegram-{request.user.pk}",
    owner=request.user,
)
account.set_secrets({
    "BOT_TOKEN": bot_token,
    "WEBHOOK_SECRET": webhook_secret,
    "ALLOW_FROM": telegram_user_id,
    "RUN_AS": request.user.get_username(),
    "AGENT": "myapp.agents.AssistantAgent",
})
account.full_clean()
await account.asave()
```

The SDK serves the bot at `api/integrations/telegram-<pk>/webhook/`. Point the platform's webhook there. `ALLOW_FROM` limits who may message the bot, and `RUN_AS` names the user the agent acts as. See [Webhooks](../manual/webhooks.md#config-keys) for every key.

## A chat user linked to an app user

Use this so a person who messages a shared bot is answered as their own user. Link them after they prove who they are, such as with a pairing code they send to the bot:

```python
from django_ai_sdk.integrations.messaging import link_account, send_to_user

await link_account(user, event, display_name="Ada")   # event: the message with the code
```

From then on:

- Their messages run as `user`, with that user's integrations and permissions.
- `send_to_user(user, "Your report is ready.")` reaches them on the platform.

A sender has one link per integration, so linking again moves it to the new user. See [Messaging](../manual/messaging.md#reaching-a-user).
