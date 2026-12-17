---
title: Integrations
sidebar:
  order: 2
---

Integrations give agents tools from external services: GitHub, Linear, Notion, weather, or any MCP server. Each integration is its own Django app that registers itself on startup; an agent opts in by listing integration names.

```
Agent.integrations = ["linear", "weather"]
        │
        ▼
get_integrations(["linear", "weather"])   ← integrations registry
        │
        ▼
┌──────────────────────┬──────────────────────────┐
│  linear (MCP-backed) │  weather (API-backed)    │
│  server tools        │  code-native haystack    │
│  discovered via MCP  │  Tool functions          │
└──────────────────────┴──────────────────────────┘
```

## How it works

:::steps
1. **Each integration is a Django app.** Add it to `INSTALLED_APPS`. On `ready()`, its `IntegrationAppConfig` constructs the `Integration` subclass and registers it in the process registry.
2. **`AI_SDK_INTEGRATIONS` configures it** (like `DATABASES` or `CACHES`): credentials and options, keyed by integration name. A missing credential degrades the integration ("needs setup") instead of crashing boot. A built-in MCP integration without a `TOKEN` lets each user connect their own instead; see [Letting users set up an integration](#letting-users-set-up-an-integration).
3. **Agents opt in** with the `integrations` class attribute.
4. **Tools are loaded per request.** `Agent.get_tools()` resolves the listed integrations, filters by user permissions, and namespaces each tool (`linear_list_issues`) so unrelated integrations never collide.
:::

---

## Built-in integrations

| Integration | Type | Tools |
| --- | --- | --- |
| `weather` | API-backed | `get_current_weather`: no credentials needed |
| `github` | MCP-backed | Issues, PRs, repos: connect to a GitHub MCP server |
| `linear` | MCP-backed | Issues and projects: connect to a Linear MCP server |
| `notion` | MCP-backed | Wiki and documents: connect to a Notion MCP server |
| `aws_knowledge` | MCP-backed | Software development: connect to the AWS Knowledge MCP server |
| `atlassian` | MCP-backed | Software development: connect to the Atlassian MCP server |
| `box` | MCP-backed | Document management: connect to the Box MCP server |
| `calendly` | MCP-backed | Scheduling: connect to the Calendly MCP server |
| `canva` | MCP-backed | Design: connect to the Canva MCP server |
| `cloudflare_docs` | MCP-backed | Documentation: connect to the Cloudflare Docs MCP server |
| `cloudinary` | MCP-backed | Asset management: connect to the Cloudinary MCP server |
| `figma` | MCP-backed | Design: connect to the Figma MCP server |
| `google_bigquery` | MCP-backed | Data analysis: connect to the Google BigQuery MCP server |
| `hubspot` | MCP-backed | CRM: connect to the HubSpot MCP server |
| `hugging_face` | MCP-backed | Software development: connect to the Hugging Face MCP server |
| `intercom` | MCP-backed | Customer support: connect to the Intercom MCP server |
| `mercado_libre` | MCP-backed | E-commerce: connect to the Mercado Libre MCP server |
| `paypal` | MCP-backed | Payments: connect to the PayPal MCP server |
| `sentry` | MCP-backed | Software development: connect to the Sentry MCP server |
| `square` | MCP-backed | Payments: connect to the Square MCP server |
| `stack_overflow` | MCP-backed | Software development: connect to the Stack Overflow MCP server |
| `stripe` | MCP-backed | Payments: connect to the Stripe MCP server |
| `wix` | MCP-backed | CMS: connect to the Wix MCP server |
| `zoom` | MCP-backed | Communication: connect to the Zoom MCP server |

`weather` needs no setup and works as soon as it is installed. The MCP-backed ones connect to an MCP server you configure (see below).

Most OAuth vendors register your app with their server when a user first connects. Some need more:

- `box`, `zoom` and `figma` don't let apps register themselves. Create an OAuth app in the vendor's developer portal and set `CLIENT_ID` and `CLIENT_SECRET` in `AI_SDK_INTEGRATIONS`. Until then they show as needing setup. Figma only gives access to clients it has approved.
- `intercom` and `square` accept only callback URLs on their allowlist. `localhost` works for development; ask the vendor to allow your production domain.
- `atlassian` needs an organization admin to allow your domain in Atlassian's Rovo MCP server settings.

The `weather` tool, as the integration declares it (it reaches the model as `weather_get_current_weather`):

:::tool
```json
{
  "name": "get_current_weather",
  "description": "Get the current weather for a place name (e.g. 'Rotterdam' or 'Paris, France').",
  "parameters": {
    "type": "object",
    "properties": {"location": {"type": "string"}},
    "required": ["location"]
  }
}
```
:::

:::note
`weather` requires no credentials. Add it to `INSTALLED_APPS` and an agent's `integrations` list and it works.
:::

---

## Enabling an integration

Add the app and configure it:

```python
# settings.py
INSTALLED_APPS = [
    ...,
    "django_ai_sdk.integrations.weather",
    "django_ai_sdk.integrations.linear",
]

AI_SDK_INTEGRATIONS = {
    "linear": {"TOKEN": "lin_api_..."},
}
```

Then opt the agent in:

```python
class MyAgent(Agent):
    integrations = ["linear", "weather"]
```

Every tool the integration exposes reaches this agent, namespaced as `linear_...` / `weather_...`. Restrict which tools an MCP integration exposes with its `default_tools` allow-list. The API integrations declare their tools in code.

---

## MCP servers

MCP (Model Context Protocol) servers plug into agents through three configuration kinds, declared in `AI_SDK_INTEGRATIONS` under the server name:
::::tabs
:::tab[Static server]
```python
AI_SDK_INTEGRATIONS = {
    "my_server": {
        "TYPE": "static",
        "URL": "http://localhost:8001/mcp",
        "TOOLS": ["list_issues", "get_issue"],   # optional allow-list
        "ENABLED": True,
    },
}
```
:::
:::tab[Token-authenticated server]
```python
AI_SDK_INTEGRATIONS = {
    "my_server": {
        "TYPE": "token",
        "URL": "https://mcp.example.com",
        "TOKEN": "secret-token",
    },
}
```
:::
:::tab[OAuth server (RFC 9728)]
MCP servers that advertise OAuth discovery connect interactively. The SDK discovers the authorization and token endpoints, manages the client registration and PKCE flow, and stores the resulting token per user.

```python
AI_SDK_INTEGRATIONS = {
    "my_server": {
        "TYPE": "oauth",
        "URL": "https://mcp.example.com",
        "OAUTH_SUCCESS_URL": "/settings/integrations",
    },
}
```
:::
::::

Related settings:

```python
AI_SDK_MCP_DISCOVERY_TIMEOUT = 10      # seconds
AI_SDK_MCP_DISCOVERY_CACHE_TTL = 3600  # seconds
AI_SDK_MCP_OAUTH_SUCCESS_URL = "/settings/integrations"
```

The full list (refresh thresholds, issuer allow-lists, client name, cache TTLs) is in the [Settings Reference](../manual/settings.md).

### Letting users set up an integration

Settings always win. Each user fills only what `AI_SDK_INTEGRATIONS[name]` leaves open:

| In settings | What users get |
|---|---|
| `TOKEN` | One shared token for everyone. Users connect nothing. |
| No `TOKEN`, on a token integration (`github`, `linear`, `hubspot`, `google_bigquery`, `mercado_libre`) | Each user connects with their own token. Until they do, the integration is `disconnected` for them. |
| An OAuth integration | Each user connects with their own login, as before. |
| `TOOLS` (or the class `default_tools`) | Those tools, for everyone. |
| No `TOOLS`, on an integration each user connects | Each user may choose their tools. No choice means every tool. |

A user connects with their own token through the connect endpoint:

```
POST /integrations/github/connect/
{"key": "ghp_..."}
```

It answers `{"redirect_url": null, "connected": true}` and stores the token, encrypted, for that user only. `POST /integrations/github/disconnect/` deletes it. An empty `key` is a 400, and so is a `key` for an integration with a shared token.

A connected user chooses their tools:

```
PUT /integrations/github/tools/
{"tools": ["search_code", "list_issues"]}
```

It answers `{"tools": [...]}` with the saved list. Send `[]` to use every tool again. It is a 400 when:

- the settings fix the tools, or the integration has a shared token;
- the caller hasn't connected it yet;
- a tool name isn't one the server offers. While the server can't be reached, the list is saved as sent, and names the server doesn't offer give no tools.

`GET /integrations/` shows the choice on each integration:

- `can_choose_tools`: whether the caller may choose its tools.
- `available_tool_names`: every tool the server offers, to choose from. It is filled when `can_choose_tools` is true and the caller is connected, otherwise `[]`.
- `tool_names`: the tools the caller's agents get.

### Connecting from a native app

A native app opens the provider in the system browser, which does not share the app's session. Allow its custom URL scheme:

```python
AI_SDK_MCP_OAUTH_RETURN_URLS = ["studio://"]
```

The app sends `POST /integrations/{name}/connect` with `{"return_url": "studio://connected"}` and opens the `redirect_url` it gets back. The flow stays in the app's session; the signed `state` carries the return URL. After approval the callback skips login and redirects to `studio://connected?server={name}&code=...&state=...`, or `?server={name}&error=...` when the provider refuses. The app then sends `POST /integrations/{name}/complete` with `{"code": ..., "state": ...}` in its own session; the SDK exchanges the code, stores the token for that user and returns `{"status": ...}`. A `return_url` that does not start with an allowed prefix is refused with a 400. When the provider refuses to set up sign-in, connect answers 502 with code `vendor_refused` and the provider's reason in `message`.

### Declaring MCP servers in the database

You can also create MCP servers at runtime, through [the API](#managing-mcp-servers-through-the-api) or the models. These are DB-configured dynamic MCP integrations, including OAuth-connected servers whose tokens are stored per user.

An `MCPServerConfig` row has an optional `owner`:

- Without one, the server is shared: everyone allowed to use integrations gets it.
- With one, only that owner sees it, in `GET /integrations/` too, gets its tools and connects it. Superusers don't see other users' servers.
- Deleting the owner deletes their servers. Deleting a server deletes the OAuth tokens users stored for it.

### Managing MCP servers through the API

With `django_ai_sdk.integrations.mcp` installed, the integrations router (Ninja) and `MCPServerViewSet` (DRF) let users add their own servers:

| Method and path | Does |
|---|---|
| `GET /integrations/mcp-servers/` | The caller's servers and the shared ones. |
| `POST /integrations/mcp-servers/` | Adds a server owned by the caller. 201. |
| `GET /integrations/mcp-servers/{name}/` | One server. |
| `PATCH /integrations/mcp-servers/{name}/` | Changes the fields sent. |
| `DELETE /integrations/mcp-servers/{name}/` | Deletes it. 204. |

A server reads as `name`, `label`, `hint`, `url`, `auth` (`static`, `token` or `oauth`), `scope`, `client_id`, `tools`, `enabled`, `shared`, `can_manage`, `has_token`, `has_client_secret`, `created_at` and `updated_at`. The token and client secret are never returned.

A request body takes `name` (on create only), `label`, `hint`, `url`, `auth`, `token`, `client_id`, `client_secret`, `scope`, `tools`, `enabled` and `shared`. A blank or missing `token` or `client_secret` keeps the stored one.

- Only a superuser may send `shared: true` or change `shared`, and only on servers they own or shared ones. Anyone else gets a 403. A superuser who unshares a server becomes its owner.
- Only the owner may change or delete their server; only a superuser may change or delete a shared one. A server the caller can't see is a 404.
- A name already used by an installed integration, an [integration account](accounts.md), an OpenAPI integration or another MCP server is a 400, and so is a URL that points at a local or private address or whose host doesn't resolve. The URL is checked when a server is added and when its URL changes, so a server whose host stopped resolving can still be disabled or relabelled. The host is checked again before each connect: a server whose host no longer resolves to a public address contributes no tools.

To let only superusers add MCP servers and [APIs](#managing-apis-through-the-api), set:

```python
AI_SDK_USER_MCP_SERVERS = False
```

Anyone else then gets a 403 on `POST /integrations/mcp-servers/` and `POST /integrations/apis/`. Servers and APIs that already exist keep working.

`MCPServerService` in `django_ai_sdk.integrations.mcp.servers` does the same from your own views. The live status of a server isn't part of this object: read it from `GET /integrations/`.

### Refreshing credentials

The SDK refreshes OAuth tokens when they expire within `AI_SDK_MCP_REFRESH_THRESHOLD_MINUTES` (default 10). It also ships a management command for scheduled runs:

```bash
python manage.py refresh_integrations          # all integrations
python manage.py refresh_integrations --integration linear
```

For every registered integration it calls `refresh()` (a no-op without credentials; an OAuth token refresh for the rest), then warms the cached tool list through `get_status()`, so the first message after a deploy doesn't pay for a live MCP connect. Schedule it with cron or celery beat. The command reports a single failed integration without stopping the others. The command exits non-zero if any refresh fails.

## REST APIs by their OpenAPI spec

An API without an MCP server can still be an integration: describe it with an OpenAPI 3 spec and each operation becomes a tool. Add `django_ai_sdk.integrations.openapi` to `INSTALLED_APPS` and create `OpenAPIIntegrationConfig` rows, through [the API](#managing-apis-through-the-api) or the model. Enabled rows join the registry like database MCP servers, without a restart.

```python
from django_ai_sdk.integrations.openapi.models import OpenAPIIntegrationConfig

wiki = OpenAPIIntegrationConfig(
    name="wiki",
    label="Team wiki",
    hint="Processes and how-tos of the team.",
    spec=open("wiki-openapi.json").read(),  # JSON or YAML
    operations=["searchPages", "getPage"],   # empty: every operation
)
wiki.set_key("…")                            # stored encrypted; leave out for an open API
wiki.save()
```

The key goes where the spec's `securitySchemes` say: an API key header or query parameter, HTTP basic (set `user:password` as the key), or a bearer token. Without a scheme in the spec it goes as `Authorization: Bearer …`. It belongs to the row: shared rows share it, and a user's own row holds their own key.

The spec is checked when the row is saved: a spec that can't work (it doesn't parse, has none of the chosen operations, has an operation whose `$ref`s expand too far, or has no public https address) is refused there: a `UserError` from `save()`, a `ValidationError` from `full_clean()`, a 400 from the API. A spec longer than 16,777,216 characters (16 MiB) is refused the same way; to send a spec over 2.5 MB through the API, raise Django's `DATA_UPLOAD_MAX_MEMORY_SIZE`. It is read again when the row is loaded into the registry: each operation becomes a tool, and calls go to `base_url`, or to the spec's first server when it is empty. A row that skipped `save()` (a queryset `update()`, a fixture) with a spec that can't work reports what is wrong as its `detail` and contributes no tools. So does a row whose stored key can't be decrypted (`SECRET_KEY` changed without the old one in `SECRET_KEY_FALLBACKS`), until its key is set again. Nothing is fetched at run time; paste a new spec and save to change the tools. An API that changes under a saved spec answers with errors the model can read, so paste the new spec when the vendor moves on. The model gets at most 100,000 characters of a response; a longer one is cut and ends with a `[truncated …]` marker.

The API's address must be public https; local, internal and unresolvable hosts are refused when the row is added or its spec or `base_url` changes, and again before each call, so a key can't be sent into your own network.

Like an MCP server, a row takes an optional `owner` (see [Declaring MCP servers in the database](#declaring-mcp-servers-in-the-database)), and a name another integration already uses is refused.

### Managing APIs through the API

With `django_ai_sdk.integrations.openapi` installed, the integrations router (Ninja) and `OpenAPIIntegrationViewSet` (DRF) let users add their own APIs, with the same rules as [MCP servers](#managing-mcp-servers-through-the-api):

| Method and path | Does |
|---|---|
| `GET /integrations/apis/` | The caller's APIs and the shared ones. |
| `POST /integrations/apis/` | Adds an API owned by the caller. 201. |
| `POST /integrations/apis/preview/` | The operations of `{"spec": "…"}`, to choose `operations` from before saving. |
| `GET /integrations/apis/{name}/` | One API. |
| `PATCH /integrations/apis/{name}/` | Changes the fields sent. |
| `DELETE /integrations/apis/{name}/` | Deletes it. 204. |

An API reads as its fields without `spec` and `key`, plus `shared`, `can_manage`, `has_key` and `spec_operations`: every operation of the stored spec. A request body takes `name` and `spec` (both required on create) and the other fields; a blank or missing `key` keeps the stored one. A spec that can't work is a 400 with what is wrong.

`OpenAPIIntegrationService` in `django_ai_sdk.integrations.openapi.services` does the same from your own views.

---

## Resilience

Integration data is cached in a stale-while-revalidate cache with a per-key circuit breaker.

- The cache serves a fresh value at once and refreshes stale values in the background.
- A slow or dead integration is bounded by `AI_SDK_INTEGRATION_TIMEOUT` (default 3s), then skipped for `AI_SDK_INTEGRATION_CB_COOLDOWN` (default 60s) while the breaker is open.
- Recovery needs no action. The breaker half-opens, probes once, and closes on success.

```python
# settings.py
AI_SDK_INTEGRATION_CACHE_TTL = 900       # seconds a tool list stays fresh
AI_SDK_INTEGRATION_TIMEOUT = 3           # seconds; hard bound on a cache-miss fetch
AI_SDK_INTEGRATION_CB_COOLDOWN = 60      # seconds a failing integration is skipped
```

Each integration's `get_status()` reports one of `active`, `degraded`, `expired`, or `disconnected`, so a UI can show per-integration health without guessing.

:::note
Slow or dead integrations are bounded by `AI_SDK_INTEGRATION_TIMEOUT` (default 3s) and skipped for `AI_SDK_INTEGRATION_CB_COOLDOWN` (default 60s) while the circuit breaker is open. Recovery needs no action.
:::

---

## Integration accounts

Credentials can also live in the database: a second account of an installed integration, an account owned by one user, or an MCP server each user connects with their own login. See [Integration accounts](accounts.md).

---

## Permissions

Every integration declares `permissions`, which gate `Operation.USE_INTEGRATION` (and manage operations). Before tools reach the model, the SDK checks the user against each integration's permissions and skips any they aren't allowed to use. An unauthorized integration's tools never reach the model.

---

## Writing your own integration

An API-backed integration is the simplest kind. Create an app with two pieces:

:::steps
1. **The integration class (`integration.py`)**

   ```python
   # myapp/integrations/zendesk/integration.py
   from django_ai_sdk.integrations.api.base import APIIntegration

   class ZendeskIntegration(APIIntegration):
       name = "zendesk"
       label = "Zendesk"
       tools = [search_tickets]               # haystack Tool objects or @tool functions
       health_check = staticmethod(check_zendesk_api)

       async def get_status(self, user=None, agent=None):
           ...
   ```

   - `tools`: entries are either a `haystack.Tool` instance or a function decorated with `@tool` (schema inferred from its signature).
   - `health_check`: optional async, no-arg callable that raises on failure. It drives `get_status()`.
   - Credentials come from `self.secret("TOKEN")`, reading `AI_SDK_INTEGRATIONS["zendesk"]["TOKEN"]`. Check the result and set `self.detail` rather than raising, so a missing credential degrades the integration instead of crashing it.
   - Each person's own key: set `supports_connect = True` and `connect_kind = "api_key"`. The client asks for the key and posts it as `{"key": "…"}` to `/integrations/<name>/connect/`; your `connect(user, credential=…)` stores it and returns `{"connected": True}`.

2. **The app config (`apps.py`)**

   ```python
   # myapp/integrations/zendesk/apps.py
   from django_ai_sdk.integrations.apps import IntegrationAppConfig

   class ZendeskConfig(IntegrationAppConfig):
       default = True
       name = "myapp.integrations.zendesk"
       integration = "myapp.integrations.zendesk.integration.ZendeskIntegration"
   ```

:::

Add `"myapp.integrations.zendesk"` to `INSTALLED_APPS`, configure it under `AI_SDK_INTEGRATIONS["zendesk"]`, and list `"zendesk"` in any agent's `integrations`. For an MCP-backed integration instead, subclass `MCPIntegration` and point `config` at an `MCPIntegrationConfig`.

See `django_ai_sdk/integrations/weather/` for a complete minimal example.

### Catalogue fields

To show an integration in a settings page or catalogue, set these class attributes. All are optional and default to `""`.

```python
class ZendeskIntegration(APIIntegration):
    name = "zendesk"
    label = "Zendesk"
    category = "sales"
    description = "Search and update support tickets."
    homepage = "https://zendesk.com"
    simple_icon = "zendesk"    # a Simple Icons slug: https://simpleicons.org
```

`GET /integrations/` returns them for every integration as `category`, `description`, `homepage` and `icon_url`. `description` is for people only; to give the model extra context for an integration's tools, set `hint`.

Icons are not shipped in the package. Download them into `STATIC_ROOT` once per deploy:

```bash
python manage.py collectstatic --noinput
python manage.py fetch_integration_icons
```

It fetches the SVG of every installed integration's `simple_icon` from [Simple Icons](https://simpleicons.org) and skips icons already stored; pass `--force` to fetch them again. Run it after `collectstatic`, since `collectstatic --clear` removes them. An icon that can't be fetched is reported and left out. `icon_url` is the stored icon's static URL, or `""` when there is none, so show no logo then. A running server looks up each icon once, so restart it after fetching.

Every built-in MCP-backed integration has these fields set. AWS Knowledge, Canva and Mercado Libre have no `simple_icon`: their logos are not on Simple Icons. Their categories are `development`, `productivity`, `design`, `commerce`, `sales` and `data`; use these for your own integrations so a catalogue can group them.

Integrations can also point the other way: `telegram`, `slack` and `github_events` receive events a platform pushes in, and an agent answers them in the same channel. See [Webhooks](../manual/webhooks.md).
