# Django AI SDK

Build AI agents in Django. Batteries included: agents, workflows, subagents, oversight, and RAG when you need it. Ready in days.

- Docs: https://django-ai-sdk.github.io/django-ai-sdk/docs/
- GitHub: https://github.com/django-ai-sdk/django-ai-sdk
- PyPI: https://pypi.org/project/django-ai-sdk/
- License: BSD-3-Clause. Python 3.12+, Django 5.2, 6.0 and 6.1.

## Why Django AI SDK

- A streaming chat endpoint from one view: answers, reasoning, tool calls and citations stream as Server-Sent Events that the Vercel AI SDK and OpenAI clients render.
- Conversations are stored for you: threads keep their history in your database.
- Tools out of the box: Python functions, MCP servers, memory, and vendor integrations such as Linear, GitHub, Notion and Stripe.
- RAG over your documents and uploaded files, with hybrid search and query expansion.
- Workflows that run in a worker, wait for a person's approval and continue after a restart.
- Oversight in one Python class: block prompt injection, mask personal data, send risky turns to a person.

## Works with

- Django 5.2, 6.0 and 6.1 on Python 3.12+
- django-ninja and Django REST framework views
- Vercel AI SDK and OpenAI-compatible chat clients
- MCP servers, and vendor integrations installed as Django apps

## Using a coding agent?

Paste this prompt into Claude Code, Codex, Cursor or another coding agent:

> Add Django AI SDK to this Django project. Follow https://django-ai-sdk.github.io/django-ai-sdk/llms.txt

## Setup: create an AI agent in minutes

### 1. Install

Add the package and configure Django.

```bash
uv add django-ai-sdk
# or
pip install django-ai-sdk
```

```python
# settings.py
INSTALLED_APPS = [
    ...
    "django_ai_sdk",
]
```

```bash
python manage.py migrate
```

### 2. Define your agent

Create a class with name, model, and instructions.

```python
# agents.py
from django_ai_sdk import Agent
from django_ai_sdk.common import prompt


class WorkspaceAssistant(Agent):
    name = "Workspace Assistant"
    model = "gpt-5-mini"
    instructions = prompt(
        "You answer the team's questions from the internal docs."
    )
```

### 3. Add RAG, when you need it

Optional: add a RAG provider and return a pipeline to ground answers in your documents.

```python
# agents.py
from django_ai_sdk.rags import (
    BM25QueryExpanderRAG,
    BM25QueryExpanderRAGConfig,
)
from django_ai_sdk.rags.provider import RAGProvider


class WorkspaceAssistant(Agent):
    ...
    rag_provider = RAGProvider()

    async def get_rag_pipeline(self, memory_id=None):
        documents = await self.get_rag_documents(memory_id)
        if not documents:
            return None
        return BM25QueryExpanderRAG(
            documents=documents,
            config=BM25QueryExpanderRAGConfig(top_k=5),
        )
```

### 4. Return a streaming response

Use `as_view()` to return an SSE response.

```python
# views.py
from ninja import Router
from django_ai_sdk.views.schemas import ChatRequest

from .agents import WorkspaceAssistant

router = Router()
agent = WorkspaceAssistant()


@router.post("/threads/{thread_id}/chat")
async def chat(request, thread_id: str, payload: ChatRequest):
    return await agent.as_view(
        payload.messages,
        thread_id=thread_id,
        user=request.user,
    )
```

## In action: more than chat with your documents

- **Stream every token.** Answers stream in as they are written. Reasoning, tool calls and citations arrive as their own events, and the Vercel AI SDK and OpenAI clients render them as they come in.
- **Workflows that wait for a person.** Chain agents into steps that run in a worker. A step can stop for approval and continue on the next worker after a restart.
- **Oversight in one class.** Block prompt injection, mask personal data and send risky turns to a person. Lenses ask the questions and rules act on the answers, in one Python class.
- **Subagents for the hard parts.** A coordinator splits the job between specialists that run in parallel, each with its own tools and instructions.

## What's included

- **Agents:** run the same agent from a view, a background task or a plain API call.
- **Workflows:** chain agent calls into steps. Every step is recorded, so you can see what ran and why.
- **Subagents:** split a hard problem across specialist agents instead of one agent that does everything.
- **Tool calling:** give agents MCP servers, memory and your own Python functions as tools.
- **Streaming responses:** answers stream as they are generated, in the format the Vercel AI SDK reads.
- **Conversation storage:** threads keep their history, so you don't write message storage yourself.
- **RAG pipelines:** ground answers in your documents with hybrid search and query expansion.
- **Reindexing:** refresh embeddings when your documents change, without a rebuild.
- **File processing:** answer questions about the spreadsheets, contracts and reports your users upload.
- **Integrations:** let agents act in the tools your team already uses, such as Zendesk, Linear and GitHub.
- **Workers:** workflow runs and uploads run in a worker on DBOS, in your own database. If a worker dies, the next one picks up the run where it stopped.
- **Oversight:** block prompt injection, mask personal data and send risky turns to a person, from one Python class.

## Full example

```python
# agents.py
from django_ai_sdk import Agent
from django_ai_sdk.common import prompt
from django_ai_sdk.rags import BM25QueryExpanderRAG, BM25QueryExpanderRAGConfig
from django_ai_sdk.rags.provider import RAGProvider

from .tools import create_ticket, find_free_slots


class WorkspaceAssistant(Agent):
    name = "Workspace Assistant"
    model = "gpt-5-mini"
    instructions = prompt(
        "You answer the team's questions from the internal docs. "
        "Cite your sources, and open tickets when asked."
    )
    tools = [create_ticket, find_free_slots]
    integrations = ["linear"]
    oversight = "workspace-guard"
    rag_provider = RAGProvider()

    async def get_rag_pipeline(self, memory_id=None):
        documents = await self.get_rag_documents(memory_id)
        if not documents:
            return None
        return BM25QueryExpanderRAG(
            documents=documents,
            config=BM25QueryExpanderRAGConfig(top_k=5),
        )
```

```python
# views.py
from ninja import Router
from django_ai_sdk.views.schemas import ChatRequest

from .agents import WorkspaceAssistant

router = Router()
agent = WorkspaceAssistant()


@router.post("/threads/{thread_id}/chat")
async def chat(request, thread_id: str, payload: ChatRequest):
    return await agent.as_view(
        payload.messages,
        thread_id=thread_id,
        user=request.user,
    )
```

```python
# settings.py
INSTALLED_APPS = [
    ...,
    "django_ai_sdk",
    "django_ai_sdk.oversight",
    "django_ai_sdk.integrations.linear",
]

AI_SDK_AGENTS = ["workspace.agents.WorkspaceAssistant"]

AI_SDK_INTEGRATIONS = {"linear": {"TOKEN": os.environ["LINEAR_TOKEN"]}}
```

## Studio

Studio is the open-source reference app for the SDK: a Django project that uses every feature, and native apps for macOS, iPhone and iPad that talk to it.

- **Django app:** chat agents, swarms, deep research, memories and RAG, workflows with a worker, MCP integrations, and django-ninja and DRF APIs. Run it in Docker, against your own SDK checkout or the release on PyPI.
- **macOS, iPhone and iPad:** a native SwiftUI client. Streamed chat with reasoning, tool calls, artifacts, citations and file uploads. Build your own agents, and run a workflow and follow it live.

Studio on GitHub: https://github.com/django-ai-sdk/studio. Download for macOS: https://github.com/django-ai-sdk/studio/releases.

## Gateway (alpha)

A self-hosted LLM gateway, built in Django. Each project gets one virtual key. Apps call one URL in the API style they already use (OpenAI, Anthropic or Ollama), and switching provider is one choice in the dashboard.

- **Proxy:** routes each call to the project's provider with its own key, streams the reply back unchanged, and maps model aliases per provider.
- **Limits and usage:** caps open streams, requests per minute and tokens per day and month, and records every call's model, tokens, status and duration. Staff sign in with a passkey or authenticator app.

Alpha: expect breaking changes and reset migrations. Not for production yet.

Gateway website: https://django-ai-sdk.github.io/django-ai-gateway/. Gateway on GitHub: https://github.com/django-ai-sdk/django-ai-gateway.
