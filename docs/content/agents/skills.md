---
title: Skills
sidebar:
  order: 3
---

A skill is a set of instructions an agent loads when a task needs them, in Anthropic's SKILL.md format. Only each skill's name and description are in the model's context up front. When a task fits, the model calls `load_skill` for the full instructions, and `read_skill_file` for a file the skill bundles. So an agent can have many detailed skills without a long system prompt.

The SDK delivers skills with Haystack's `SkillToolset`. It adds no system prompt text: the catalog lives in the `load_skill` tool's description.

## Installing

Skills are a Django app. Add it to `INSTALLED_APPS`:

```python
INSTALLED_APPS = [
    ...,
    "django_ai_sdk",
    "django_ai_sdk.skills",
]
```

An agent that declares skills without the app fails the `ai_sdk.E030` system check.

## Declaring skills

```python
from django_ai_sdk import Agent
from django_ai_sdk.common import prompt
from django_ai_sdk.skills import Skill, SkillPack

release_notes = Skill(
    name="release-notes",
    description="Use when the user asks for release notes or a changelog.",
    instructions=prompt("""
        Group the changes by type: added, changed, fixed.
        One line per change, user-facing words, no ticket numbers.
    """),
    files={"template.md": "## Added\n\n## Changed\n\n## Fixed\n"},
)

writing = SkillPack.from_folder("myapp/skills", name="writing", description="House style")

class SupportAgent(Agent):
    skills = [writing, release_notes]
```

| Source | What it is |
| --- | --- |
| `Skill(...)` | A skill in code. `name` is lowercase letters, digits and dashes (at most 64); `description` says when to use it (at most 1024); `instructions` at most 40,000 characters; `files` maps a path to text, an `ImageContent` or a `FileContent`. |
| `Skill.from_markdown(text)` | A skill from SKILL.md text: `name` and `description` from the YAML frontmatter, the body as `instructions`. Keyword arguments fill or override fields. Frontmatter that is not closed, not valid YAML or not a mapping raises `ValueError`. |
| `SkillPack(name, description, skills)` | Skills that belong together, added at once. A pack holds skills, never tools. |
| `SkillPack.from_folder(path, name=...)` | Every `<path>/<skill>/SKILL.md`, read by Haystack's `FileSystemSkillStore`: its path-traversal checks and its image and PDF handling apply. |
| Any Haystack `SkillStore` | Accepted wherever a skill is, for skills from somewhere else. |

A `Skill` in code that breaks the name, description or instructions limits raises `ValueError` when you define it. A skill from a folder or store that breaks them is logged and left out of the catalog; one whose instructions are too long is refused when the model loads it.

## What the model sees

An agent with skills gets two tools next to its own: `load_skill` and `read_skill_file`. Skills are listed in order, and the first skill of a name wins; a repeated name is logged. The `load_skill` description lists at most 50 skills; `load_skill` still finds the rest by name. A bundled file over 5 MB is refused. Both tools count toward `max_tool_calls`, and oversight sees them as normal tool calls. `GET /agents/{id}/tools/` lists the agent's own tools, without these two.

`get_turn_tools(thread_id, user)` returns `get_tools()` plus the skill tools; a pipeline you build yourself calls it to keep skills.

Skills only teach. The SDK ships no tool that runs commands or scripts: a bundled script comes back from `read_skill_file` as text. If you add a tool that runs commands, gate it with Haystack's `ConfirmationHook`.

## Listing an agent's skills

`GET /agents/{agent_id}/skills/` (django-ninja agents router and DRF `AgentViewSet`) lists every skill the agent has for the caller, name and description: `{"skills": [{"name": ..., "description": ...}]}`. It needs `VIEW_AGENT`, like `/agents/{agent_id}/tools/`, and is a 404 without the skills app.

## Runtime agents

A runtime agent (configured in the database) picks skills by key from `AI_SDK_SKILLS`, the way it picks tools from `AI_SDK_RUNTIME_AGENT_TOOLS`:

```python
AI_SDK_SKILLS = {
    "writing": "myapp.skills.writing",            # a SkillPack
    "release-notes": "myapp.skills.release_notes",  # a Skill
}
```

The `skills` key of the runtime agent endpoints holds the keys it picks, stored by the skills app. They come after any skills its class declares. Creating or updating an agent with a key that is not in `AI_SDK_SKILLS` or a stored skill's name is a 400 that names the unknown keys; a key later removed from `AI_SDK_SKILLS` is skipped, and an update may keep it. Without the app, picking a skill is refused, and setting `AI_SDK_SKILLS` fails the `ai_sdk.E030` check. `GET /agents/runtimes/skills/` (ninja) and `GET runtime-agents/skills/` (DRF) list the catalog for a form, as the tool endpoints do.

## Skills written in the app

A skill can also be a `StoredSkill` row, written in the app instead of in code: `name`, `description` and `instructions`, with the same limits (`full_clean()` checks them). A row without an `owner` is everyone's: a runtime agent picks it by its name, like an `AI_SDK_SKILLS` key, after the `AI_SDK_SKILLS` entries it picks. The catalog endpoints list it after them with `path: ""`. An `AI_SDK_SKILLS` key takes its name: the API refuses a row of that name. Renaming or deleting a row through `SkillService` renames or drops it in the agents that pick it. A disabled row is skipped, and so is a row that no longer passes `full_clean()`, with a warning in the log.

```python
from django_ai_sdk.skills.models import StoredSkill

await StoredSkill.objects.acreate(
    name="meeting-minutes",
    description="Use when the user asks for minutes of a meeting.",
    instructions="Decisions first, then actions with an owner and a date.",
)
```

A row with an `owner` is that user's own: it is not in the catalog, and only that user has it, in every agent with `owned_skills = True`, after all the skills the agent declares or picks, so those win a name clash. Deleting the user deletes their skills.

```python
class AssistantAgent(Agent):
    owned_skills = True
```

## Managing stored skills

`SkillService` (`django_ai_sdk.skills.services`) lists, creates, changes and deletes stored skills, and the routers expose it: `get_skills_router()` for Ninja (mount at `"/"`) and `SkillViewSet` for DRF, registered with the skills app.

| Endpoint | Purpose |
| --- | --- |
| `GET /skills/` | Everyone's skills, for whoever may manage them, and the caller's own |
| `POST /skills/` | A new skill: the caller's own, or everyone's with `"shared": true` |
| `PATCH /skills/{id}/` | Change the fields sent |
| `DELETE /skills/{id}/` | Delete it |

Each skill comes back as `id`, `name`, `description`, `instructions`, `files` (the paths only), `enabled` and `shared`. A typed `name` is slugified (`"My tone"` becomes `my-tone`). Send a SKILL.md file's text as `markdown` and its frontmatter and body fill the fields left empty; a PATCH with `markdown` replaces the fields not sent. A name already taken by the caller, or by everyone's skills for a shared one, is a 409 that says so; the SKILL.md limits are a 400. A skill the caller may not manage is a 404.

Send the files the skill reads once loaded as `files`, path to text (`{"references/template.md": "..."}`): at most 20, together at most 500,000 characters. The model reads them with `read_skill_file`, as with a skill from a folder. A PATCH without `files` keeps them; with `files` it replaces them.

Who may do what is the `skill` [permission domain](../manual/permissions.md), one operation, `MANAGE_SKILL`, checked against the row. By default any signed-in user manages their own skills, and everyone's need the `django_ai_sdk_skills.change_storedskill` permission. To let only staff write skills, override the domain:

```python
from django_ai_sdk.permissions import SkillDefaultPermission

class StaffWritesSkills(SkillDefaultPermission):
    async def has_object_permission(self, user, operation, obj, **kwargs):
        return user.is_staff and await super().has_object_permission(user, operation, obj, **kwargs)

AI_SDK_PERMISSIONS = {"skill": ["myapp.permissions.StaffWritesSkills"]}
```

## Per user or per thread

`get_skills(thread_id, user)` returns the skills for one turn. By default it unpacks the agent's `skills`. The user's own stored skills (`owned_skills`) come after it, in `get_turn_skills()`, so they never win a name clash. Override it to choose skills per user:

```python
class SupportAgent(Agent):
    async def get_skills(self, thread_id="", user=None):
        skills = await super().get_skills(thread_id, user)
        if user is not None and user.is_staff:
            skills.append(internal_runbooks)
        return skills
```
