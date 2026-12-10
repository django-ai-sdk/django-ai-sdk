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

## Loading a skill on request

A user message that starts with `/name` of one of the agent's skills loads that skill before the model answers: `/release-notes for 2.4`. The SDK puts a `load_skill` call and its result before the message, so the model does not spend a tool call on it. The reply stores it like a load the model made, so later turns keep the skill. An unknown `/name` passes through untouched. `LoadRequestedSkillHook` does this; it is in `default_hooks()`, so chat, `run(tools=True)` and subagents all get it. An agent that builds its own pipeline adds `default_hooks(self)` to keep it.

`GET /agents/{agent_id}/skills/` (django-ninja agents router and DRF `AgentViewSet`) lists every skill the agent has for the caller, name and description, for a `/name` menu: `{"skills": [{"name": ..., "description": ...}]}`. It needs `VIEW_AGENT`, like `/agents/{agent_id}/tools/`, and is a 404 without the skills app.

## Runtime agents

A runtime agent (configured in the database) picks skills by key from `AI_SDK_SKILLS`, the way it picks tools from `AI_SDK_RUNTIME_AGENT_TOOLS`:

```python
AI_SDK_SKILLS = {
    "writing": "myapp.skills.writing",            # a SkillPack
    "release-notes": "myapp.skills.release_notes",  # a Skill
}
```

The `skills` key of the runtime agent endpoints holds the keys it picks, stored by the skills app. They come after any skills its class declares. Creating or updating an agent with a key that is not in `AI_SDK_SKILLS` is a 400 that names the unknown keys; a key later removed from `AI_SDK_SKILLS` is skipped. Without the app, picking a skill is refused, and setting `AI_SDK_SKILLS` fails the `ai_sdk.E030` check. `GET /agents/runtimes/skills/` (ninja) and `GET runtime-agents/skills/` (DRF) list the catalog for a form, as the tool endpoints do.

## Per user or per thread

`get_skills(thread_id, user)` returns the skills for one turn. By default it unpacks the agent's `skills`. Override it to choose skills per user:

```python
class SupportAgent(Agent):
    async def get_skills(self, thread_id="", user=None):
        skills = await super().get_skills(thread_id, user)
        if user is not None and user.is_staff:
            skills.append(internal_runbooks)
        return skills
```
