---
title: Workflow Tools for Agents
sidebar:
  order: 2
---

An agent can find, start and check workflows for the user it runs for. The tools live in `django_ai_sdk.workflows.tools`. The tools apply `WorkflowService`'s permission checks and turn a result or a refusal into a sentence for the model.

```python
from django_ai_sdk import Agent
from django_ai_sdk.workflows.tools import stop_workflow_run_tool, workflow_tools

class SupportAgent(Agent):
    instructions = "Call find_workflows, ask for missing inputs, then start_workflow."
    tools = [*workflow_tools(), stop_workflow_run_tool]
```

`workflow_tools()` is the default set. The other tools are opt-in, one factory each.

| Tool | The model passes | What it does | Needs | Default set |
| --- | --- | --- | --- | --- |
| `find_workflows` | nothing | Lists the workflows the user may start, each with its inputs (`WorkflowService.list_runnable`) | `RUN_WORKFLOW` | yes |
| `start_workflow` | `workflow`, `inputs` (`[{name, value}]` pairs) | Checks the key and the inputs, then starts the run and returns its id | `RUN_WORKFLOW` | yes |
| `check_workflow_run` | `run_id` | The run's status, the step it waits on, or its result | `VIEW_WORKFLOW` on the run | yes |
| `stop_workflow_run` | `run_id` | Stops a pending or running run; the step in flight finishes | the user's own run | no |
| `resume_workflow_run` | `run_id` | Runs a failed or cancelled run again, after the steps that completed | the user's own run | no |
| `decide_workflow_step` | `run_id`, `approved`, `note` | Approves or rejects the step the run waits on (`WorkflowService.decide`) | `APPROVE_WORKFLOW` and `VIEW_WORKFLOW` on the run; never the user's own run | no |

An anonymous user gets none of the tools. A refusal is a short sentence the model can act on, such as `There is no workflow 'x' you can start. Call find_workflows first.` It never names a workflow the user may not see.

## Starting a run

`start_workflow` takes its inputs as `[{"name": "topic", "value": "tea"}]` pairs, so its schema works with strict tool calling, which cannot send an object with free keys. A value is text and takes the input's declared type: `"3"` for an `int`, `"true"` for a `bool`. An object of name: value works too, for a caller that is not strict; a `list`, `dict` or `object` input needs that form.

It answers with JSON a chat client can show as a run card:

```json
{"run_id": "…", "workflow_id": "…", "workflow": "brief", "name": "Brief",
 "message": "Started brief. Call check_workflow_run with run_id for its status."}
```

`name` is the definition's `title`, else the key. `workflow_id` is `null` for a registered workflow.

## Where a run's result goes

`check_workflow_run` reads a started run back later. To do something when a run starts, such as remembering which thread to post its result in, pass `on_started`:

```python
async def remember_thread(run, thread_id):
    await RunThread.objects.acreate(run_id=run.id, thread_id=thread_id)

class SupportAgent(Agent):
    tools = [*workflow_tools(on_started=remember_thread)]
```

## Asking the user first

`start_workflow` starts at once. To ask the user before a run starts, key a Haystack `ConfirmationHook` on `"start_workflow"`. In its strategy, call `check_workflow_start(workflow, inputs, user=user)` first, with the tool call's `inputs` in either shape. It returns the reason the start would be refused (unknown workflow, not allowed, bad inputs) or `None`, so a start that cannot run never reaches an Approve button.

## Inside a workflow run

The runner marks every step it runs (`is_in_workflow_run()` in `django_ai_sdk.workflows.steps`). Inside a step, `start_workflow`, `resume_workflow_run` and `decide_workflow_step` refuse with `Not available inside a workflow run.` Finding, checking and stopping still work.

## Runtime agents

Runtime agents choose tools from `AI_SDK_RUNTIME_AGENT_TOOLS`. The workflow tools are not in it by default; add the ones you want:

```python
AI_SDK_RUNTIME_AGENT_TOOLS = {
    "find_workflows": "django_ai_sdk.workflows.tools.find_workflows_tool",
    "start_workflow": "django_ai_sdk.workflows.tools.start_workflow_tool",
    "check_workflow_run": "django_ai_sdk.workflows.tools.check_workflow_run_tool",
}
```
