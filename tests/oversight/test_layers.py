from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "django_ai_sdk"
OVERSIGHT = "django_ai_sdk.oversight"

SEAMS = {
    f"{OVERSIGHT}.turns": "a workflow step opens its own turn, and side tasks run outside one",
    f"{OVERSIGHT}.agents": "an agent checks the policy it declares in code",
    f"{OVERSIGHT}.calls": "generators and workflows wrap each model call so the turn sees it",
    f"{OVERSIGHT}.conf": "the agent reads whether oversight is on, and its settings",
    f"{OVERSIGHT}.history": "a run and a chat pick the history the stored thread vouches for",
    f"{OVERSIGHT}.guard": "the adapter and subagents find the guard of the turn in flight",
    f"{OVERSIGHT}.guard.request": "a chat, a run and a subagent say whose turn it is",
    f"{OVERSIGHT}.patterns": "a tool receipt leaves out values that look personal or secret",
    f"{OVERSIGHT}.policy": "agents and workflow steps accept a Policy",
    f"{OVERSIGHT}.plugin": "every Haystack Agent the SDK builds runs oversight as hooks from it",
    f"{OVERSIGHT}.registry": "an agent turns its Policy class into the policy's name",
    f"{OVERSIGHT}.stream": "the reply stream passes through oversight, and refusals stream",
    f"{OVERSIGHT}.types": "workflow steps and webhook tasks name the stage they run at",
}


@dataclass(frozen=True)
class Layer:
    modules: tuple[str, ...]
    may_import: tuple[str, ...]
    why: str
    avoids: tuple[str, ...] = ()


LAYERS = {
    "review": Layer(
        modules=(
            f"{OVERSIGHT}.services",
            f"{OVERSIGHT}.schemas",
            f"{OVERSIGHT}.permissions",
            f"{OVERSIGHT}.admin",
        ),
        may_import=("core",),
        why="The read and review API over the record; turns run without it.",
    ),
    "review routes": Layer(
        modules=("django_ai_sdk.contrib.ninja.oversight",),
        may_import=("core", "review"),
        why="The HTTP routes that serve the review API.",
    ),
    "authoring": Layer(
        modules=(f"{OVERSIGHT}.authoring",),
        may_import=("core", "review"),
        why="Policies written at runtime, registered beside code's.",
    ),
    "authoring routes": Layer(
        modules=("django_ai_sdk.contrib.ninja.oversight_authoring",),
        may_import=("seams", "authoring"),
        why="The HTTP routes that serve authoring.",
    ),
    "core": Layer(
        modules=(OVERSIGHT,),
        may_import=(),
        why="Guards turns on its own: no layer above it, no workflows and no routes.",
        avoids=("django_ai_sdk.workflows", "django_ai_sdk.contrib"),
    ),
    "sdk": Layer(
        modules=("django_ai_sdk",),
        may_import=("seams", "review routes", "authoring routes"),
        why="The rest of the SDK: it uses oversight through its seams and mounts the routes.",
    ),
}


def is_under(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def layer_of(module: str) -> str | None:
    for name, layer in LAYERS.items():
        if any(is_under(module, part) for part in layer.modules):
            return name
    return None


def target_layer(module: str) -> str | None:
    return "seams" if module in SEAMS else layer_of(module)


def module_name(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def module_exists(module: str) -> bool:
    # Names compared exactly, so `Foo` is no module next to `foo.py` on macOS.
    path = ROOT.joinpath(*module.split("."))
    names = {p.name for p in path.parent.iterdir()} if path.parent.is_dir() else set()
    return f"{path.name}.py" in names or (path.name in names and (path / "__init__.py").exists())


def imported_modules(path: Path) -> set[str]:
    module = module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                target = ".".join([*base, *([node.module] if node.module else [])])
            else:
                target = node.module or ""
            found.add(target)
            found.update(
                f"{target}.{alias.name}"
                for alias in node.names
                if module_exists(f"{target}.{alias.name}")
            )
    return found


def sources(where: Path) -> list[Path]:
    return sorted(path for path in where.rglob("*.py") if "__pycache__" not in path.parts)


def forbidden_imports(path: Path) -> list[str]:
    name = layer_of(module_name(path))
    layer = LAYERS[name]
    allowed = {name, *layer.may_import, "sdk", None}
    if "core" in allowed:
        allowed.add("seams")
    return sorted(
        target
        for target in imported_modules(path)
        if target_layer(target) not in allowed
        or any(is_under(target, package) for package in layer.avoids)
    )


@pytest.mark.parametrize("path", sources(PACKAGE), ids=module_name)
def test_each_module_imports_only_what_its_layer_may(path):
    found = forbidden_imports(path)
    layer = layer_of(module_name(path))
    assert not found, f"{module_name(path)} ({layer}) may not import {found}"


def test_the_checks_authoring_imports_leave_agents_and_tasks_unloaded():
    # Authoring checks a definition with checks.policy_errors: importing checks must not
    # load the agents or the reflect task.
    tree = ast.parse((PACKAGE / "oversight" / "checks.py").read_text(encoding="utf-8"))
    top_level = {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert top_level.isdisjoint({f"{OVERSIGHT}.agents", f"{OVERSIGHT}.tasks"})


def test_the_guard_never_imports_the_plugin():
    # The plugin opens turns through the guard, so the guard sits below it.
    guard = sources(PACKAGE / "oversight" / "guard")
    found = {
        module_name(path): sorted(
            target
            for target in imported_modules(path)
            if is_under(target, f"{OVERSIGHT}.plugin")
        )
        for path in guard
    }
    assert guard and {module: targets for module, targets in found.items() if targets} == {}


def test_every_module_the_table_names_exists():
    named = [*SEAMS, *(module for layer in LAYERS.values() for module in layer.modules)]
    assert [module for module in named if not module_exists(module)] == []
    assert {layer_of(seam) for seam in SEAMS} == {"core"}


def test_the_scan_sees_lazy_and_relative_imports(tmp_path, monkeypatch):
    fake = tmp_path / "django_ai_sdk" / "oversight"
    fake.mkdir(parents=True)
    (fake / "guard.py").write_text(
        "def f():\n    from django_ai_sdk.workflows import x\n    from ..contrib import y\n"
    )
    monkeypatch.setattr(f"{__name__}.ROOT", tmp_path)
    assert forbidden_imports(fake / "guard.py") == [
        "django_ai_sdk.contrib",
        "django_ai_sdk.workflows",
    ]
