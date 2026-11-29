from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import django_ai_sdk.oversight as oversight

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "docs/content/manual/oversight.md"


UNLOADED_MODULES = ["packs", "judges.local", "retention", "trial", "turns"]


def test_the_package_loads_the_lazy_modules_on_first_use():
    """The packs register their parts when imported, and the rest serve a pruning job,
    a dry run, a turn opened by hand or a local model. guard and plugin load with the
    SDK but are bound lazily, as django_ai_sdk.common imports this package halfway."""
    modules = [f"django_ai_sdk.oversight.{name}" for name in UNLOADED_MODULES]
    code = (
        "import sys\n"
        "import django_ai_sdk.oversight as oversight\n"
        f"modules = {modules!r}\n"
        "loaded = [name for name in modules if name in sys.modules]\n"
        "assert loaded == [], loaded\n"
        "assert 'open_turn' not in vars(oversight)\n"
        "assert oversight.open_turn.__name__ == 'open_turn'\n"
        "assert 'TurnGuard' not in vars(oversight)\n"
        "assert oversight.TurnGuard.__name__ == 'TurnGuard'\n"
    )
    environment = {**os.environ, "DJANGO_SETTINGS_MODULE": "tests.settings"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=environment,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_judges_have_one_import_path():
    from django_ai_sdk.oversight import judges
    from django_ai_sdk.oversight.judges import base, classifier

    assert {"Judge", "Classifier", "certainty", "load_local_classifier"} <= set(oversight.__all__)
    assert oversight.Judge is base.Judge
    assert oversight.Classifier is classifier.Classifier
    assert not hasattr(judges, "__all__")


def test_judge_engines_are_built_with_judge_constructors_not_exported():
    from django_ai_sdk.oversight import judges

    engines = {"PatternJudge", "LLMJudge", "LocalClassifier", "TypeSafe", "Maybe"}
    assert not engines & set(oversight.__all__)
    assert not engines & set(vars(judges))


def test_tables_and_helpers_for_internal_use_stay_in_their_modules():
    from django_ai_sdk.oversight import packs, patterns, types
    from django_ai_sdk.oversight.packs import security

    internal = {
        patterns: ["mask", "PII_PATTERNS"],
        types: ["TextSpan"],
        security: ["EXFILTRATION_PATTERNS"],
        packs: ["DefaultPolicy"],
    }
    for module, names in internal.items():
        for name in names:
            assert hasattr(module, name)
            assert name not in oversight.__all__
    kept = {"Capture", "Severity", "Outcome", "ResolvedPolicy", "SECRET_PATTERNS"}
    assert kept <= set(oversight.__all__)


def test_ready_made_lenses_are_lens_constructors_not_exported():
    lenses = {"PatternLens", "CheckLens", "PIILens", "SecretsLens", "RefusalLens"}
    lenses |= {"LengthLens", "LanguageLens", "EmptyRetrievalLens", "ToolErrorsLens"}
    pack_lenses = {"PromptInjection", "Exfiltration", "HarmQuestion", "HarmAnswer", "SelfHarm"}
    pack_lenses |= {"Groundedness", "ContextRelevance", "AnswerRelevance", "TakenFrom"}
    assert not (lenses | pack_lenses | {"Helpfulness", "Violation"}) & set(oversight.__all__)
    for preset in ("pattern", "pii", "secrets", "refusal", "length", "language"):
        assert callable(getattr(oversight.Lens, preset))
    assert callable(oversight.Lens.empty_retrieval) and callable(oversight.Lens.tool_errors)


def shown(value) -> str:
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, dict):
        return "{" + ", ".join(f'"{k}": {shown(v)}' for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(shown(v) for v in value) + "]"
    return str(value)


def test_the_settings_table_is_the_defaults():
    from django_ai_sdk.oversight.conf import DEFAULTS

    manual = MANUAL.read_text(encoding="utf-8")
    table = manual.split("## Settings\n", 1)[1].split("\nOutside the dict:", 1)[0]
    rows = re.findall(r"^\| `([A-Z_]+)` \| `([^|]*)` \|", table, re.MULTILINE)
    assert [key for key, _ in rows] == list(DEFAULTS)
    assert {key: default for key, default in rows} == {
        key: shown(value) for key, value in DEFAULTS.items()
    }


def test_adapter_plumbing_stays_in_its_modules():
    from django_ai_sdk.oversight import guard, history, plugin, stream
    from django_ai_sdk.oversight.judges import base
    from django_ai_sdk.oversight.plugin import hooks

    plumbing = {
        guard: ["guarding", "closing_turn", "outlived_turn"],
        stream: ["StreamTurn", "CONTENT_FILTER"],
        history: ["history_for"],
        base: ["judge_label", "ask_judge", "build_judge"],
        plugin: ["build_oversight_hooks"],
        hooks: [
            "OversightHook",
            "GateQuestionHook",
            "StopClosedTurnHook",
            "LimitToolChoiceHook",
            "JudgeToolCallHook",
            "MaskToolResultHook",
            "RecordUsageHook",
            "JudgeAnswerHook",
        ],
    }
    for module, names in plumbing.items():
        for name in names:
            assert hasattr(module, name)
            assert name not in oversight.__all__


def test_open_turn_is_the_one_opener():
    from django_ai_sdk.oversight import turns
    from django_ai_sdk.oversight.guard import TurnGuard

    assert "open_turn" in oversight.__all__
    assert oversight.open_turn is turns.open_turn
    assert not hasattr(turns, "turn") and not hasattr(turns, "OpenTurn")
    assert not hasattr(TurnGuard, "start")


def test_one_form_per_job_for_runs_and_forgetting():
    from django_ai_sdk.oversight import content, plugin

    assert {"apply_oversight", "forget_thread"}.isdisjoint(oversight.__all__)
    assert not hasattr(plugin, "apply_oversight") and not hasattr(plugin, "merge_oversight_hooks")
    assert not hasattr(content, "forget_thread")


def test_a_registered_policy_class_is_looked_up_by_name():
    import pytest

    from django_ai_sdk.oversight import registry

    assert "get_policy_class" in oversight.__all__
    assert oversight.get_policy_class is registry.get_policy_class
    assert "find_policy_class" not in oversight.__all__
    with pytest.raises(LookupError):
        oversight.get_policy_class("no-such-policy")


def test_composition_and_resolution_have_one_name_each():
    from django_ai_sdk.oversight import registry

    gone = {"LensPack", "RulePack", "build_policy", "add_policy_loader"}
    assert gone.isdisjoint(oversight.__all__)
    assert oversight.resolve_policy is registry.resolve_policy
    assert oversight.register_policy_loader is registry.register_policy_loader
    assert callable(oversight.Policy.lens) and callable(oversight.Policy.rule)
