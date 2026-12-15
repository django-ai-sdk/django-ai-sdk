from __future__ import annotations

import json
import re
from typing import Any

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.oversight.authoring.apps import authoring_setting
from django_ai_sdk.oversight.checks import policy_errors, stream_mode_checks
from django_ai_sdk.oversight.lenses import Lens, lens_from_dict
from django_ai_sdk.oversight.policy import Policy, ResolvedPolicy, validate_policy
from django_ai_sdk.oversight.registry import (
    ancestors,
    build_policy,
    find_policy_class,
    get_invalid_policies,
)
from django_ai_sdk.oversight.rules import Rule
from django_ai_sdk.oversight.types import Capture, rank

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,99}$")
MAX_EXTENDS = 20
MAX_LENSES = 50
MAX_RULES = 100
MAX_BYTES = 256 * 1024
# The constructors authored JSON may name with "preset", and the arguments it may pass.
PRESET_ARGS: dict[str, frozenset[str]] = {
    "pattern": frozenset({"keywords"}),
    "pii": frozenset({"kinds"}),
    "secrets": frozenset(),
    "refusal": frozenset(),
    "length": frozenset({"max_chars"}),
    "language": frozenset(),
}
# The judges authored JSON may write inline; every other judge is named.
INLINE_JUDGES: dict[str, frozenset[str]] = {
    "pattern": frozenset({"keywords"}),
    "all_checks": frozenset({"checks"}),
}
RULE_KEYS = frozenset({"name", "when", "then", "mode", "notice", "description"})
POLICY_OPTIONS = ("rule_mode", "capture", "stream_mode", "fail_mode", "retention")
PRESET_LENS_KEYS = frozenset(
    {"preset", "name", "label", "subject", "stages", "sample", "enabled"}
    | {"needs_grounding", "judges_tool_results", "answer"}
)
LENS_KEYS = (PRESET_LENS_KEYS - {"preset"}) | {
    "judges",
    "min_confidence",
    "question",
    "guidance",
    "reads_question",
}
ORIGIN = "authored"


class DefinitionError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


def is_authored(cls: type[Policy] | None) -> bool:
    return cls is not None and cls.origin == ORIGIN


def _check_inline_judge(spec: Any) -> None:
    """A judge name or {"maybe": name} passes; inline, only INLINE_JUDGES with their arguments."""
    if not isinstance(spec, dict) or "maybe" in spec:
        return
    kind = spec.get("kind")
    if "class" in spec or kind not in INLINE_JUDGES:
        raise ValueError(
            f"judge {spec!r} cannot be written here: name it, or write one of "
            f"{sorted(INLINE_JUDGES)} inline"
        )
    named = {"name"} if kind == "pattern" else set()
    extra = sorted(set(spec) - {"kind"} - named - INLINE_JUDGES[kind])
    if extra:
        raise ValueError(
            f"a {kind} judge takes only {sorted(INLINE_JUDGES[kind])} here, not {extra}"
        )
    checks = spec.get("checks", [])
    if not isinstance(checks, list) or not all(isinstance(check, str) for check in checks):
        raise ValueError(f"judge {spec!r}: `checks` is a list of judge names")


def _lens(config: Any) -> Lens:
    if not isinstance(config, dict):
        raise ValueError("a lens is an object")
    name, preset = config.get("name"), config.get("preset", "")
    if preset:
        if preset not in PRESET_ARGS:
            raise ValueError(
                f"lens {name!r}: preset {preset!r} cannot be used here; one of {sorted(PRESET_ARGS)}"
            )
        allowed = PRESET_LENS_KEYS | PRESET_ARGS[preset]
    else:
        allowed = LENS_KEYS
    extra = sorted(set(config) - allowed)
    if extra:
        raise ValueError(f"lens {name!r} does not take {extra} here")
    for spec in config.get("judges") or []:
        _check_inline_judge(spec)
    try:
        return lens_from_dict(config)
    except (ImproperlyConfigured, TypeError) as exc:
        raise ValueError(f"lens {name!r}: {exc}") from None


def _rule(data: Any) -> Rule:
    if not isinstance(data, dict):
        raise ValueError("a rule is an object")
    extra = sorted(set(data) - RULE_KEYS)
    if extra:
        raise ValueError(f"rule {data.get('name')!r} does not take {extra}")
    if not isinstance(data.get("name"), str) or not data["name"].strip():
        raise ValueError("every rule has a name")
    if not isinstance(data.get("then"), list):
        raise ValueError(f"rule {data.get('name')!r}: `then` is a list of actions")
    try:
        return Rule.from_dict(data)
    except (ImproperlyConfigured, KeyError, TypeError) as exc:
        raise ValueError(f"rule {data.get('name')!r}: {exc}") from None


def build_policy_class(name: str, definition: dict[str, Any]) -> type[Policy]:
    """`definition` is PolicyIn's fields; an empty option is left unset."""
    options = {key: definition.get(key) for key in POLICY_OPTIONS}
    attrs: dict[str, Any] = {
        "name": name,
        "label": str(definition.get("label") or ""),
        "description": str(definition.get("description") or ""),
        "extends": [str(parent) for parent in definition.get("extends") or []],
        "lenses": [_lens(config) for config in definition.get("lenses") or []],
        "rules": [_rule(data) for data in definition.get("rules") or []],
        "origin": ORIGIN,
        **{key: value for key, value in options.items() if value not in (None, "", {})},
    }
    return type(f"Authored_{name.replace('-', '_')}", (Policy,), attrs)


def check_definition(name: str, definition: dict[str, Any]) -> tuple[type[Policy], ResolvedPolicy]:
    extends = [str(p) for p in definition.get("extends") or []]
    _fail_on(_shape_problems(name, definition, extends))
    parents, problems = _parents(extends)
    try:
        cls = build_policy_class(name, definition)
    except ValueError as exc:
        raise DefinitionError([*problems, str(exc)]) from None
    _fail_on(problems)
    _fail_on(_inherited_names(parents, cls))
    try:
        validate_policy(cls)
        resolved = build_policy(name, policy_class=cls)
    except (ImproperlyConfigured, LookupError, ValueError) as exc:
        raise DefinitionError([str(exc)]) from None
    _fail_on(_changed_from_parents(parents, _without_rule_mode(name, cls, resolved)))
    _fail_on(_looser_than_parents(parents, resolved))
    _fail_on(_added_errors(name, parents, resolved))
    return cls, resolved


def _added_errors(
    name: str, parents: dict[str, ResolvedPolicy], resolved: ResolvedPolicy
) -> list[str]:
    inherited = {message for built in parents.values() for message in policy_errors(name, built)}
    # A parent that streams live and changes the answer at finish made that choice for all.
    if any(stream_mode_checks(name, built) for built in parents.values()):
        inherited |= {message.msg for message in stream_mode_checks(name, resolved)}
    return [message for message in policy_errors(name, resolved) if message not in inherited]


def _shape_problems(name: str, definition: dict[str, Any], extends: list[str]) -> list[str]:
    problems: list[str] = []
    if not NAME.match(name or ""):
        problems.append("the name is lowercase letters, digits, '-' and '_', up to 100")
    existing = find_policy_class(name)
    if existing is not None and not is_authored(existing):
        problems.append(f"{name!r} is a policy declared in code: pick another name")
    elif name in get_invalid_policies():
        problems.append(f"{name!r} is a policy declared in code that does not load")
    if len(json.dumps(definition, default=str)) > MAX_BYTES:
        problems.append(f"the definition is larger than {MAX_BYTES // 1024} KiB")
    if len(extends) > MAX_EXTENDS:
        problems.append(f"at most {MAX_EXTENDS} policies to extend")
    if len(definition.get("lenses") or []) > MAX_LENSES:
        problems.append(f"at most {MAX_LENSES} lenses")
    if len(definition.get("rules") or []) > MAX_RULES:
        problems.append(f"at most {MAX_RULES} rules")
    missing = [p for p in extends if find_policy_class(p) is None]
    if missing:
        problems.append(f"no policy {missing} to extend")
    authored = [p for p in extends if is_authored(find_policy_class(p))]
    if authored:
        problems.append(f"{authored} are authored: extend only policies declared in code and packs")
    if name in extends:
        problems.append("a policy cannot extend itself")
    return problems


def _parents(extends: list[str]) -> tuple[dict[str, ResolvedPolicy], list[str]]:
    problems: list[str] = []
    inherited = {*extends, *(ancestor for parent in extends for ancestor in ancestors(parent))}
    required = [p for p in authoring_setting("MUST_EXTEND") if p not in inherited]
    if required:
        problems.append(f"every authored policy extends {required} (MUST_EXTEND)")
    parents: dict[str, ResolvedPolicy] = {}
    for parent in extends:
        try:
            parents[parent] = build_policy(parent)
        except Exception as exc:
            problems.append(f"policy {parent!r} does not load: {exc}")
    return parents, problems


def _inherited_names(parents: dict[str, ResolvedPolicy], cls: type[Policy]) -> list[str]:
    own_lenses = {lens.name for lens in cls.lenses}
    own_rules = {rule.name for rule in cls.rules}
    return [
        f"{what} {item!r} of {parent!r} is replaced: name yours differently"
        for parent, built in parents.items()
        for what, own, inherited in (
            ("lens", own_lenses, built.lenses),
            ("rule", own_rules, built.rules),
        )
        for item in sorted(own & set(inherited))
    ]


def _without_rule_mode(name: str, cls: type[Policy], resolved: ResolvedPolicy) -> ResolvedPolicy:
    """The policy resolved as if it set no rule_mode, which may reach inherited rules
    that set no mode: only a change beyond that replaces a parent's rule.
    """
    if cls.rule_mode is None:
        return resolved
    return build_policy(name, policy_class=type(cls.__name__, (cls,), {"rule_mode": None}))


def _changed_from_parents(
    parents: dict[str, ResolvedPolicy], resolved: ResolvedPolicy
) -> list[str]:
    problems: list[str] = []
    for parent, built in parents.items():
        for lens_name, lens in built.lenses.items():
            kept = resolved.lenses.get(lens_name)
            if kept is None or type(kept) is not type(lens) or vars(kept) != vars(lens):
                problems.append(
                    f"lens {lens_name!r} of {parent!r} is replaced: name yours differently"
                )
        for rule_name, rule in built.rules.items():
            kept_rule = resolved.rules.get(rule_name)
            if kept_rule is None or kept_rule.to_dict() != rule.to_dict():
                problems.append(
                    f"rule {rule_name!r} of {parent!r} is replaced: name yours differently"
                )
    return problems


def _looser_than_parents(parents: dict[str, ResolvedPolicy], resolved: ResolvedPolicy) -> list[str]:
    problems: list[str] = []
    for parent, built in parents.items():
        if rank(tuple(Capture), resolved.capture) > rank(tuple(Capture), built.capture):
            problems.append(
                f"capture {str(resolved.capture)!r} keeps more than {parent!r}, "
                f"which captures {str(built.capture)!r}"
            )
        for kind, days in sorted(resolved.retention.items()):
            if days > built.retention.get(kind, days):
                problems.append(
                    f"{kind} retention of {days} days is longer than the "
                    f"{built.retention[kind]} days {parent!r} keeps "
                    "(its own retention, or the RETENTION setting)"
                )
        if resolved.fail_mode == "open" and built.fail_mode != "open":
            problems.append(f"fail_mode 'open' would loosen {parent!r}, which fails closed")
    return problems


def _fail_on(problems: list[str]) -> None:
    if problems:
        raise DefinitionError(problems)
