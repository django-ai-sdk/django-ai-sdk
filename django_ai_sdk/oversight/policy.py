from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.judges.base import Judge, Unbuilt, build_judges
from django_ai_sdk.oversight.lenses import Lens, changed_lens
from django_ai_sdk.oversight.rules import Mask, Rule
from django_ai_sdk.oversight.types import Capture, Mode, Stage, Subject

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = get_logger(__name__)


class Policy:
    """Subclass it in an app's `oversight.py`."""

    name: str = ""
    label: str = ""
    description: str = ""
    extends: list[str] = []  # noqa: RUF012
    lenses: Sequence[Lens] = []  # noqa: RUF012
    rules: Sequence[Rule] = []  # noqa: RUF012
    rule_mode: Mode | str | None = None
    capture: Capture | None = None
    stream_mode: str | None = None
    fail_mode: str | None = None
    retention: dict[str, int] = {}  # noqa: RUF012
    origin: str = "code"

    @classmethod
    def lens(cls, name: str, **changes: Any) -> Lens:
        """A copy of this policy's lens `name`; a constructor's lens is built again with `changes`."""
        lens = _own_part(cls, "lens", cls.lenses, name)
        return changed_lens(lens, changes) if changes else copy.copy(lens)

    @classmethod
    def rule(cls, name: str, **changes: Any) -> Rule:
        """A copy of this policy's rule `name` with `changes`, such as `mode` or `notice`."""
        rule = _own_part(cls, "rule", cls.rules, name)
        kept: dict[str, Any] = {
            "when": rule.when,
            "then": rule.then,
            "mode": rule.mode,
            "notice": rule.notice,
            "description": rule.description,
        }
        return Rule(rule.name, **{**kept, **changes})


def _own_part[T: (Lens, Rule)](cls: type[Policy], kind: str, parts: Sequence[T], name: str) -> T:
    by_name = {part.name: part for part in parts}
    if name not in by_name:
        raise ImproperlyConfigured(
            f"Policy {cls.name!r} has no {kind} {name!r}: the choices are {sorted(by_name)}"
        )
    return by_name[name]


MASKABLE = frozenset({Subject.QUESTION, Subject.ANSWER, Subject.EXCHANGE})


def validate_policy(cls: type[Policy]) -> None:
    if not cls.name:
        raise ImproperlyConfigured(f"{cls.__name__} must set a non-empty `name`.")
    if cls.rule_mode is not None and cls.rule_mode not in set(Mode):
        raise ImproperlyConfigured(
            f"Policy {cls.name!r}: rule_mode {cls.rule_mode!r} is not one of {[str(m) for m in Mode]}"
        )
    for attribute, kind in (("lenses", Lens), ("rules", Rule)):
        for item in getattr(cls, attribute):
            if not isinstance(item, kind):
                raise ImproperlyConfigured(
                    f"Policy {cls.name!r}: {item!r} in `{attribute}` is not a {kind.__name__}; "
                    f"unpack a list with *, or take one with SecurityPack.{kind.__name__.lower()}(name)."
                )
    lenses: dict[str, Lens] = {}
    for lens in cls.lenses:
        lens.validate()
        if lens.name in lenses:
            raise ImproperlyConfigured(f"Policy {cls.name!r} declares lens {lens.name!r} twice.")
        lenses[lens.name] = lens
    rules: set[str] = set()
    for rule in cls.rules:
        if rule.name in rules:
            raise ImproperlyConfigured(f"Policy {cls.name!r} declares rule {rule.name!r} twice.")
        validate_rule(rule, lenses)
        rules.add(rule.name)


def validate_rule(rule: Rule, lenses: Mapping[str, Lens]) -> None:
    if not rule.then:
        raise ImproperlyConfigured(f"Rule {rule.name!r} does nothing: give it `then`.")
    read = [lenses[name] for name in sorted(rule.lenses()) if name in lenses]
    calls = [lens.name for lens in read if lens.subject is Subject.TOOL_CALL]
    later = [
        lens.name
        for lens in read
        if lens.subject is not Subject.TOOL_CALL and Stage.GATE not in lens.stages
    ]
    if calls and later:
        raise ImproperlyConfigured(
            f"Rule {rule.name!r} reads tool call lenses {calls} next to {later}, judged "
            "after the tool stage, when a call's answer is gone: give the tool call its own "
            "rule, or read what the turn's tools did in a check lens on the exchange."
        )
    for name in sorted(rule.when.lenses("disputed")):
        lens = lenses.get(name)
        if lens is not None and lens.answer.kind not in {"flag", "choice"}:
            raise ImproperlyConfigured(
                f"Rule {rule.name!r} tests whether {lens.answer.kind} lens {name!r} is disputed, "
                "but only a yes/no or a label can be: two scores or lists rarely match."
            )
    for action in rule.then:
        if not isinstance(action, Mask):
            continue
        for name in sorted(set(action.lenses) or rule.lenses()):
            lens = lenses.get(name)
            if lens is not None and lens.subject not in MASKABLE:
                hint = (
                    "a tool call's arguments are never masked: block the call (Block) or take "
                    "the tool away (RestrictTools). Tool results are masked by the gate's mask "
                    "rules."
                    if lens.subject == "tool_call"
                    else "only the question and the answer are masked."
                )
                raise ImproperlyConfigured(
                    f"Rule {rule.name!r} masks what {lens.subject} lens {name!r} found, but {hint}"
                )
            if lens is not None and lens.answer.kind != "entities":
                raise ImproperlyConfigured(
                    f"Rule {rule.name!r} masks what {lens.answer.kind} lens {name!r} found, but "
                    "only an entities lens says where: name the lenses to mask, "
                    "Mask(lenses=[...])."
                )


@dataclass
class ResolvedPolicy:
    name: str
    label: str = ""
    description: str = ""
    lenses: dict[str, Lens] = field(default_factory=dict)
    rules: dict[str, Rule] = field(default_factory=dict)
    capture: Capture = Capture.FULL
    stream_mode: str = "auto"
    fail_mode: str = "closed"
    retention: dict[str, int] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    origin: str = "code"
    extends: list[str] = field(default_factory=list)
    # Kept here, never on a lens: the authored-parent check compares lens fields.
    judges: dict[str, list[Judge | Unbuilt]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def judges_for(self, lens: Lens) -> list[Judge | Unbuilt]:
        """The lens's judges, built on first ask and kept for this resolved policy."""
        if self.lenses.get(lens.name) is not lens:
            return build_judges(lens.usable_judges())
        if lens.name not in self.judges:
            self.judges[lens.name] = build_judges(lens.usable_judges())
        return self.judges[lens.name]

    def changes_answer_at_finish(self) -> list[str]:
        finish = self.active_lenses(Stage.FINISH)
        reads = {
            "block": {lens.name for lens in finish},
            "mask": {
                lens.name for lens in finish if lens.subject in {Subject.ANSWER, Subject.EXCHANGE}
            },
        }
        return sorted(
            rule.name
            for rule in self.rules.values()
            if rule.mode is Mode.ENFORCE
            and any(rule.lenses() & reads.get(action.kind, set()) for action in rule.then)
        )

    @property
    def fails_closed(self) -> bool:
        return self.fail_mode != "open"

    def holds_answer(self) -> bool:
        return self.stream_mode == "auto" and bool(self.changes_answer_at_finish())

    def blocks_tool_calls(self) -> bool:
        calls = {lens.name for lens in self.active_lenses(Stage.TOOL, Subject.TOOL_CALL)}
        return any(
            rule.mode is Mode.ENFORCE
            and rule.lenses() & calls
            and any(action.kind in {"block", "mask", "restrict_tools"} for action in rule.then)
            for rule in self.rules.values()
        )

    def active_lenses(self, stage: Stage, subject: Subject | None = None) -> list[Lens]:
        return [
            lens
            for lens in self.lenses.values()
            if lens.enabled
            and stage in lens.stages
            and (subject is None or lens.subject is subject)
        ]

    def active_rules(self) -> list[Rule]:
        return [rule for rule in self.rules.values() if rule.mode is not Mode.OFF]

    def has_stage(self, stage: Stage) -> bool:
        return any(stage in lens.stages for lens in self.lenses.values() if lens.enabled)
