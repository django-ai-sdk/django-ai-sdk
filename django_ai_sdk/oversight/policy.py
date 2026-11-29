from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from django.core.checks import Error, Warning
from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.conf import (
    STREAM_MODES,
    deadline_ms,
    setting,
)
from django_ai_sdk.oversight.judges.base import Judge, Unbuilt, build_judges, judge_defined
from django_ai_sdk.oversight.lenses import CheckLens, JudgeLens, Lens
from django_ai_sdk.oversight.rules import Mask, Rule
from django_ai_sdk.oversight.types import INLINE_STAGES, Capture, Mode, Stage, Subject

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

logger = get_logger(__name__)

PREFIX = "ai_sdk.oversight"


class Policy:
    """Subclass it in an app's `oversight.py`."""

    name: str = ""
    label: str = ""
    description: str = ""
    extends: list[str] = []  # noqa: RUF012
    lenses: Sequence[Lens | type[Lens] | Sequence[Any]] = []  # noqa: RUF012
    rules: Sequence[Rule | Sequence[Any]] = []  # noqa: RUF012
    rule_mode: Mode | str | None = None
    capture: Capture | None = None
    stream_mode: str | None = None
    fail_mode: str | None = None
    retention: dict[str, int] = {}  # noqa: RUF012
    origin: str = "code"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.lenses = flatten(cls.lenses)
        cls.rules = flatten(cls.rules)


def policy_lenses(cls: type[Policy]) -> list[Lens]:
    return [lens() if isinstance(lens, type) else lens for lens in flatten(cls.lenses)]


def policy_rules(cls: type[Policy]) -> list[Rule]:
    return flatten(cls.rules)


class LensPack(list[Lens | type[Lens]]):
    """Lenses taken by name from a pack's `lenses`, in the order named; all without names.

    `overrides` set attributes such as `stages` on copies; the pack keeps its own.
    """

    def __init__(
        self, lenses: Iterable[Lens | type[Lens] | Sequence[Any]], *names: str, **overrides: Any
    ) -> None:
        taken = _take(flatten(lenses), names)
        super().__init__(_with_overrides(lens, overrides) for lens in taken)


class RulePack(list[Rule]):
    """Rules taken by name from a pack's `rules`, in the order named; all without names.

    The rules are copies, so setting `mode` or `notice` does not change the pack.
    """

    def __init__(
        self,
        rules: Iterable[Rule | Sequence[Any]],
        *names: str,
        mode: Mode | str | None = None,
        notice: str | None = None,
    ) -> None:
        taken = [copy.copy(rule) for rule in _take(flatten(rules), names)]
        for rule in taken:
            if mode is not None:
                rule.mode = Mode(mode)
            if notice is not None:
                rule.notice = notice
        super().__init__(taken)


def _take[T: (Lens | type[Lens], Rule)](items: Iterable[T], names: tuple[str, ...]) -> list[T]:
    by_name = {item.name: item for item in items}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ImproperlyConfigured(f"Cannot take {missing}: the choices are {sorted(by_name)}")
    return [by_name[name] for name in names] if names else list(by_name.values())


def _with_overrides(lens: Lens | type[Lens], overrides: Mapping[str, Any]) -> Lens | type[Lens]:
    if isinstance(lens, type):
        return lens(**overrides) if overrides else lens
    if not overrides:
        return copy.copy(lens)
    declared = {
        key: value
        for key, value in vars(lens).items()
        if not isinstance(getattr(type(lens), key, None), cached_property)
    }
    return type(lens)(**{**declared, **overrides})


def flatten[T: (Lens | type[Lens], Rule)](items: Iterable[T | Sequence[Any]]) -> list[T]:
    flat: list[T] = []
    for item in items:
        if isinstance(item, Sequence):
            flat.extend(item)
        else:
            flat.append(item)
    return flat


MASKABLE = frozenset({"input", "output", "exchange"})


def validate_policy(cls: type[Policy]) -> None:
    if not cls.name:
        raise ImproperlyConfigured(f"{cls.__name__} must set a non-empty `name`.")
    if cls.rule_mode is not None and cls.rule_mode not in set(Mode):
        raise ImproperlyConfigured(
            f"Policy {cls.name!r}: rule_mode {cls.rule_mode!r} is not one of {[str(m) for m in Mode]}"
        )
    lenses: dict[str, Lens] = {}
    for lens in policy_lenses(cls):
        lens.validate()
        if lens.name in lenses:
            raise ImproperlyConfigured(f"Policy {cls.name!r} declares lens {lens.name!r} twice.")
        lenses[lens.name] = lens
    rules: set[str] = set()
    for rule in policy_rules(cls):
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


def waiting_rule_checks(name: str, resolved: Any) -> list[Any]:
    from django_ai_sdk.oversight.guard.masking import gate_masking_lenses

    messages: list[Any] = []
    gate_masking = {lens.name for lens in gate_masking_lenses(resolved)}
    for rule in resolved.active_rules():
        if rule.mode is not Mode.ENFORCE:
            continue
        lenses = [
            lens
            for n in sorted(rule.lenses())
            if (lens := resolved.lenses.get(n)) is not None and lens.enabled
        ]
        stopping = sorted({a.kind for a in rule.then} & {"block", "restrict_tools"})
        inline = [lens.name for lens in lenses if set(lens.stages) & set(INLINE_STAGES)]
        reflect_only = [lens.name for lens in lenses if set(lens.stages) == {Stage.REFLECT}]
        if stopping and inline and reflect_only:
            messages.append(
                Warning(
                    f"Enforced rule {rule.name!r} in policy {name!r} would "
                    f"{' or '.join(stopping)} on {inline}, but also reads {reflect_only}, "
                    f"judged only at reflect: when {inline} fail or leave it undecided, the "
                    "rule waits for reflect, where it can no longer act.",
                    hint="Judge those lenses inline too, or split the rule: one that blocks on "
                    "the inline lenses, and one for reflect that alerts or queues.",
                    id=f"{PREFIX}.W018",
                )
            )
        masks = [a for a in rule.then if isinstance(a, Mask)]
        masked = sorted(gate_masking & {n for a in masks for n in a.lenses or rule.lenses()})
        after_gate = [lens.name for lens in lenses if Stage.GATE not in lens.stages]
        if masked and after_gate:
            messages.append(
                Warning(
                    f"Enforced rule {rule.name!r} in policy {name!r} masks {masked} in the "
                    f"question, but also reads {after_gate}, judged after the gate: the rule "
                    "waits for them, so the model reads the question unmasked.",
                    hint="Split the rule: one that masks on the gate lenses, and one for the "
                    "others.",
                    id=f"{PREFIX}.W019",
                )
            )
    return messages


def stream_mode_checks(name: str, resolved: Any) -> list[Any]:
    if resolved.stream_mode != "live":
        return []
    acting = resolved.changes_answer_at_finish()
    if not acting:
        return []
    return [
        Warning(
            f"Policy {name!r} masks or withholds the answer at finish ({', '.join(acting)}), "
            "but streams it live: the client has the text before finish judges it.",
            hint="Set stream_mode 'auto' on the policy (or AI_SDK_OVERSIGHT['STREAM_MODE']), "
            "or use a client that applies the data-oversight 'replace'.",
            id=f"{PREFIX}.W011",
        )
    ]


def lens_checks(name: str, resolved: Any) -> list[Any]:
    messages: list[Any] = []
    dead: set[str] = set()
    optional: set[str] = set()
    for lens in resolved.lenses.values():
        named = (
            lens.judges
            if isinstance(lens, JudgeLens)
            else lens.validators
            if isinstance(lens, CheckLens)
            else []
        )
        messages.extend(
            Error(
                f"Lens {lens.name!r} in policy {name!r} names judge {judge!r}, which neither "
                "register_judge nor AI_SDK_OVERSIGHT['JUDGES'] defines",
                id=f"{PREFIX}.E004",
            )
            for judge in named
            if isinstance(judge, str) and not judge_defined(judge)
        )
        if not isinstance(lens, JudgeLens):
            continue
        if lens.enabled and not any(
            _can_answer(judge, lens) for judge in built_judges(resolved, lens)
        ):
            dead.add(lens.name)
            if not lens.usable_judges():
                optional.add(lens.name)
    for rule in resolved.rules.values():
        blind = sorted(rule.lenses() & dead)
        if rule.mode is not Mode.ENFORCE or not blind:
            continue
        if set(blind) <= optional:
            messages.append(
                Warning(
                    f"Enforced rule {rule.name!r} in policy {name!r} reads {blind}, whose "
                    "judges are all optional and none is defined here: it never acts.",
                    id=f"{PREFIX}.W008",
                )
            )
        else:
            messages.append(
                Error(
                    f"Enforced rule {rule.name!r} in policy {name!r} reads {blind}, which no "
                    "judge here can answer.",
                    id=f"{PREFIX}.E007",
                )
            )
    return messages


def _can_answer(judge: Any, lens: Any) -> bool:
    try:
        return not judge.missing() and judge.answers(lens)
    except Exception:
        return False


def built_judges(resolved: Any, lens: Any) -> list[Judge]:
    return [judge for judge in resolved.judges_for(lens) if isinstance(judge, Judge)]


def deadline_errors(name: str, resolved: Any) -> list[Any]:
    from django_ai_sdk.oversight.guard.judging import FAIL_CLOSED_ACTIONS

    messages: list[Any] = []
    for stage in (Stage.GATE, Stage.TOOL):
        deadline = deadline_ms(stage)
        if not deadline:
            continue
        slow: dict[str, float] = {}
        for lens in resolved.active_lenses(stage):
            if not isinstance(lens, JudgeLens):
                continue
            timeouts = [
                judge.timeout
                for judge in built_judges(resolved, lens)
                if judge.external and judge.timeout * 1000 > deadline
            ]
            if timeouts:
                slow[lens.name] = max(timeouts)
        for rule in resolved.active_rules():
            protective = [
                a for a in rule.then if a.kind in FAIL_CLOSED_ACTIONS and stage in a.effective
            ]
            reads = sorted(rule.lenses() & set(slow))
            if rule.mode is not Mode.ENFORCE or not protective or not reads:
                continue
            seconds = max(slow[lens] for lens in reads)
            messages.append(
                Error(
                    f"Enforced rule {rule.name!r} in policy {name!r} reads {reads} at "
                    f"{stage.value}, where it may ask a model judge "
                    f"with a timeout of {seconds:g} s against a "
                    f"{stage.value} deadline of {deadline:g} ms: on a slow answer the "
                    "lens fails, and the rule blocks (or, with FAIL_MODE 'open', lets "
                    "it through unjudged).",
                    hint="Answer the lens with a LocalClassifier "
                    f"instead, raise AI_SDK_OVERSIGHT['DEADLINE_MS']['{stage.value}'] to "
                    "the judge's timeout, or move the lens to reflect.",
                    id=f"{PREFIX}.E013",
                )
            )
    return messages


def policy_errors(name: str, resolved: Any) -> list[str]:
    found = [m for m in lens_checks(name, resolved) if m.is_serious()]
    found += [
        *waiting_rule_checks(name, resolved),
        *stream_mode_checks(name, resolved),
        *deadline_errors(name, resolved),
    ]
    return [m.msg for m in found]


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
            return build_judges(lens.steps())
        if lens.name not in self.judges:
            self.judges[lens.name] = build_judges(lens.steps())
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


def validate_choice(key: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{key} {value!r} is not one of {list(choices)}")
    return str(value)


def default_stream_mode() -> str:
    try:
        return validate_choice("stream_mode", setting("STREAM_MODE"), STREAM_MODES)
    except ValueError as exc:
        raise ImproperlyConfigured(f'AI_SDK_OVERSIGHT["STREAM_MODE"]: {exc}') from None


def default_fail_mode() -> str:
    return "open" if setting("FAIL_MODE") == "open" else "closed"
