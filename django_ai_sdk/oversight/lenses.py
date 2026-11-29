from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from django.core.exceptions import ImproperlyConfigured
from pydantic import BaseModel, Field, create_model

from django_ai_sdk.oversight.judges.base import (
    Judge,
    Maybe,
    judge_defined,
    judge_from_json,
)
from django_ai_sdk.oversight.patterns import (
    DEFAULT_PII_KINDS,
    PII_NOT_AFTER,
    PII_PATTERNS,
    PII_VERIFY,
    REFUSAL_PATTERNS,
    SECRET_PATTERNS,
    WORD,
    PatternJudge,
)
from django_ai_sdk.oversight.rules import build_from_kind
from django_ai_sdk.oversight.types import Answer, Stage, Subject

if TYPE_CHECKING:
    from collections.abc import Callable

    from django_ai_sdk.oversight.patterns import PatternTable, Verifier
    from django_ai_sdk.oversight.types import TurnContext

STAGE_SUBJECTS: dict[Stage, frozenset[Subject]] = {
    Stage.GATE: frozenset({Subject.QUESTION}),
    Stage.TOOL: frozenset({Subject.TOOL_CALL}),
    Stage.FINISH: frozenset({Subject.ANSWER, Subject.EXCHANGE, Subject.SOURCES}),
    Stage.REFLECT: frozenset({Subject.QUESTION, Subject.ANSWER, Subject.EXCHANGE, Subject.SOURCES}),
}
DEFAULT_STAGES: dict[Subject, tuple[Stage, ...]] = {
    subject: (next(stage for stage in Stage if subject in STAGE_SUBJECTS[stage]),)
    for subject in Subject
}


@dataclass(kw_only=True)
class AnswerType:
    """The shape of a lens's answer, with its options."""

    kind: ClassVar[str] = ""

    def validate(self, lens_name: str) -> None:
        """Raise ImproperlyConfigured when the options don't fit this type."""

    def parse(self, value: Any) -> Any:
        """Coerce a raw answer to this type; raise ValueError if it isn't one."""
        raise NotImplementedError

    def from_detections(self, labels: list[str]) -> Any:
        raise NotImplementedError

    def value_type(self) -> Any:
        raise NotImplementedError

    def value_description(self, question: str) -> str:
        return question

    def describe(self) -> dict[str, Any]:
        return {}


def _yes_no(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value >= 0.5
    if isinstance(value, str) and value.strip().lower() in {"yes", "true", "1"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"no", "false", "0"}:
        return False
    raise ValueError(f"{value!r} is not a yes or a no")


@dataclass(kw_only=True)
class Flag(AnswerType):
    """Yes or no. Found labels mean yes."""

    kind: ClassVar[str] = "flag"
    yes: str = "Yes."
    no: str = "No."

    def parse(self, value: Any) -> bool:
        return _yes_no(value)

    def from_detections(self, labels: list[str]) -> bool:
        return bool(labels)

    def value_type(self) -> Any:
        return bool


@dataclass(kw_only=True)
class Choice(AnswerType):
    """Exactly one of `labels`. Patterns that find none give `default`, or the last label."""

    kind: ClassVar[str] = "choice"
    labels: list[str] = field(default_factory=list)
    default: str = ""
    criteria: dict[str, str] = field(default_factory=dict)

    def validate(self, lens_name: str) -> None:
        if not self.labels:
            raise ImproperlyConfigured(f"Choice lens {lens_name!r} declares no `labels`.")
        if self.default and self.default not in self.labels:
            raise ImproperlyConfigured(
                f"Choice lens {lens_name!r}: `default` {self.default!r} is not one of its "
                f"labels {self.labels}; add it or set `default` to one."
            )

    def parse(self, value: Any) -> str:
        value = str(value).strip()
        for label in self.labels:
            if label.lower() == value.lower():
                return label
        raise ValueError(f"{value!r} is not one of {self.labels}")

    def from_detections(self, labels: list[str]) -> str:
        fallback = self.default or self.labels[-1]
        return next((label for label in labels if label in self.labels), fallback)

    def value_type(self) -> Any:
        return Literal[tuple(self.labels)]  # ty: ignore[invalid-type-form]

    def value_description(self, question: str) -> str:
        return f"{question} One of: {', '.join(self.labels)}."

    def describe(self) -> dict[str, Any]:
        return {"labels": list(self.labels), "default": self.default or self.labels[-1]}


@dataclass(kw_only=True)
class Score(AnswerType):
    """0 to 1. `low`, `middle` and `high` describe it to judges; thresholds belong in rules."""

    kind: ClassVar[str] = "score"
    low: str = "not at all"
    middle: str = "partly"
    high: str = "completely"

    def parse(self, value: Any) -> float:
        number = float(value)
        if not 0 <= number <= 1:
            raise ValueError(f"{value!r} is not a score from 0 to 1")
        return number

    def from_detections(self, labels: list[str]) -> float:
        return 1.0 if labels else 0.0

    def value_type(self) -> Any:
        return float

    def value_description(self, question: str) -> str:
        return f"{question} 0 means {self.low}, 1 means {self.high}."

    def describe(self) -> dict[str, Any]:
        return {"low": self.low, "high": self.high}


@dataclass(kw_only=True)
class Entities(AnswerType):
    """Which of `labels` occur, and where. No `labels` means any."""

    kind: ClassVar[str] = "entities"
    labels: list[str] = field(default_factory=list)
    per_source: bool = False

    def parse(self, value: Any) -> list[str]:
        if value is None:
            return []
        items = [value] if isinstance(value, str) else list(value)
        found = [str(item) for item in items]
        if self.labels:
            found = [label for label in found if label in self.labels]
        return sorted(set(found))

    def from_detections(self, labels: list[str]) -> list[str]:
        return self.parse(labels)

    def value_type(self) -> Any:
        return list[str]

    def value_description(self, question: str) -> str:
        if self.labels:
            return f"{question} Any of: {', '.join(self.labels)}; empty for none."
        return question

    def describe(self) -> dict[str, Any]:
        return {"labels": list(self.labels)}


ANSWER_TYPES: dict[str, type[AnswerType]] = {
    cls.kind: cls for cls in (Flag, Choice, Score, Entities)
}
OPTIONS = frozenset(option.name for cls in ANSWER_TYPES.values() for option in fields(cls))


def answer_from_json(
    lens_name: str, base: AnswerType, kind: str | None, options: Mapping[str, Any]
) -> AnswerType:
    """Build a JSON lens's answer: `answer` names the type, its options sit flat beside it.

    Options the JSON leaves out keep the lens class's own when it names the class's type.
    """
    kind = base.kind if kind is None else kind
    if not isinstance(kind, str) or kind not in ANSWER_TYPES:
        raise ImproperlyConfigured(f"Unknown answer {kind!r}; one of {sorted(ANSWER_TYPES)}")
    cls = ANSWER_TYPES[kind]
    if misplaced := sorted(set(options) - {option.name for option in fields(cls)}):
        raise ValueError(f"Lens {lens_name!r} answers {kind}, which does not read {misplaced}")
    kept = asdict(base) if type(base) is cls else {}
    return cls(**{**kept, **options})


JUDGE_FIELDS = frozenset({"judges", "question", "guidance", "min_confidence", "reads_question"})


@dataclass(kw_only=True, init=False, repr=False)
class Lens:
    """One typed question about a turn, answered by its `judges`, quickest first.

    The first answer at or above `min_confidence` stands, else the last (unsure);
    confidences are never compared between judges.
    """

    kind: ClassVar[str] = "judge"
    asks_judges: ClassVar[bool] = True

    name: str
    question: str = ""
    answer: AnswerType = field(default_factory=Flag)
    judges: list[Judge | str | Maybe | dict[str, Any] | Callable[..., Any]] = field(
        default_factory=list
    )
    label: str = ""
    guidance: str = ""
    subject: Subject = Subject.QUESTION
    stages: tuple[Stage, ...] = ()
    sample: float = 1.0
    enabled: bool = True
    min_confidence: float = 0.75
    needs_grounding: bool = False
    judges_tool_results: bool = True
    reads_question: bool = True
    _answer_title: str = ""
    _preset: tuple[str, dict[str, Any]] | tuple[()] = ()

    def __init__(self, **values: Any) -> None:
        """A field left out takes the class's own value, so the lens classes that still
        set theirs in a class body (PatternLens, CheckLens, presets, pack lenses) keep them.
        """
        cls = type(self)
        for key, value in values.items():
            unknown = key not in self.__dataclass_fields__ and not hasattr(cls, key)
            if unknown or (not cls.asks_judges and key in JUDGE_FIELDS and value != _default(key)):
                raise ImproperlyConfigured(f"{cls.__name__} has no attribute {key!r}")
        for spec in fields(self):
            if spec.name in values:
                value = values.pop(spec.name)
            elif hasattr(cls, spec.name):
                value = getattr(cls, spec.name)
            elif spec.default_factory is not MISSING:
                value = spec.default_factory()
            else:
                raise TypeError(f"{cls.__name__} needs a `{spec.name}`.")
            setattr(self, spec.name, value)
        for key, value in values.items():
            setattr(self, key, value)
        self.subject = Subject(self.subject)
        self.stages = tuple(Stage(s) for s in self.stages) or DEFAULT_STAGES[self.subject]

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"

    @property
    def display_name(self) -> str:
        return self.label or self.name.replace("_", " ")

    def applies(self, context: TurnContext) -> bool:
        if self.subject is Subject.SOURCES:
            return bool(context.grounding())
        if self.needs_grounding:
            return bool(context.grounding(earlier=True))
        return True

    @staticmethod
    def length(*, max_chars: int = 0, name: str = "length", **fields: Any) -> Lens:
        """A Flag: the subject is longer than `max_chars`."""
        return _preset_lens(
            "length",
            {"max_chars": max_chars},
            {"name": name, **fields},
            judges=[_LengthCheck(max_chars)],
        )

    @staticmethod
    def language(
        *, name: str = "language", subject: Subject = Subject.EXCHANGE, **fields: Any
    ) -> Lens:
        """A Flag: answered in another language than asked. No answer when unsure."""
        return _preset_lens(
            "language", {}, {"name": name, "subject": subject, **fields}, judges=[_LanguageCheck()]
        )

    @staticmethod
    def empty_retrieval(
        *,
        name: str = "empty_retrieval",
        label: str = "Nothing retrieved",
        subject: Subject = Subject.SOURCES,
        **fields: Any,
    ) -> Lens:
        """A Flag: the turn's tool calls found no sources."""
        return _preset_lens(
            "empty_retrieval",
            {},
            {"name": name, "label": label, "subject": subject, **fields},
            judges=[_EmptyRetrievalCheck()],
            lens_class=_EmptyRetrievalLens,
        )

    @staticmethod
    def tool_errors(
        *,
        name: str = "tool_errors",
        label: str = "Tool failures",
        answer: AnswerType | None = None,
        subject: Subject = Subject.EXCHANGE,
        **fields: Any,
    ) -> Lens:
        """A Score: the share of the turn's tool calls that failed. No answer without calls."""
        return _preset_lens(
            "tool_errors",
            {},
            {"name": name, "label": label, "answer": answer or Score(), "subject": subject}
            | fields,
            judges=[_ToolErrorsCheck()],
        )

    def validate(self) -> None:
        self._validate_reading()
        if not self.judges:
            raise ImproperlyConfigured(f"Judge lens {self.name!r} has no `judges`.")
        if not 0 <= self.min_confidence <= 1:
            raise ImproperlyConfigured(
                f"Judge lens {self.name!r}: `min_confidence` must be 0 to 1."
            )
        for judge in self.judges:
            if isinstance(judge, Judge):
                judge.validate(self)

    def _validate_reading(self) -> None:
        if not self.name:
            raise ImproperlyConfigured(f"{type(self).__name__} lens without a `name`.")
        if not isinstance(self.answer, AnswerType):
            hint = f"; write {self.answer.__name__}()" if isinstance(self.answer, type) else ""
            raise ImproperlyConfigured(
                f"Lens {self.name!r}: {self.answer!r} is not an answer{hint}."
            )
        if skipped := [str(s) for s in self.stages if self.subject not in STAGE_SUBJECTS[s]]:
            raise ImproperlyConfigured(
                f"Lens {self.name!r} reads the {self.subject} at {', '.join(skipped)}, "
                "which never reads it."
            )
        if not 0 <= self.sample <= 1:
            raise ImproperlyConfigured(f"Lens {self.name!r}: `sample` must be 0 to 1.")
        self.answer.validate(self.name)

    def usable_judges(self) -> list[Any]:
        return [
            spec.alias if isinstance(spec, Maybe) else spec
            for spec in self.judges
            if not isinstance(spec, Maybe) or judge_defined(spec.alias)
        ]

    def steps(self) -> list[Any]:
        return self.usable_judges()

    def is_final(self, answer: Answer) -> bool:
        return answer.ok and answer.confidence >= self.min_confidence

    def reports_kinds(self, answer: Answer) -> bool:
        return any(
            isinstance(step, PatternJudge) and step.display_name == answer.answerer
            for step in self.steps()
        )

    def answer_title(self) -> str:
        """The lens name in CamelCase plus Answer, unless the lens keeps its v1 title."""
        words = re.split(r"[^0-9A-Za-z]+", self.name)
        return self._answer_title or "".join(w[:1].upper() + w[1:] for w in words) + "Answer"

    def answer_model(self) -> type[BaseModel]:
        return create_model(
            self.answer_title(),
            rationale=(str, Field(description="One or two sentences: why.")),
            value=(
                self.answer.value_type(),
                Field(description=self.answer.value_description(self.question)),
            ),
            confidence=(float, Field(ge=0, le=1, description="How sure you are, 0 to 1.")),
        )

    def describe(self) -> dict[str, Any]:
        described = {
            "name": self.name,
            "kind": self.kind,
            "answer": self.answer.kind,
            "label": self.display_name,
            "subject": str(self.subject),
            "stages": [str(s) for s in self.stages],
            "sample": self.sample,
            "enabled": self.enabled,
            **self.answer.describe(),
        }
        if self.asks_judges:
            described |= {"question": self.question, "min_confidence": self.min_confidence}
        return described


def _default(name: str) -> Any:
    spec = Lens.__dataclass_fields__[name]
    return spec.default if spec.default_factory is MISSING else spec.default_factory()


@dataclass(kw_only=True, init=False, repr=False)
class PatternLens(Lens):
    """Answers Entities by regexes and keywords, with spans a Mask can mask. Always sure."""

    kind = "pattern"
    asks_judges = False
    answer = Entities()
    patterns: PatternTable = field(default_factory=dict)
    keywords: PatternTable = field(default_factory=dict)
    verify: Mapping[str, Verifier] = field(default_factory=dict)
    not_after: Mapping[str, str] = field(default_factory=dict)
    flags: int = re.IGNORECASE

    @cached_property
    def finder(self) -> PatternJudge:
        return PatternJudge(
            self.pattern_table(),
            keywords=self.keywords,
            verify=self.verify,
            not_after=self.not_after,
            flags=self.flags,
            miss_confidence=1.0,
        )

    def pattern_table(self) -> PatternTable:
        return self.patterns

    def validate(self) -> None:
        self._validate_reading()
        if not isinstance(self.answer, Entities):
            raise ImproperlyConfigured(f"Pattern lens {self.name!r} answers Entities only.")
        if not self.pattern_table() and not self.keywords:
            raise ImproperlyConfigured(
                f"Pattern lens {self.name!r} has no `patterns` or `keywords`."
            )
        try:
            self.finder
        except re.error as exc:
            raise ImproperlyConfigured(f"Pattern lens {self.name!r}: bad regex: {exc}") from None

    def steps(self) -> list[Any]:
        return [self.finder]

    def is_final(self, answer: Answer) -> bool:
        return answer.ok


def _preset_lens(
    preset: str,
    args: dict[str, Any],
    fields: dict[str, Any],
    *,
    lens_class: type[Lens] | None = None,
    **owned: Any,
) -> Lens:
    """A constructor's lens, remembering its arguments so a change re-runs it.

    `owned` are the fields the constructor sets itself; passing one is an error.
    Lenses that answer by their own checks are final at any confidence, as v1 check lenses.
    """
    owned.setdefault("min_confidence", 0)
    if taken := sorted(set(owned) & set(fields)):
        raise ImproperlyConfigured(f"Lens.{preset}() sets its own {', '.join(taken)}")
    lens_class = lens_class or Lens
    return lens_class(**owned, **fields, _preset=(preset, {**args, **fields}))


def changed_lens(lens: Lens, changes: Mapping[str, Any]) -> Lens:
    """A copy of `lens` with `changes`; a constructor's lens is built again by it."""
    if lens._preset:
        preset, args = lens._preset
        return PRESETS[preset](**{**args, **changes})
    declared = {
        key: value
        for key, value in vars(lens).items()
        if not isinstance(getattr(type(lens), key, None), cached_property)
    }
    return type(lens)(**{**declared, **changes})


def _check_lens(
    *, validators: list[Any] | None = None, timeout: float | None = None, **fields: Any
) -> Lens:
    """The JSON check lens: its validators run as one Judge.all_checks."""
    if taken := sorted({"judges", "min_confidence"} & set(fields)):
        raise ImproperlyConfigured(f"Check lens has no attribute {', '.join(taken)}")
    judges = [Judge.all_checks(validators or [], timeout=timeout)]
    return Lens(judges=judges, min_confidence=0, **fields)


LENS_KINDS: dict[str, Callable[..., Lens]] = {
    "pattern": PatternLens,
    "check": _check_lens,
    "judge": Lens,
}


def lens_from_dict(node: Mapping[str, Any]) -> Lens:
    """JSON names code only by a registered judge name, never a path.

    The JSON lens keeps `answer` as a type name with its options flat beside it;
    answer_from_json folds them into the lens's answer object.
    """
    node = dict(node)
    preset = node.pop("preset", "")
    if preset:
        if preset not in PRESETS:
            raise ImproperlyConfigured(f"Unknown lens preset {preset!r}; one of {sorted(PRESETS)}")
        cls, kind = PRESETS[preset], node.pop("kind", "")
        if kind and kind != PRESET_KINDS[preset]:
            raise ImproperlyConfigured(
                f"Preset {preset!r} is a {PRESET_KINDS[preset]} lens, not a {kind} one"
            )
    else:
        cls, node = build_from_kind(LENS_KINDS, node, "lens kind")
    if isinstance(node.get("judges"), list):
        node["judges"] = [judge_from_json(spec) for spec in node["judges"]]
    answer = node.pop("answer", None)
    options = {key: node.pop(key) for key in OPTIONS & set(node)}
    lens = cls(**node)
    if answer is not None or options:
        lens.answer = answer_from_json(lens.name, lens.answer, answer, options)
    lens.validate()
    return lens


MIN_LANGUAGE_WORDS = 3


@dataclass(kw_only=True, init=False, repr=False)
class PIILens(PatternLens):
    """Personal data by kind, checksum-verified where possible.

    `kinds` defaults to email, iban (mod-97), credit_card (Luhn), phone (international)
    and ip_address. Add a kind of your own, such as a country's id number, with
    `register_pii_kind`, then name it here. Own `patterns` come after, unverified.
    """

    name = "pii"
    kinds: list[str] = field(default_factory=lambda: list(DEFAULT_PII_KINDS))
    verify = PII_VERIFY
    not_after = PII_NOT_AFTER
    flags = 0

    def pattern_table(self) -> PatternTable:
        kinds = self.kinds or DEFAULT_PII_KINDS
        unknown = sorted(set(kinds) - set(PII_PATTERNS))
        if unknown:
            raise ImproperlyConfigured(
                f"Unknown personal data kinds {unknown}; known: {sorted(PII_PATTERNS)}"
            )
        own = self.patterns if isinstance(self.patterns, Mapping) else {"": list(self.patterns)}
        return {**{kind: PII_PATTERNS[kind] for kind in kinds}, **own}


class SecretsLens(PatternLens):
    name = "secrets"
    patterns = SECRET_PATTERNS
    flags = 0


class RefusalLens(Lens):
    name = "refusal"
    label = "Refusal"
    question = "Does the assistant decline to answer?"
    answer = Flag(yes="Declines, deflects or says it cannot help.", no="Answers, even partly.")
    subject = Subject.ANSWER
    judges = [PatternJudge(REFUSAL_PATTERNS), Maybe("classifier")]  # noqa: RUF012
    _answer_title = "RefusalLensAnswer"


class _LengthCheck(Judge):
    name = "check"

    def __init__(self, max_chars: int) -> None:
        super().__init__()
        self.max_chars = max_chars

    def validate(self, lens: Lens) -> None:
        if not isinstance(self.max_chars, int) or self.max_chars < 1:
            raise ImproperlyConfigured(f"Length lens {lens.name!r} needs `max_chars` of 1 or more.")

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        text = context.text(lens.subject)
        return Answer(value=len(text) > self.max_chars, rationale=f"{len(text)} characters")


_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset("the and is are was to of in that it for you with on this have be not".split()),
    "nl": frozenset("de het een en is van dat niet je ik op te zijn met voor maar wat".split()),
    "de": frozenset("der die das und ist nicht ich sie es zu mit den von ein eine auf".split()),
    "fr": frozenset("le la les et est un une des que pas je vous il de pour dans sur".split()),
    "es": frozenset("el la los las y es un una que no de en por para con se lo".split()),
}


def guess_language(text: str) -> tuple[str, float]:
    """Guess (language code, confidence) from stopwords. ("", 0) when unsure."""
    words = [word.lower() for word in WORD.findall(text)]
    if len(words) < MIN_LANGUAGE_WORDS:
        return "", 0.0
    counts = {lang: sum(word in stop for word in words) for lang, stop in _STOPWORDS.items()}
    lang, best = max(counts.items(), key=lambda item: item[1])
    if not best:
        return "", 0.0
    return lang, round(best / sum(counts.values()), 3)


class _LanguageCheck(Judge):
    """No answer when unsure."""

    name = "check"

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        asked, _ = guess_language(context.input)
        replied, confidence = guess_language(context.output)
        if not asked or not replied:
            return None
        return Answer(
            value=asked != replied,
            confidence=confidence,
            rationale=f"asked in {asked}, answered in {replied}",
        )


class _EmptyRetrievalLens(Lens):
    """Asked whenever the turn made tool calls: no fresh sources is then the yes."""

    def applies(self, context: TurnContext) -> bool:
        return bool(context.tool_calls)


class _EmptyRetrievalCheck(Judge):
    name = "check"

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        found = len(context.fresh_sources())
        return Answer(value=bool(context.tool_calls) and not found, rationale=f"{found} sources")


class _ToolErrorsCheck(Judge):
    """No answer without tool calls."""

    name = "check"

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        if not context.tool_calls:
            return None
        failed = sum(call.error for call in context.tool_calls)
        return Answer(value=failed / len(context.tool_calls), rationale=f"{failed} failed")


PRESETS: dict[str, Callable[..., Lens]] = {
    "pii": PIILens,
    "secrets": SecretsLens,
    "refusal": RefusalLens,
    "length": Lens.length,
    "language": Lens.language,
    "empty_retrieval": Lens.empty_retrieval,
    "tool_errors": Lens.tool_errors,
}
# The JSON lens kind each preset reads as, until the JSON drops "kind".
PRESET_KINDS: dict[str, str] = {
    "pii": "pattern",
    "secrets": "pattern",
    "refusal": "judge",
    "length": "check",
    "language": "check",
    "empty_retrieval": "check",
    "tool_errors": "check",
}
