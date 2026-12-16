from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, ClassVar

from django.core.exceptions import ImproperlyConfigured

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.calls import settled
from django_ai_sdk.oversight.conf import build_configured, setting
from django_ai_sdk.oversight.types import Answer, Subject
from django_ai_sdk.utils import resolve_setting

if TYPE_CHECKING:
    import weakref
    from collections.abc import Callable

    from django_ai_sdk.oversight.judges.llm import LLMJudge
    from django_ai_sdk.oversight.judges.local import LocalClassifier
    from django_ai_sdk.oversight.judges.typesafe import TypeSafe
    from django_ai_sdk.oversight.lenses import Lens
    from django_ai_sdk.oversight.patterns import PatternJudge
    from django_ai_sdk.oversight.types import TurnContext

logger = get_logger(__name__)

DEFAULT_TIMEOUT = 30.0

UNAVAILABLE = "unavailable"

TOO_LONG = "too long"
NO_VERDICT = "no verdict"
NOT_SET_UP = "not set up"

UNSTATED_CONFIDENCE = 0.5
MISS_CONFIDENCE = 0.5

HISTORY_MESSAGES = 6
HISTORY_ITEM_CHARS = 500
TITLE_CHARS = 200


def modules_installed(*modules: str) -> bool:
    return all(find_spec(module) is not None for module in modules)


def unavailable(exc: BaseException) -> str:
    """Names the error and the one it wraps, never their text: it may hold a URL or a key."""
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if cause is None or type(cause) is type(exc):
        return f"{UNAVAILABLE}: {type(exc).__name__}"
    return f"{UNAVAILABLE}: {type(exc).__name__} ({type(cause).__name__})"


def is_unavailable(error: str) -> bool:
    return error.startswith(f"{UNAVAILABLE}: ")


class Judge(ABC):
    """Build one with a named constructor: Judge.pattern, .llm, .local, .typesafe, .maybe.

    Subclass it only for an engine of your own: `answer` returns None to abstain and
    let the next judge try. `confidence` is 0 to 1 on this judge's own scale,
    compared with a lens's `min_confidence`.
    """

    external: ClassVar[str] = ""
    timeout: float = DEFAULT_TIMEOUT
    name: str = ""
    TEXT_CHARS: ClassVar[int] = 0
    # The `text_chars` this judge was built with, None when it keeps its class's limit.
    text_chars: int | None = None
    # An external judge sees personal data masked unless built with mask_personal=False.
    mask_personal: bool = True

    def __init__(
        self,
        *,
        name: str = "",
        timeout: float | None = None,
        text_chars: int | None = None,
        mask_personal: bool = True,
    ) -> None:
        if name:
            self.name = name
        if timeout is not None:
            self.timeout = timeout
        if text_chars is not None:
            self.text_chars = text_chars
        self.mask_personal = mask_personal

    @property
    def masks_personal(self) -> bool:
        return bool(self.external) and self.mask_personal

    @property
    def text_limit(self) -> int:
        """The most text this judge reads: its own `text_chars`, else its class's `TEXT_CHARS`."""
        return self.TEXT_CHARS if self.text_chars is None else self.text_chars

    @staticmethod
    def pattern(**options: Any) -> PatternJudge:
        """Regexes and keywords: a hit is sure; a miss has `miss_confidence`.

        Keywords: patterns, keywords, kinds, verify, not_after, flags,
        miss_confidence, name, timeout. A table is a dict {label: [regex]} or a
        list, whose hits take the lens name. `kinds` names registered personal
        data kinds, read before `patterns`.
        """
        from django_ai_sdk.oversight.patterns import PatternJudge

        judge = PatternJudge(**options)
        judge.compiled()
        return judge

    @staticmethod
    def llm(**options: Any) -> LLMJudge:
        """A model asked the lens's question.

        Keywords: model, llm, base_url, api_key_env, generation_kwargs, timeout,
        name, text_chars, mask_personal. `text_chars` None keeps the default limit.
        `mask_personal=False` sends personal data unmasked.
        """
        from django_ai_sdk.oversight.judges.llm import LLMJudge

        return LLMJudge(**options)

    @staticmethod
    def local(**options: Any) -> LocalClassifier:
        """A local ONNX classifier.

        Keywords: model, file, positive, name, timeout, text_chars. `model` and
        `file` None keep the default model.
        """
        from django_ai_sdk.oversight.judges.local import LocalClassifier

        return LocalClassifier(
            **{key: value for key, value in options.items() if value is not None}
        )

    @staticmethod
    def typesafe(**options: Any) -> TypeSafe:
        """The TypeSafe classifier service.

        Keywords: model, name, timeout, text_chars, mask_personal.
        `mask_personal=False` sends personal data unmasked.
        """
        from django_ai_sdk.oversight.judges.typesafe import TypeSafe

        return TypeSafe(**options)

    @staticmethod
    def maybe(name: str) -> Maybe:
        """The judge named `name`, asked only when the deployment defines it."""
        return Maybe(name)

    @staticmethod
    def all_checks(
        checks: list[str | Callable[..., Any]], *, timeout: float | None = None
    ) -> AllChecks:
        """Every check, a registered function name or a function: yes if any says yes,
        their reasons joined with "; ". It answers a Flag, as "check".
        """
        return AllChecks(checks, timeout=timeout)

    @abstractmethod
    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None: ...

    def validate(self, lens: Lens) -> None:
        """Raise ImproperlyConfigured when this judge cannot answer `lens`."""

    @property
    def display_name(self) -> str:
        return self.name or type(self).__name__.lower()

    def missing(self) -> str:
        """Why this judge can't run here, or "" when it can."""
        return ""

    def answers(self, lens: Lens) -> bool:
        return True

    def describe(self) -> dict[str, Any]:
        described = {
            "name": self.display_name,
            "external": self.external,
            "class": type(self).__name__,
        }
        if self.external:
            described["mask_personal"] = self.mask_personal
        return described

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.display_name!r}>"


@dataclass(frozen=True)
class Unbuilt:
    """A judge spec that does not build: asking it answers with the build error."""

    label: str
    error: Exception


def build_judges(specs: list[Any]) -> list[Judge | Unbuilt]:
    built: list[Judge | Unbuilt] = []
    for spec in specs:
        try:
            built.append(build_judge(spec))
        except Exception as exc:
            built.append(Unbuilt(judge_label(spec), exc))
    return built


async def ask_judge(
    judge: Judge | Unbuilt | str | Callable[..., Any], lens: Lens, context: TurnContext
) -> Answer | None:
    """Any failure comes back as an Answer with `error`. Cancellation from outside re-raises."""
    started = time.perf_counter()
    label = judge_label(judge)
    if isinstance(judge, Unbuilt):
        return _unbuilt(label, lens, judge.error)
    try:
        judge = build_judge(judge)
        reason = judge.missing()
    except Exception as exc:
        return _unbuilt(label, lens, exc)
    if reason:
        # A failure, not an abstention: a closed policy must not pass on a missing key.
        return Answer(answerer=judge.display_name, error=f"{NOT_SET_UP}: {reason}")

    def failed(error: str) -> Answer:
        return Answer(
            answerer=judge.display_name,
            error=error,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    try:
        with settled():
            answer = await asyncio.wait_for(judge.answer(lens, context), timeout=judge.timeout)
    except TimeoutError:
        return failed("timeout")
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        logger.warning("Judge %s cancelled itself on lens %s", judge.display_name, lens.name)
        return failed("CancelledError")
    except Exception as exc:
        if judge.external:
            logger.warning(
                "Judge %s failed on lens %s: %s", judge.display_name, lens.name, type(exc).__name__
            )
            return failed(unavailable(exc))
        logger.warning("Judge %s failed on lens %s", judge.display_name, lens.name, exc_info=exc)
        return failed(type(exc).__name__)
    if answer is None:
        return None
    if not isinstance(answer, Answer):
        logger.warning(
            "Judge %s answered lens %s with a %s, not an Answer",
            judge.display_name,
            lens.name,
            type(answer).__name__,
        )
        return failed(f"not an answer: {type(answer).__name__}")
    if answer.value is not None and not answer.error:
        try:
            answer.value = lens.answer.parse(answer.value)
        except Exception as exc:
            answer = answer.model_copy(
                update={"value": None, "error": f"unparsable: {type(exc).__name__}"}
            )
    elif answer.value is None and not answer.error:
        answer = answer.model_copy(update={"error": NO_VERDICT})
    answer.answerer = answer.answerer or judge.display_name
    if answer.latency_ms is None:
        answer.latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return answer


def _unbuilt(label: str, lens: Lens, exc: Exception) -> Answer:
    logger.warning("Judge %s for lens %s does not build: %s", label, lens.name, exc)
    return Answer(answerer=label, error=type(exc).__name__)


@dataclass(frozen=True)
class Maybe:
    """A judge alias asked only when JUDGES defines it."""

    alias: str


def judge_label(spec: Any) -> str:
    """How records and consoles name a judge spec: its display name, "alias?" for
    `Judge.maybe(alias)`, "check" for a function, or the judge name itself.
    """
    if isinstance(spec, Judge):
        return spec.display_name
    if isinstance(spec, Unbuilt):
        return spec.label
    if isinstance(spec, Maybe):
        return f"{spec.alias}?"
    if is_function_judge(spec):
        return FunctionJudge.name
    return str(spec)


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[... {} characters left out ...]\n"
    keep = max(limit - len(marker.format(len(text))), 0)
    head, tail = keep - keep // 2, keep // 2
    return text[:head] + marker.format(len(text) - keep) + text[len(text) - tail :]


def masked_clip(text: str, limit: int, *, personal: bool = False) -> str:
    """`text` with its secrets masked, and its personal data too when `personal`, then clipped."""
    if personal:
        from django_ai_sdk.oversight.content import build_masker

        return clip(build_masker()(text or ""), limit)
    from django_ai_sdk.oversight.patterns import mask_secrets

    return clip(mask_secrets(text or ""), limit)


def too_long(
    lens: Lens, context: TurnContext, *, input_chars: int, output_chars: int, tool_chars: int
) -> bool:
    from django_ai_sdk.oversight.patterns import mask_secrets

    judged: list[tuple[str, int]] = []
    if lens.subject in {Subject.QUESTION, Subject.EXCHANGE}:
        judged.append((context.input, input_chars))
    if lens.subject in {Subject.ANSWER, Subject.EXCHANGE} or lens.asks_per_source:
        judged.append((context.output, output_chars))
    if lens.subject is Subject.TOOL_CALL and context.tool_call:
        arguments = json.dumps(context.tool_call.arguments, ensure_ascii=False, default=str)
        judged.append((arguments, tool_chars))
    return any(len(text) > limit and len(mask_secrets(text)) > limit for text, limit in judged)


def unit(value: Any, default: float) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


def per_loop[T](
    cache: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[str, T]],
    key: str,
    build: Callable[[], T],
) -> T:
    """What `build` makes, kept once per running event loop and rebuilt when `key` changes.

    An async client is bound to the loop that opened it, and background tasks under
    async_to_sync run on their own loop. A client holds its loop, so the weak key never
    lets go of a closed one: it is dropped here.
    """
    for ended in [loop for loop in cache if loop.is_closed()]:
        del cache[ended]
    loop = asyncio.get_running_loop()
    cached = cache.get(loop)
    if cached is None or cached[0] != key:
        cached = cache[loop] = (key, build())
    return cached[1]


def secret_setting(name: str) -> str:
    return str(os.environ.get(name) or resolve_setting(name, "") or "").strip()


def sampled(key: str, rate: float) -> bool:
    if rate >= 1:
        return True
    if rate <= 0:
        return False
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


class FunctionJudge(Judge):
    """A function `(text, context)`. It never abstains: False, or None on a flag
    lens, is no; True, a value or an Answer is the answer.
    """

    name = "check"

    def __init__(self, function: Callable[..., Any], *, timeout: float | None = None) -> None:
        super().__init__(timeout=timeout)
        self.function = function

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        text = context.text(lens.subject)
        if inspect.iscoroutinefunction(self.function):
            result = await self.function(text, context)
        else:
            result = await asyncio.to_thread(self.function, text, context)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, Answer):
            return result
        if result is None and lens.answer.kind == "flag":
            result = False
        return Answer(value=result)


class AllChecks(Judge):
    """Runs every check, so the record names all that said yes, as one answer."""

    name = "check"

    def __init__(
        self, checks: list[str | Callable[..., Any]], *, timeout: float | None = None
    ) -> None:
        super().__init__(timeout=timeout)
        self.checks = list(checks)

    def validate(self, lens: Lens) -> None:
        if not self.checks:
            raise ImproperlyConfigured(f"Lens {lens.name!r}: all_checks names no checks.")
        if lens.answer.kind != "flag":
            raise ImproperlyConfigured(
                f"Lens {lens.name!r}: all_checks answers a Flag, not {lens.answer.kind}."
            )

    async def answer(self, lens: Lens, context: TurnContext) -> Answer | None:
        found = False
        reasons: list[str] = []
        for check in self.checks:
            said = await FunctionJudge(check_function(check)).answer(lens, context)
            if said is not None and said.value:
                found = True
                if said.rationale:
                    reasons.append(said.rationale)
        return Answer(value=found, rationale="; ".join(reasons))


def check_function(check: str | Callable[..., Any]) -> Callable[..., Any]:
    if callable(check):
        return check
    found = registered_judges().get(check)
    if found is None or isinstance(found, Judge):
        raise ImproperlyConfigured(f"No function judge {check!r}; register it with register_judge.")
    return found


def judge_names(specs: list[Any]) -> list[str]:
    """The names a judges list asks the pool for, the checks of an all_checks included."""
    names: list[str] = []
    for spec in specs:
        if isinstance(spec, str):
            names.append(spec)
        elif isinstance(spec, AllChecks):
            names.extend(check for check in spec.checks if isinstance(check, str))
    return names


def is_function_judge(spec: Any) -> bool:
    return callable(spec) and not isinstance(spec, type | Judge)


def takes_text_and_context(function: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return True
    try:
        signature.bind(None, None)
    except TypeError:
        return False
    return True


_registered: dict[str, tuple[Judge | Callable[..., Any], float | None]] = {}


def register_judge(
    name: str, judge: Judge | Callable[..., Any] | None = None, *, timeout: float | None = None
) -> Any:
    """Name a Judge, or a function `(text, context)`, so a lens or JSON can name it.

    Pass the judge, or decorate a function. AI_SDK_OVERSIGHT['JUDGES'] fills the
    same pool with deployment config; a name in both is check E016.
    """

    def register(found: Any) -> Any:
        if not (isinstance(found, Judge) or is_function_judge(found)):
            raise ImproperlyConfigured(
                f"register_judge({name!r}): {found!r} is not a Judge or a function"
            )
        _registered[name] = (found, timeout)
        return found

    return register if judge is None else register(judge)


def registered_judges() -> dict[str, Judge | Callable[..., Any]]:
    return {name: found for name, (found, _) in _registered.items()}


def build_judge(spec: Judge | str | Callable[..., Any]) -> Judge:
    if isinstance(spec, Judge):
        return spec
    if isinstance(spec, str):
        return _build_named(spec)
    if is_function_judge(spec):
        return FunctionJudge(spec)
    raise ImproperlyConfigured(f"{spec!r} is not a judge, a function or a judge name")


def alias_table() -> dict[str, Any]:
    return dict(setting("JUDGES"))


def is_judge_defined(name: str) -> bool:
    return name in _registered or name in alias_table()


def _build_named(name: str) -> Judge:
    if name not in _registered:
        return build_judge_setting(name)
    found, timeout = _registered[name]
    if isinstance(found, Judge):
        judge = copy.copy(found)
        judge.name = name
    else:
        judge = FunctionJudge(found)
    if timeout is not None:
        judge.timeout = timeout
    return judge


def build_judge_setting(name: str) -> Judge:
    """The judge AI_SDK_OVERSIGHT['JUDGES'] configures under `name`, named after it."""
    aliases = alias_table()
    if name not in aliases:
        raise ImproperlyConfigured(
            f"No judge {name!r}; register it with register_judge or add it to "
            "AI_SDK_OVERSIGHT['JUDGES']"
        )
    config = aliases[name]
    if not isinstance(config, dict):
        raise ImproperlyConfigured(
            f"AI_SDK_OVERSIGHT['JUDGES'][{name!r}] is a {type(config).__name__}, not a dict; "
            "register a Judge instance with register_judge"
        )
    if not is_judge_config(config):
        raise ImproperlyConfigured(
            f"AI_SDK_OVERSIGHT['JUDGES'][{name!r}] is not {JUDGE_CONFIG_FORMS}"
        )
    judge = judge_from_config(config)
    if not config.get("name"):
        judge.name = name
    return judge


JUDGE_KINDS: dict[str, Callable[..., Judge]] = {
    "pattern": Judge.pattern,
    "llm": Judge.llm,
    "local": Judge.local,
    "typesafe": Judge.typesafe,
    "all_checks": Judge.all_checks,
}
JUDGE_CONFIG_FORMS = (
    f'{{"kind": ..., **kwargs}} with a kind of {", ".join(map(repr, JUDGE_KINDS))}, '
    'or {"class": "dotted.Path", **kwargs} for a Judge subclass of your own'
)


def is_judge_config(config: Any) -> bool:
    """A dict with exactly one of "kind" and "class"."""
    return isinstance(config, dict) and ("kind" in config) != ("class" in config)


def judge_from_dict(spec: Any) -> Judge | Maybe | str:
    """Read one judge of JSON or settings: a judge name, `{"maybe": name}`,
    `{"kind": constructor, **kwargs}`, or `{"class": "dotted.Path", **kwargs}`.
    """
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict) and "maybe" in spec:
        name = spec["maybe"]
        if set(spec) != {"maybe"} or not isinstance(name, str) or not name:
            raise ImproperlyConfigured(f'Judge {spec!r}: an optional judge is {{"maybe": "name"}}')
        return Maybe(name)
    if not is_judge_config(spec):
        raise ImproperlyConfigured(
            f'Judge {spec!r} is not a judge name, {{"maybe": "name"}}, or {JUDGE_CONFIG_FORMS}'
        )
    return judge_from_config(spec)


def judge_from_config(config: dict[str, Any]) -> Judge:
    """Build `{"kind": constructor, **kwargs}` or `{"class": "dotted.Path", **kwargs}`."""
    kwargs = dict(config)
    if "class" in kwargs:
        path = kwargs["class"]
        if not (isinstance(path, str) and "." in path):
            raise ImproperlyConfigured(
                f'Judge config {config!r}: "class" is a dotted path to a Judge subclass of your '
                f'own; build a built-in judge with {{"kind": ...}}, one of {", ".join(JUDGE_KINDS)}'
            )
        return build_configured(kwargs, Judge, "")
    kind = kwargs.pop("kind")
    if kind not in JUDGE_KINDS:
        raise ImproperlyConfigured(
            f"Judge config {config!r}: unknown kind {kind!r}; one of {', '.join(JUDGE_KINDS)}"
        )
    return JUDGE_KINDS[kind](**kwargs)
