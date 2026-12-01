from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from django_ai_sdk.logger import get_logger
from django_ai_sdk.oversight.judges.base import TOO_LONG, UNAVAILABLE, modules_installed
from django_ai_sdk.oversight.judges.classifier import Classifier, ranked_rationale, yes_answer
from django_ai_sdk.oversight.lenses import Choice, Flag, Score
from django_ai_sdk.oversight.patterns import MASK_PLACEHOLDER
from django_ai_sdk.oversight.types import Answer, Subject

if TYPE_CHECKING:
    from django_ai_sdk.oversight.lenses import Lens

logger = get_logger(__name__)

ENGLISH = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
MULTILINGUAL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
QUANTIZED = "onnx/model_quantized.onnx"
MAX_TOKENS = 512
SCORE_CONFIDENCE = 0.6
LOAD_RETRY_SECONDS = 60.0


@dataclass(frozen=True)
class LocalQuestion:
    """How the model answers a lens: by its own `positive` label ("fixed"), or by how far
    the text entails each of `statements`.
    """

    kind: Literal["fixed", "flag", "choice", "score"]
    reads: Subject
    statements: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)


class LocalClassifier(Classifier):
    """Until the model is loaded it answers unavailable and loads in the background."""

    external: ClassVar[str] = ""
    timeout = 10.0
    name = "local"
    TEXT_CHARS: ClassVar[int] = 1_600

    def __init__(
        self,
        model: str = ENGLISH,
        *,
        file: str = QUANTIZED,
        positive: str = "",
        name: str = "",
        timeout: float | None = None,
        text_chars: int | None = None,
    ) -> None:
        super().__init__(name=name, timeout=timeout, text_chars=text_chars)
        self.model = model
        self.file = file
        self.positive = positive

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "model": self.model,
            "file": self.file,
            "positive": self.positive,
        }

    def missing(self) -> str:
        if not modules_installed("onnxruntime", "tokenizers", "huggingface_hub"):
            return "needs django-ai-sdk[local] (onnxruntime, tokenizers, huggingface-hub)"
        runner = loaded_runner(self.model, self.file)
        wanted = self.positive.lower() or "entailment"
        if runner is not None and wanted not in runner.labels:
            hint = "" if self.positive else ": a fixed classifier needs positive="
            return f"{self.model} has no label {wanted!r} ({', '.join(runner.labels)}){hint}"
        return ""

    async def answer(self, lens: Lens, context: Any) -> Answer | None:
        if self.question(lens) is None or not context.text(lens.subject).strip():
            return None
        if loaded_runner(self.model, self.file) is None:
            return Answer(error=f"{UNAVAILABLE}: {load_in_background(self.model, self.file)}")
        return await super().answer(lens, context)

    async def per_source(self, lens: Lens, context: Any) -> Answer | None:
        return None

    def question(self, lens: Lens) -> LocalQuestion | None:
        if lens.subject not in {Subject.QUESTION, Subject.ANSWER} or lens.needs_grounding:
            return None
        reads = lens.subject
        answer = lens.answer
        if self.positive:
            return LocalQuestion("fixed", reads) if isinstance(answer, Flag) else None
        if isinstance(answer, Flag):
            statement = answer.yes if answer.yes not in {"", Flag().yes} else lens.question
            return LocalQuestion("flag", reads, [statement])
        if isinstance(answer, Choice):
            statements = [
                self.about(answer.criteria.get(label) or label) for label in answer.labels
            ]
            return LocalQuestion("choice", reads, statements, list(answer.labels))
        if isinstance(answer, Score):
            return LocalQuestion("score", reads, [answer.high])
        return None

    def text(self, text: str, limit: int) -> str:
        # "[SLACK_TOKEN]" becomes "(slack token)": a small model reads bracketed capitals as markup.
        return MASK_PLACEHOLDER.sub(
            lambda m: f"({m.group(1).lower().replace('_', ' ')})", super().text(text, limit)
        )

    def about(self, criterion: str) -> str:
        text = criterion.strip().rstrip(".")
        if text.lower().startswith("this text"):
            return f"{text}."
        return f"This text is about {text[:1].lower() + text[1:]}."

    async def classify(
        self,
        state: dict[str, Any],
        questions: dict[str, LocalQuestion],
        *,
        timeout: float | None = None,
    ) -> dict[str, Answer]:
        texts = {
            Subject.QUESTION: state.get("user_message", ""),
            Subject.ANSWER: state.get("assistant_reply", ""),
        }
        return await asyncio.to_thread(self._classify_texts, texts, questions)

    def _classify_texts(
        self, texts: dict[Subject, str], questions: dict[str, LocalQuestion]
    ) -> dict[str, Answer]:
        runner = loaded_runner(self.model, self.file)
        if runner is None:
            return {}
        answers: dict[str, Answer] = {}
        for name, question in questions.items():
            text = texts[question.reads]
            try:
                if question.kind == "fixed":
                    [probabilities] = runner.run([(text, None)])
                    yes = probabilities[runner.label_index(self.positive)]
                    answers[name] = yes_answer(yes, self.model, f"{self.positive} {yes:.2f}")
                    continue
                entailed = runner.entailment([(text, s) for s in question.statements])
            except TooLongError:
                answers[name] = Answer(error=TOO_LONG)
                continue
            if question.kind == "flag":
                answers[name] = yes_answer(entailed[0], self.model, f"entails {entailed[0]:.2f}")
            elif question.kind == "score":
                answers[name] = Answer(
                    value=entailed[0], confidence=SCORE_CONFIDENCE, model=self.model
                )
            else:
                total = sum(entailed) or 1.0
                shares = [e / total for e in entailed]
                best = max(range(len(shares)), key=shares.__getitem__)
                answers[name] = Answer(
                    value=question.labels[best],
                    confidence=shares[best],
                    model=self.model,
                    rationale=ranked_rationale(zip(question.labels, shares, strict=True)),
                )
        return answers


class TooLongError(Exception):
    pass


class ModelRunner:
    def __init__(self, model: str, file: str) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        folder = file.rsplit("/", 1)[0] + "/" if "/" in file else ""
        self.session = onnxruntime.InferenceSession(
            hf_hub_download(model, file), providers=["CPUExecutionProvider"]
        )
        try:
            tokenizer_file = hf_hub_download(model, "tokenizer.json")
        except Exception:
            tokenizer_file = hf_hub_download(model, f"{folder}tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        with open(hf_hub_download(model, "config.json"), encoding="utf-8") as f:
            id2label = json.load(f).get("id2label") or {}
        self.labels = [str(id2label[k]).lower() for k in sorted(id2label, key=int)]
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.lock = threading.Lock()

    def label_index(self, label: str) -> int:
        return self.labels.index(label.lower())

    def run(self, pairs: list[tuple[str, str | None]]) -> list[list[float]]:
        import numpy as np

        if all(statement is None for _, statement in pairs):
            encoded = self.tokenizer.encode_batch([text for text, _ in pairs])
        else:
            encoded = self.tokenizer.encode_batch([(text, s or "") for text, s in pairs])
        if any(e.overflowing for e in encoded):
            raise TooLongError
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        with self.lock:
            [logits] = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})
        logits = np.asarray(logits, dtype=np.float64)
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).tolist()

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        index = self.label_index("entailment")
        against = next((i for i, label in enumerate(self.labels) if "contradiction" in label), None)
        if against is None:
            against = next(i for i, label in enumerate(self.labels) if i != index)
        scores = []
        for row in self.run(list(pairs)):
            yes, no = row[index], row[against]
            scores.append(yes / (yes + no) if yes + no else 0.5)
        return scores


_runners: dict[tuple[str, str], ModelRunner] = {}
_load_errors: dict[tuple[str, str], tuple[str, float]] = {}
_loading: set[tuple[str, str]] = set()
_load_lock = threading.Lock()
_state_lock = threading.Lock()


def loaded_runner(model: str, file: str) -> ModelRunner | None:
    return _runners.get((model, file))


def load_local_classifier(model: str = ENGLISH, file: str = QUANTIZED) -> None:
    key = (model, file)
    with _load_lock:
        if key in _runners:
            return
        try:
            runner = ModelRunner(model, file)
        except Exception as exc:
            with _state_lock:
                _load_errors[key] = (type(exc).__name__, time.monotonic())
            raise
        _runners[key] = runner
        with _state_lock:
            _load_errors.pop(key, None)


def load_in_background(model: str, file: str) -> str:
    key = (model, file)
    with _state_lock:
        failed = _load_errors.get(key)
        if failed and time.monotonic() - failed[1] < LOAD_RETRY_SECONDS:
            return f"does not load: {failed[0]}"
        if key in _loading:
            return "loading"
        _loading.add(key)

    def run() -> None:
        try:
            load_local_classifier(model, file)
        except Exception as exc:
            logger.opt(exception=exc).warning("Local model {} does not load", model)
        finally:
            with _state_lock:
                _loading.discard(key)

    threading.Thread(target=run, name=f"oversight-load-{model}", daemon=True).start()
    return "loading"
