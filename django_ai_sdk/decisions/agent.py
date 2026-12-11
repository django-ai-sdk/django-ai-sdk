from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from haystack import Pipeline, SuperComponent
from haystack.core.component import Component

from django_ai_sdk.decisions.router import openai_decisions_router

if TYPE_CHECKING:
    from haystack.components.routers import OpenAIDecisionsTextRouter

ROUTER = "router"
LOW_CONFIDENCE = "low_confidence"
REFUSED = "refused"


@dataclass(frozen=True)
class Decision:
    """One label the model can pick, and the component or pipeline that handles it.

    `handler` is a component, a Pipeline, or a callable that builds one (a class or a partial).
    """

    label: str
    description: str = ""
    handler: Any = None
    input: str = ""


@dataclass(frozen=True)
class DecisionResult:
    """The picked label (or low_confidence/refused) and what its handler returned."""

    decision: str
    text: str
    outputs: dict[str, Any] = field(default_factory=dict)


def build_handler(handler: Any) -> Any:
    if isinstance(handler, type) or not isinstance(handler, Component | Pipeline):
        handler = handler()
    return SuperComponent(handler) if isinstance(handler, Pipeline) else handler


def read_result(text: str, result: dict[str, Any]) -> DecisionResult:
    decision = next(iter(result[ROUTER]))
    return DecisionResult(decision=decision, text=text, outputs=result.get(decision, {}))


class DecisionAgent:
    """Routes a text to one of `decisions` and runs that decision's handler in one Pipeline.

    Declare the attributes on a subclass, or pass them to the constructor.
    """

    decisions: tuple[Decision, ...] = ()
    instructions: str = "Which category does this text belong to?"
    model: str | None = None
    min_confidence: float | None = None
    low_confidence: Any = None
    refused: Any = None
    router_kwargs: dict[str, Any] = {}

    def __init__(
        self,
        decisions: list[Decision] | tuple[Decision, ...] | None = None,
        *,
        instructions: str | None = None,
        model: str | None = None,
        min_confidence: float | None = None,
        low_confidence: Any = None,
        refused: Any = None,
        **router_kwargs: Any,
    ) -> None:
        self.decisions = tuple(decisions if decisions is not None else self.decisions)
        self.instructions = instructions or self.instructions
        self.model = model or self.model
        self.min_confidence = min_confidence if min_confidence is not None else self.min_confidence
        self.low_confidence = low_confidence or type(self).low_confidence
        self.refused = refused or type(self).refused
        self.router_kwargs = {**self.router_kwargs, **router_kwargs}
        if self.low_confidence is not None and self.min_confidence is None:
            raise ValueError("A low_confidence handler needs min_confidence.")

    def get_routes(self) -> list[Decision]:
        """The decisions plus the low_confidence and refused fallbacks that have a handler."""
        fallbacks = [
            Decision(LOW_CONFIDENCE, handler=self.low_confidence),
            Decision(REFUSED, handler=self.refused),
        ]
        return [route for route in [*self.decisions, *fallbacks] if route.handler is not None]

    def build_router(self) -> OpenAIDecisionsTextRouter:
        return openai_decisions_router(
            {decision.label: decision.description or None for decision in self.decisions},
            instructions=self.instructions,
            model=self.model,
            min_confidence=self.min_confidence,
            **self.router_kwargs,
        )

    def build_pipeline(self) -> Pipeline:
        pipeline = Pipeline()
        pipeline.add_component(ROUTER, self.build_router())
        for route in self.get_routes():
            pipeline.add_component(route.label, build_handler(route.handler))
            receiver = f"{route.label}.{route.input}" if route.input else route.label
            pipeline.connect(f"{ROUTER}.{route.label}", receiver)
        return pipeline

    @cached_property
    def pipeline(self) -> Pipeline:
        return self.build_pipeline()

    def run(self, text: str) -> DecisionResult:
        result = self.pipeline.run({ROUTER: {"text": text}}, include_outputs_from={ROUTER})
        return read_result(text, result)

    async def run_async(self, text: str) -> DecisionResult:
        result = await self.pipeline.run_async(
            {ROUTER: {"text": text}}, include_outputs_from={ROUTER}
        )
        return read_result(text, result)
