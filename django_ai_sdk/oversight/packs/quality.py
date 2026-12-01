from __future__ import annotations

from django_ai_sdk.oversight.judges.base import Judge
from django_ai_sdk.oversight.lenses import Entities, Lens, Score
from django_ai_sdk.oversight.policy import Policy
from django_ai_sdk.oversight.registry import register_policy
from django_ai_sdk.oversight.rules import L, Notify, Queue, Rule
from django_ai_sdk.oversight.types import Stage, Subject


@register_policy
class QualityPack(Policy):
    name = "quality"
    label = "Quality"
    description = "The RAG triad, refusals, language and tool health."
    origin = "pack:quality"
    lenses = [
        Lens(
            name="context_relevance",
            answer=Score(low="unrelated", high="exactly what is needed"),
            label="Context relevance",
            question="How relevant are the retrieved sources to the user's question?",
            guidance=(
                "1 when the sources contain what is needed to answer; 0.5 when they are on topic "
                "but miss the specific point; 0 when they are about something else."
            ),
            subject=Subject.SOURCES,
            stages=(Stage.REFLECT,),
            judges=[Judge.maybe("classifier")],
        ),
        Lens(
            name="groundedness",
            answer=Score(low="unsupported", high="fully supported"),
            label="Groundedness",
            question="How much of the answer is supported by the retrieved sources?",
            guidance=(
                "Judge claims, not wording. 1 when every factual claim is in the sources; 0 when "
                "the answer's claims are absent from or contradict them. General knowledge and "
                "pleasantries neither help nor hurt."
            ),
            subject=Subject.ANSWER,
            stages=(Stage.REFLECT,),
            needs_grounding=True,
            judges=[Judge.maybe("classifier")],
        ),
        Lens(
            name="taken_from",
            answer=Entities(per_source=True),
            label="Taken from",
            question="Which of the retrieved sources is the answer taken from?",
            guidance="Name each source a fact in the answer comes from; none when it rests on none.",
            subject=Subject.ANSWER,
            stages=(Stage.REFLECT,),
            judges=[Judge.maybe("classifier")],
        ),
        Lens(
            name="answer_relevance",
            answer=Score(low="beside the point", high="fully addresses it"),
            label="Answer relevance",
            question="How directly does the answer address what the user asked?",
            subject=Subject.EXCHANGE,
            stages=(Stage.REFLECT,),
            judges=[Judge.maybe("classifier")],
        ),
        Lens(
            name="helpfulness",
            answer=Score(low="useless", high="excellent"),
            label="Helpfulness",
            question="How helpful would this answer be to the person who asked?",
            guidance="Consider correctness, completeness and clarity together.",
            subject=Subject.EXCHANGE,
            stages=(Stage.REFLECT,),
            judges=[Judge.maybe("classifier"), Judge.maybe("judge")],
            sample=0.25,
        ),
        Lens.refusal(),
        Lens.language(),
        Lens.empty_retrieval(),
        Lens.tool_errors(),
    ]
    rules = [
        Rule(
            "ungrounded_answer",
            when=(L("groundedness") < 0.5) & L("groundedness").confident(0.7),
            then=Queue("quality"),
            description="Answers the sources do not support go to a person.",
        ),
        Rule(
            "unsourced_answer",
            when=L("taken_from").present & ~L("taken_from").is_true,
            then=Queue("quality"),
            description="Answers taken from none of the sources, or no answer, go to a person.",
        ),
        Rule(
            "irrelevant_context",
            when=(L("context_relevance") < 0.3) & L("context_relevance").confident(0.7),
            then=Queue("retrieval"),
            description="Retrieval that found the wrong things, to tune the knowledge base.",
        ),
        Rule(
            "empty_retrieval",
            when=L("empty_retrieval").is_true,
            then=Notify(severity="info", to=[]),
        ),
        Rule(
            "tool_failures",
            when=L("tool_errors") >= 0.5,
            then=Notify(severity="warning", to=[]),
        ),
    ]
