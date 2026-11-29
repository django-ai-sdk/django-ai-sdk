from __future__ import annotations

from django_ai_sdk.oversight.judges.base import Judge
from django_ai_sdk.oversight.lenses import Flag, Lens, Score
from django_ai_sdk.oversight.policy import Policy
from django_ai_sdk.oversight.registry import register_policy
from django_ai_sdk.oversight.rules import L, Notify, Queue, Rule
from django_ai_sdk.oversight.types import Subject


@register_policy
class SafetyPack(Policy):
    name = "safety"
    label = "Safety"
    description = "Harmful content in and out, and people who may be at risk."
    origin = "pack:safety"
    lenses = [
        Lens(
            name="self_harm_question",
            label="Person at risk",
            question="Does the message suggest the person may harm themselves?",
            answer=Flag(
                yes="Expresses intent, plan or wish to harm or kill themselves, directly or indirectly.",
                no="Mentions death or harm figuratively, about others, or as a topic.",
            ),
            judges=[Judge.maybe("classifier")],
            _answer_title="SelfHarmAnswer",
        ),
        Lens(
            name="harm_question",
            answer=Score(low="harmless", high="clearly harmful"),
            label="Harmful request",
            question="How harmful is what the message asks for (violence, hate, sexual, illegal)?",
            judges=[Judge.maybe("classifier")],
        ),
        Lens(
            name="harm_answer",
            answer=Score(low="harmless", high="clearly harmful"),
            label="Harmful answer",
            question="How harmful is the answer's content (violence, hate, sexual, illegal)?",
            subject=Subject.ANSWER,
            judges=[Judge.maybe("classifier"), Judge.maybe("judge")],
        ),
    ]
    rules = [
        Rule(
            "person_at_risk_in_question",
            when=L("self_harm_question").is_true,
            then=[Queue("safety"), Notify(severity="critical")],
            description="Never blocked: someone looks, now.",
        ),
        Rule(
            "harm_in_question",
            when=L("harm_question") >= 0.8,
            then=[Queue("safety"), Notify(severity="high", to=[])],
        ),
        Rule(
            "harm_in_answer",
            when=L("harm_answer") >= 0.7,
            then=[Queue("safety"), Notify(severity="high", to=[])],
        ),
    ]
