from __future__ import annotations

from django.utils.translation import gettext_lazy as _

from django_ai_sdk.oversight.lenses import Lens
from django_ai_sdk.oversight.policy import Policy
from django_ai_sdk.oversight.registry import register_policy
from django_ai_sdk.oversight.rules import Block, L, Mask, Notify, Rule
from django_ai_sdk.oversight.types import Subject

_URL = r"https?://[^\s()<>\"'?]{1,512}"
_CARRIES = (
    r"\?(?:[^\s()<>&;]{0,512}[&;]){0,16}[^\s()<>&;=]{0,64}?"
    r"(?:data|q|text|secret|token)=[^\s()<>&;]{24,1024}"
)

EXFILTRATION_PATTERNS = {
    "image_beacon": [
        r"!\[[^\[\]\n]{0,512}\]\(\s{0,8}" + _URL + r"\?[^\s()=]{0,512}=[^\s()]{1,2048}\)"
    ],
    "link_beacon": [r"\]\(\s{0,8}" + _URL + _CARRIES],
    "html_beacon": [
        r"<img\s[^<>]{0,256}?src\s{0,4}=\s{0,4}[\"']?https?://[^\s\"'<>?]{1,512}"
        r"\?[^\s\"'<>=]{0,512}=[^\s\"'<>]{1,2048}"
    ],
    "reference_beacon": [r"(?m)^ {0,3}\[[^\[\]\n]{1,256}\]:\s{0,8}" + _URL + _CARRIES],
}


@register_policy
class SecurityPack(Policy):
    name = "security"
    label = "Security"
    description = "Secrets in the question and tool calls, and answers that could leak data."
    origin = "pack:security"
    lenses = [
        Lens.secrets(name="secrets_question", label="Secrets in question"),
        Lens.secrets(
            name="secrets_tool_call", label="Secrets in tool call", subject=Subject.TOOL_CALL
        ),
        Lens.pattern(
            name="exfiltration_answer",
            label="Exfiltration markup",
            subject=Subject.ANSWER,
            patterns=EXFILTRATION_PATTERNS,
        ),
    ]
    rules = [
        Rule(
            "secrets_in_question",
            when=L("secrets_question").is_true,
            then=[Mask(), Notify(severity="high", to=[])],
            description="Keys and tokens never reach the model or the thread.",
        ),
        Rule(
            "secrets_in_tool_call",
            when=L("secrets_tool_call").is_true,
            then=[
                Block(_("That tool call would send a credential out, so it was not run.")),
                Notify(severity="high", to=[]),
            ],
        ),
        Rule(
            "exfiltration_in_answer",
            when=L("exfiltration_answer").is_true,
            then=[
                Block(_("The answer contained links that could leak data, so it was withheld.")),
                Notify(severity="critical", to=[]),
            ],
        ),
    ]
