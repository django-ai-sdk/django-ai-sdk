"""A block made only by checks that could not run ends as an error, not as filtered content."""

from __future__ import annotations

import socket

import pytest

from django_ai_sdk.errors import ErrorCode
from django_ai_sdk.oversight import Block, Judge, L, Lens, Rule
from django_ai_sdk.oversight.guard.notices import unchecked_message
from django_ai_sdk.oversight.judges.base import ask_judge
from django_ai_sdk.oversight.types import Stage, Subject
from tests.oversight.helpers import (
    ENFORCE,
    INJECTION,
    Storage,
    broken,
    chat,
    fn_lens,
    gate_flag,
    log_lines,
    make_agent,
    oversight_parts,
    policy,
    start,
    text_of,
    turn_context,
)


def finish_reasons(parts):
    return [p["finishReason"] for p in parts if p["type"] == "finish"]


def error_codes(parts):
    return [p["data"]["code"] for p in parts if p["type"] == "data-error"]


def gate_policy(name: str, fn) -> str:
    rule = Rule("injection_in_question", when=L("g").is_true, then=Block("No."), mode=ENFORCE)
    return policy(name, [gate_flag(fn, name="g")], [rule])


def closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.django_db(transaction=True)
class TestAnUncheckedBlockEndsAsAnError:
    async def test_a_failed_judge_at_the_gate_ends_as_oversight_unavailable(self):
        name = gate_policy("unchecked-gate", broken)
        parts = await chat(make_agent(["never"], Storage(), policy=name), "hello")
        assert finish_reasons(parts) == ["error"]
        assert error_codes(parts) == [ErrorCode.OVERSIGHT_UNAVAILABLE]
        assert [p["errorText"] for p in parts if p["type"] == "error"] == [
            ErrorCode.OVERSIGHT_UNAVAILABLE
        ]
        assert text_of(parts) == unchecked_message()
        [notice] = oversight_parts(parts)
        assert (notice["outcome"], notice["unchecked"]) == ("blocked", True)
        assert notice["message"] == unchecked_message()

    async def test_a_real_match_still_ends_as_filtered_content(self):
        parts = await chat(make_agent(["never"], Storage()), INJECTION)
        assert finish_reasons(parts) == ["content-filter"]
        assert error_codes(parts) == []
        assert not any(p["type"] == "error" for p in parts)
        [notice] = oversight_parts(parts)
        assert "unchecked" not in notice

    async def test_a_failed_judge_at_finish_stores_the_error(self):
        lens = fn_lens(name="danger", subject=Subject.ANSWER, stages=[Stage.FINISH], fn=broken)
        rule = Rule("stop_danger", when=L("danger").is_true, then=Block("No."), mode=ENFORCE)
        name = policy("unchecked-finish", [lens], [rule])
        storage = Storage()
        parts = await chat(make_agent(["An answer."], storage, policy=name), "how?")
        assert finish_reasons(parts) == ["error"]
        assert error_codes(parts) == [ErrorCode.OVERSIGHT_UNAVAILABLE]
        [stored] = storage.stored
        assert (stored.finish_reason, stored.error_code) == ("error", "oversight_unavailable")
        assert stored.content == unchecked_message()
        [notice] = oversight_parts(parts)
        assert (notice["stage"], notice["unchecked"]) == ("finish", True)

    async def test_a_real_match_beside_a_failed_one_is_a_real_block(self):
        rules = [
            Rule("down", when=L("g").is_true, then=Block("Down."), mode=ENFORCE),
            Rule("seen", when=L("h").is_true, then=Block("Seen."), mode=ENFORCE),
        ]
        lenses = [gate_flag(broken, name="g"), gate_flag(lambda text, context: True, name="h")]
        guard = await start(policy("unchecked-beside-real", lenses, rules))
        result = await guard.gate()
        assert result.blocked and not result.unchecked
        assert result.message == "Seen."

    async def test_the_block_is_logged_with_what_the_lens_failed_on(self):
        name = gate_policy("unchecked-logged", broken)
        guard = await start(name)
        with log_lines("WARNING") as lines:
            await guard.gate()
        [line] = [line for line in lines if line.startswith("Oversight blocked")]
        assert line == (
            f"Oversight blocked turn {guard.id} on gate: policy unchecked-logged, "
            "rule injection_in_question could not be checked (g: check RuntimeError)"
        )


class TestAJudgeThatCannotConnect:
    def test_its_generator_does_not_retry(self):
        judge = Judge.llm(model="m", base_url="http://127.0.0.1:1/v1")
        assert judge.get_generator().max_retries == 0

    async def test_it_records_the_connection_error_not_a_timeout(self):
        judge = Judge.llm(
            model="m", base_url=f"http://127.0.0.1:{closed_port()}/v1", timeout=2.5, name="judge"
        )
        lens = Lens(name="j", stages=[Stage.GATE], judges=[judge])
        answer = await ask_judge(judge, lens, turn_context("hello"))
        assert answer.error == "unavailable: APIConnectionError (ConnectError)"
        assert answer.latency_ms < 2000
