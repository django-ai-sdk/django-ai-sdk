import re
from unittest.mock import patch

import pytest
from django.db import DatabaseError
from django_ai_sdk.memories.expressions import LineRegex, agrep, get_pattern
from django_ai_sdk.memories.models import Entry, Memory

REPORT = "# Incident INC-2024-05-001\nSpill at the loading dock.\nline 3"


@pytest.mark.django_db
@pytest.mark.asyncio
class TestLineRegex:
    async def _entries(self):
        memory = await Memory.objects.acreate(name="KB")
        await Entry.objects.acreate(memory=memory, name="incident.md", content=REPORT)
        await Entry.objects.acreate(memory=memory, name="other.md", content="nothing here")
        return Entry.objects.filter(memory=memory)

    async def test_only_rows_with_a_matching_line(self):
        entries = await self._entries()

        names = [e.name async for e in entries.filter(LineRegex("content", "inc-2024"))]
        case_sensitive = entries.filter(LineRegex("content", "inc-2024", ignore_case=False))

        assert names == ["incident.md"]
        assert not await case_sensitive.aexists()

    async def test_anchors_match_at_line_ends(self):
        entries = await self._entries()

        found = entries.filter(LineRegex("content", r"^Spill.*dock\.$"))

        assert [e.name async for e in found] == ["incident.md"]

    async def test_agrep_yields_each_matching_line_with_its_number(self):
        entries = await self._entries()

        hits = [(e.name, n, line) async for e, n, line in agrep(entries, get_pattern("dock|line"))]

        assert hits == [
            ("incident.md", 2, "Spill at the loading dock."),
            ("incident.md", 3, "line 3"),
        ]

    async def test_agrep_scans_in_python_when_the_database_rejects_the_regex(self):
        entries = await self._entries()

        with (
            patch("django_ai_sdk.memories.expressions.has_linear_regex", return_value=True),
            patch("django.db.backends.sqlite3._functions.re_search", side_effect=re.error("bad")),
        ):
            hits = [(e.name, n) async for e, n, _ in agrep(entries, get_pattern("dock"))]

        assert hits == [("incident.md", 2)]

    async def test_agrep_raises_a_database_error_unrelated_to_the_regex(self):
        entries = await self._entries()

        with (
            patch("django_ai_sdk.memories.expressions.has_linear_regex", return_value=True),
            patch.object(LineRegex, "as_sqlite", return_value=("no_such_column REGEXP %s", ["x"])),
            patch.object(LineRegex, "as_postgresql", return_value=("no_such_column ~ %s", ["x"])),
            pytest.raises(DatabaseError, match="no_such_column"),
        ):
            [hit async for hit in agrep(entries, get_pattern("dock"))]

    async def test_agrep_matches_a_backtracking_pattern_in_linear_time(self):
        memory = await Memory.objects.acreate(name="KB")
        evil = "a" * 36 + "!"
        await Entry.objects.acreate(memory=memory, name="hit.md", content=f"a\n{evil}")
        await Entry.objects.acreate(memory=memory, name="miss.md", content=evil)
        entries = Entry.objects.filter(memory=memory)

        hits = [(e.name, n) async for e, n, _ in agrep(entries, get_pattern("(a+)+$"))]

        assert hits == [("hit.md", 1)]


def test_an_invalid_regex_is_literal_text():
    assert get_pattern("INC-2024(").search("see INC-2024( here")
    assert get_pattern("a.c").search("abc")


def test_a_pattern_re2_rejects_is_literal_text():
    assert get_pattern("dock(?=s)").search("see dock(?=s) here")
    assert not get_pattern("dock(?=s)").search("docks")


def test_case_sensitivity():
    assert get_pattern("dock").search("DOCK")
    assert not get_pattern("dock", ignore_case=False).search("DOCK")
