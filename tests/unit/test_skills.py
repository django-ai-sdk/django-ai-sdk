from __future__ import annotations

import base64

import pytest
from haystack.dataclasses import ImageContent
from haystack.tools import SkillToolset

from django_ai_sdk.skills import AgentSkillStore, Skill, SkillPack
from django_ai_sdk.skills import stores as stores_module


def a_skill(name: str = "release-notes", **fields) -> Skill:
    return Skill(
        name=name,
        description=fields.pop("description", f"Use for {name}."),
        instructions=fields.pop("instructions", f"How to do {name}."),
        **fields,
    )


def write_skill(root, name: str, description: str, body: str, files: dict | None = None) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n")
    for path, content in (files or {}).items():
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)


class TestSkill:
    @pytest.mark.parametrize("name", ["Release", "release_notes", "-x", "x-", "", "a" * 65])
    def test_a_name_outside_the_format_is_refused(self, name):
        with pytest.raises(ValueError, match="lowercase"):
            a_skill(name)

    def test_a_skill_needs_a_description(self):
        with pytest.raises(ValueError, match="description"):
            a_skill(description="  ")

    def test_from_markdown_reads_the_frontmatter_and_the_body(self):
        text = "---\nname: pdf-forms\ndescription: Fill PDF forms.\n---\n\n# Filling forms\n"

        skill = Skill.from_markdown(text)

        assert (skill.name, skill.description) == ("pdf-forms", "Fill PDF forms.")
        assert skill.instructions == "# Filling forms"

    def test_keyword_arguments_fill_a_skill_md_without_frontmatter(self):
        skill = Skill.from_markdown("# Steps", name="steps", description="Use for steps.")

        assert (skill.name, skill.instructions) == ("steps", "# Steps")

    @pytest.mark.parametrize(
        "text", ["---\nname: x\n", "---\n- a list\n---\nbody", "---\nname: [x\n---\nbody"]
    )
    def test_an_unclosed_or_malformed_frontmatter_is_refused(self, text):
        with pytest.raises(ValueError, match="frontmatter"):
            Skill.from_markdown(text)


class TestAgentSkillStore:
    def test_skills_are_listed_in_order_and_the_first_of_a_name_wins(self):
        store = AgentSkillStore(
            [a_skill("b", description="first b"), a_skill("a"), a_skill("b", description="second b")]
        )

        catalog = store.list_skills()

        assert list(catalog) == ["b", "a"]
        assert catalog["b"].description == "first b"

    def test_a_code_skill_loads_its_instructions_and_lists_its_files(self):
        store = AgentSkillStore([a_skill(files={"ref/b.md": "B", "a.md": "A"})])

        assert store.load_skill("release-notes") == ("How to do release-notes.", ["a.md", "ref/b.md"])
        assert store.read_skill_file("release-notes", "ref/b.md") == "B"

    def test_a_missing_file_names_the_readable_ones(self):
        store = AgentSkillStore([a_skill(files={"a.md": "A"})])

        with pytest.raises(FileNotFoundError, match="Readable files: a.md"):
            store.read_skill_file("release-notes", "nope.md")

    def test_an_unknown_skill_names_the_known_ones(self):
        with pytest.raises(KeyError, match="Available skills: release-notes"):
            AgentSkillStore([a_skill()]).load_skill("nope")

    def test_the_catalog_shows_the_first_fifty_but_every_skill_still_loads(self, monkeypatch):
        monkeypatch.setattr(stores_module, "MAX_CATALOG_SKILLS", 2)
        store = AgentSkillStore([a_skill("a"), a_skill("b"), a_skill("c")])

        assert list(store.list_skills()) == ["a", "b"]
        assert store.load_skill("c")[0] == "How to do c."

    def test_a_file_over_the_cap_is_refused(self, monkeypatch):
        monkeypatch.setattr(stores_module, "MAX_SKILL_FILE_BYTES", 3)
        store = AgentSkillStore([a_skill(files={"big.md": "four"})])

        with pytest.raises(ValueError, match="over"):
            store.read_skill_file("release-notes", "big.md")

    def test_the_size_of_base64_content_is_measured_without_decoding(self):
        image = ImageContent(base64_image=base64.b64encode(b"12345").decode(), validation=False)

        assert stores_module.get_content_size(image) == 5

    def test_a_store_skill_outside_the_limits_is_left_out(self, tmp_path):
        write_skill(tmp_path, "Bad_Name", "Broken.", "Body.")
        write_skill(tmp_path, "pdf-forms", "Fill PDF forms.", "Body.")
        store = AgentSkillStore(SkillPack.from_folder(tmp_path, name="docs").skills)

        assert list(store.list_skills()) == ["pdf-forms"]

    def test_folder_skills_are_read_through_haystacks_store(self, tmp_path):
        write_skill(tmp_path, "pdf-forms", "Fill PDF forms.", "Read ref.md.", {"ref.md": "fields"})
        pack = SkillPack.from_folder(tmp_path, name="docs")
        store = AgentSkillStore([*pack.skills, a_skill()])

        assert list(store.list_skills()) == ["pdf-forms", "release-notes"]
        assert store.load_skill("pdf-forms") == ("Read ref.md.\n", ["ref.md"])
        assert store.read_skill_file("pdf-forms", "ref.md") == "fields"
        with pytest.raises(PermissionError):
            store.read_skill_file("pdf-forms", "../../etc/passwd")

    def test_to_dict_names_the_skills_and_from_dict_refuses(self):
        store = AgentSkillStore([a_skill()])

        assert store.to_dict()["init_parameters"] == {"skills": ["release-notes"]}
        with pytest.raises(NotImplementedError):
            AgentSkillStore.from_dict(store.to_dict())


class TestWithHaystacksToolset:
    def test_the_toolset_lists_the_catalog_and_loads_a_skill(self):
        toolset = SkillToolset(AgentSkillStore([a_skill(files={"a.md": "A"})]))
        toolset.warm_up()
        tools = {tool.name: tool for tool in toolset}

        assert set(tools) == {"load_skill", "read_skill_file"}
        assert "- release-notes: Use for release-notes." in tools["load_skill"].description
        loaded = tools["load_skill"].invoke(name="release-notes")
        assert "How to do release-notes." in str(loaded) and "a.md" in str(loaded)


class TestSkillsApp:
    def test_the_app_is_installed_under_its_own_label(self):
        from django.apps import apps

        from django_ai_sdk.skills.conf import is_installed

        assert is_installed()
        assert apps.get_app_config("django_ai_sdk_skills").name == "django_ai_sdk.skills"
