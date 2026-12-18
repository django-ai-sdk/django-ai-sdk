from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import frontmatter
import yaml
from haystack.skill_stores.file_system import FileSystemSkillStore

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from haystack.dataclasses import FileContent, ImageContent
    from haystack.skill_stores.types import SkillStore

MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_INSTRUCTIONS_LENGTH = 40_000
MAX_FILES = 20
MAX_FILES_LENGTH = 500_000
MAX_PATH_LENGTH = 255

NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def check_skill(name: str, description: str, instructions: str = "") -> None:
    """Raises ValueError for a name, description or instructions out of the SKILL.md limits."""
    if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"Skill name {name!r} must be lowercase letters, digits and dashes, "
            f"at most {MAX_NAME_LENGTH} characters."
        )
    if not description.strip():
        raise ValueError(f"Skill {name!r} needs a description: when to use it.")
    if len(description) > MAX_DESCRIPTION_LENGTH:
        raise ValueError(
            f"Skill {name!r}: the description is over {MAX_DESCRIPTION_LENGTH} characters."
        )
    if len(instructions) > MAX_INSTRUCTIONS_LENGTH:
        raise ValueError(
            f"Skill {name!r}: the instructions are over {MAX_INSTRUCTIONS_LENGTH} characters."
        )


def check_skill_files(name: str, files: Any) -> None:
    """Raises ValueError unless files maps paths to texts, within MAX_FILES and MAX_FILES_LENGTH."""
    if not isinstance(files, dict) or not all(
        isinstance(path, str) and isinstance(text, str) for path, text in files.items()
    ):
        raise ValueError(f"Skill {name!r}: the files must map paths to texts.")
    if any(not path.strip() or len(path) > MAX_PATH_LENGTH for path in files):
        raise ValueError(f"Skill {name!r}: file paths must be 1 to {MAX_PATH_LENGTH} characters.")
    if len(files) > MAX_FILES:
        raise ValueError(f"Skill {name!r}: more than {MAX_FILES} files.")
    if sum(len(text) for text in files.values()) > MAX_FILES_LENGTH:
        raise ValueError(f"Skill {name!r}: the files are over {MAX_FILES_LENGTH} characters.")


@dataclass(frozen=True)
class Skill:
    """Instructions an agent loads when a task needs them, in the SKILL.md format.

    Only `name` and `description` are in the model's context up front; `instructions` and
    `files` are read when the skill is loaded.
    """

    name: str
    description: str
    instructions: str
    files: Mapping[str, str | ImageContent | FileContent] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_skill(self.name, self.description, self.instructions)

    @classmethod
    def from_markdown(cls, text: str, **extra: Any) -> Skill:
        """A skill from SKILL.md text; keyword arguments fill or override fields."""
        try:
            post = frontmatter.loads(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"The SKILL.md frontmatter is not valid YAML: {exc}") from exc
        if not post.metadata and text.lstrip().startswith("---"):
            raise ValueError(
                "The SKILL.md frontmatter must be a YAML mapping between two '---' lines."
            )
        fields: dict[str, Any] = {
            "name": post.metadata.get("name", ""),
            "description": post.metadata.get("description", ""),
            "instructions": post.content,
        }
        return cls(**{**fields, **extra})


@dataclass(frozen=True)
class SkillPack:
    """Skills that belong together, added to an agent at once. Holds skills, never tools."""

    name: str
    description: str
    skills: Sequence[Skill | SkillStore]

    @classmethod
    def from_folder(cls, path: str | Path, *, name: str, description: str = "") -> SkillPack:
        """Every `<path>/<skill>/SKILL.md`, read by Haystack's FileSystemSkillStore."""
        return cls(name=name, description=description, skills=[FileSystemSkillStore(path)])


def unpack_skills(items: Sequence[Skill | SkillPack | SkillStore]) -> list[Skill | SkillStore]:
    skills: list[Skill | SkillStore] = []
    for item in items:
        skills.extend(item.skills if isinstance(item, SkillPack) else [item])
    return skills


__all__ = [
    "MAX_DESCRIPTION_LENGTH",
    "MAX_INSTRUCTIONS_LENGTH",
    "MAX_NAME_LENGTH",
    "Skill",
    "SkillPack",
    "check_skill",
    "check_skill_files",
    "unpack_skills",
]
