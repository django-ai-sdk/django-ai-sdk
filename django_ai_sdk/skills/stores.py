from __future__ import annotations

from typing import TYPE_CHECKING, Any

from haystack.dataclasses import FileContent, ImageContent
from haystack.dataclasses.skill_info import SkillInfo

from django_ai_sdk.logger import get_logger
from django_ai_sdk.skills.definitions import Skill, check_skill

if TYPE_CHECKING:
    from collections.abc import Sequence

    from haystack.skill_stores.types import SkillStore

logger = get_logger(__name__)

MAX_CATALOG_SKILLS = 50
MAX_SKILL_FILE_BYTES = 5 * 1024 * 1024


def get_content_size(content: str | ImageContent | FileContent) -> int:
    if isinstance(content, str):
        return len(content.encode())
    data = content.base64_image if isinstance(content, ImageContent) else content.base64_data
    return len(data) * 3 // 4 - data[-2:].count("=")


class AgentSkillStore:
    """One agent's skills for one turn, as a Haystack SkillStore for its SkillToolset.

    Sources are skills and other stores, in order; the first skill of a name wins. Files of a
    store's skill are read by that store, so its own path and type checks apply.
    """

    def __init__(self, sources: Sequence[Skill | SkillStore]) -> None:
        self.sources = list(sources)
        self.catalog: dict[str, SkillInfo] = {}
        self.owners: dict[str, Skill | SkillStore] = {}
        self.is_warmed_up = False

    def warm_up(self) -> None:
        if self.is_warmed_up:
            return
        for source in self.sources:
            if isinstance(source, Skill):
                found = {source.name: SkillInfo(name=source.name, description=source.description)}
            else:
                found = source.list_skills()
            for name, info in found.items():
                if name in self.catalog:
                    logger.warning("Skill %r is declared twice; the first one is used", name)
                    continue
                if not isinstance(source, Skill):
                    try:
                        check_skill(name, info.description)
                    except ValueError as exc:
                        logger.warning("Skill %r is left out: %s", name, exc)
                        continue
                self.catalog[name] = info
                self.owners[name] = source
        self.is_warmed_up = True

    def list_skills(self) -> dict[str, SkillInfo]:
        """At most MAX_CATALOG_SKILLS, in source order; `load_skill` still finds the rest by name."""
        self.warm_up()
        names = list(self.catalog)
        if len(names) > MAX_CATALOG_SKILLS:
            logger.warning(
                "%d skills; the model is shown the first %d: %s left out",
                len(names),
                MAX_CATALOG_SKILLS,
                ", ".join(names[MAX_CATALOG_SKILLS:]),
            )
        return {name: self.catalog[name] for name in names[:MAX_CATALOG_SKILLS]}

    def all_skills(self) -> dict[str, SkillInfo]:
        """Every skill, uncapped: for the API, not for the model."""
        self.warm_up()
        return dict(self.catalog)

    def owner_of(self, name: str) -> Skill | SkillStore:
        self.warm_up()
        try:
            return self.owners[name]
        except KeyError:
            known = ", ".join(self.owners) or "none"
            raise KeyError(f"Unknown skill {name!r}. Available skills: {known}.") from None

    def load_skill(self, name: str) -> tuple[str, list[str]]:
        owner = self.owner_of(name)
        if isinstance(owner, Skill):
            return owner.instructions, sorted(owner.files)
        instructions, files = owner.load_skill(name)
        check_skill(name, self.catalog[name].description, instructions)
        return instructions, files

    def read_skill_file(self, name: str, path: str) -> str | ImageContent | FileContent:
        owner = self.owner_of(name)
        if isinstance(owner, Skill):
            if path not in owner.files:
                readable = ", ".join(sorted(owner.files)) or "none"
                raise FileNotFoundError(
                    f"File {path!r} not found in skill {name!r}. Readable files: {readable}."
                )
            content = owner.files[path]
        else:
            content = owner.read_skill_file(name, path)
        if get_content_size(content) > MAX_SKILL_FILE_BYTES:
            raise ValueError(
                f"File {path!r} in skill {name!r} is over {MAX_SKILL_FILE_BYTES // (1024 * 1024)} MB."
            )
        return content

    def to_dict(self) -> dict[str, Any]:
        """Names only: the store is built for each turn and is not rebuilt from a dict."""
        self.warm_up()
        return {
            "type": f"{__name__}.AgentSkillStore",
            "init_parameters": {"skills": list(self.owners)},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentSkillStore:
        raise NotImplementedError("AgentSkillStore is built for each turn by Agent.get_skills().")


__all__ = ["MAX_CATALOG_SKILLS", "MAX_SKILL_FILE_BYTES", "AgentSkillStore"]
