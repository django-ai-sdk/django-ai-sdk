from __future__ import annotations

from typing import TYPE_CHECKING, Any

from asgiref.sync import sync_to_async
from django.db import IntegrityError, transaction
from django.utils.text import slugify

from django_ai_sdk.errors import ErrorCode, NotFound, UserError
from django_ai_sdk.logger import get_logger
from django_ai_sdk.permissions import Operation, PermissionDomain, PermissionsMixin, user_pk
from django_ai_sdk.skills.conf import SKILLS_APP, get_skill_registry, is_installed
from django_ai_sdk.skills.definitions import MAX_NAME_LENGTH, Skill, check_skill_files

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from django_ai_sdk.agents.models import AgentSettings
    from django_ai_sdk.skills.models import StoredSkill
    from django_ai_sdk.types import UserType

logger = get_logger(__name__)


async def aget_skill_keys(agent: AgentSettings) -> list[str]:
    """The AI_SDK_SKILLS keys this runtime agent picks; none without the skills app."""
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = (
        await AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).afirst()
    )
    return list(keys or [])


def get_skill_keys(agent: AgentSettings) -> list[str]:
    if not is_installed():
        return []
    from django_ai_sdk.skills.models import AgentSkills

    keys = AgentSkills.objects.filter(agent=agent).values_list("skill_keys", flat=True).first()
    return list(keys or [])


async def aget_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {
        agent_id: list(keys) async for agent_id, keys in rows.values_list("agent_id", "skill_keys")
    }


def get_skill_keys_by_agent(agent_ids: Iterable[Any]) -> dict[Any, list[str]]:
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import AgentSkills

    rows = AgentSkills.objects.filter(agent_id__in=list(agent_ids))
    return {agent_id: list(keys) for agent_id, keys in rows.values_list("agent_id", "skill_keys")}


async def aget_skill_catalog() -> dict[str, str]:
    """Return AI_SDK_SKILLS keys to their dotted path, then everyone's enabled stored skills to ""."""
    if not is_installed():
        return {}
    from django_ai_sdk.skills.models import StoredSkill

    catalog = get_skill_registry()
    stored = StoredSkill.objects.filter(owner__isnull=True, enabled=True)
    async for name in stored.values_list("name", flat=True):
        catalog.setdefault(name, "")
    return catalog


async def acheck_skill_keys(keys: Sequence[str]) -> None:
    """Raises UserError for keys without the skills app, in neither AI_SDK_SKILLS nor stored."""
    if not keys:
        return
    if not is_installed():
        raise UserError(f"Skills need {SKILLS_APP!r} in INSTALLED_APPS.")
    from django_ai_sdk.skills.models import StoredSkill

    skill_registry = get_skill_registry()
    missing = [key for key in keys if key not in skill_registry]
    stored = StoredSkill.objects.filter(owner__isnull=True, enabled=True, name__in=missing)
    found = {name async for name in stored.values_list("name", flat=True)} if missing else set()
    if unknown := [key for key in missing if key not in found]:
        raise UserError(
            f"Unknown skills: {', '.join(unknown)}. Pick keys from AI_SDK_SKILLS "
            "or the names of stored skills."
        )


async def aget_stored_skills(names: Sequence[str]) -> list[Skill]:
    """Everyone's enabled stored skills of these names, in that order."""
    if not names or not is_installed():
        return []
    from django_ai_sdk.skills.models import StoredSkill

    rows = StoredSkill.objects.filter(owner__isnull=True, enabled=True, name__in=list(names))
    found = {row.name: row async for row in rows}
    return _to_skills(found[name] for name in names if name in found)


async def aget_owned_skills(user: UserType) -> list[Skill]:
    """The enabled stored skills this user owns."""
    if (owner_id := user_pk(user)) is None or not is_installed():
        return []
    from django_ai_sdk.skills.models import StoredSkill

    rows = StoredSkill.objects.filter(owner_id=owner_id, enabled=True)
    return _to_skills([row async for row in rows])


def _to_skills(rows: Iterable[StoredSkill]) -> list[Skill]:
    """Return the rows as skills, leaving out and logging a row that is no longer a valid skill."""
    skills = []
    for row in rows:
        try:
            skills.append(row.to_skill())
        except ValueError:
            logger.warning(
                "Stored skill %s is not a valid skill; it is left out", row.pk, exc_info=True
            )
    return skills


async def aset_skill_keys(agent: AgentSettings, keys: Sequence[str]) -> None:
    """Stores the keys as they are: check them first with acheck_skill_keys."""
    if not is_installed():
        return
    from django_ai_sdk.skills.models import AgentSkills

    await AgentSkills.objects.aupdate_or_create(agent=agent, defaults={"skill_keys": list(keys)})


def _read_skill(
    markdown: str = "", files: Mapping[str, str] | None = None, **fields: str | None
) -> Skill:
    """A skill from SKILL.md text and typed fields, which win over it; a typed name is slugified."""
    typed: dict[str, Any] = {
        key: value if key == "instructions" else value.strip()
        for key, value in fields.items()
        if value and value.strip()
    }
    if name := typed.get("name"):
        typed["name"] = slugify(name).replace("_", "-")[:MAX_NAME_LENGTH].strip("-")
    try:
        skill = Skill.from_markdown(markdown, files=dict(files or {}), **typed)
        check_skill_files(skill.name, skill.files)
        return skill
    except ValueError as exc:
        raise UserError(str(exc)) from exc


def _replace_skill_key(old: str, new: str = "") -> None:
    """Rename a shared skill's key in the agents that pick it, or drop it without `new`."""
    from django_ai_sdk.skills.models import AgentSkills

    changed = []
    for picked in AgentSkills.objects.select_for_update():
        keys = [new if key == old else key for key in picked.skill_keys]
        keys = [key for key in keys if key]
        if keys != picked.skill_keys:
            picked.skill_keys = keys
            changed.append(picked)
    AgentSkills.objects.bulk_update(changed, ["skill_keys"])


def _save(row: StoredSkill, skill: Skill) -> StoredSkill:
    renamed_from = row.name if row.pk and row.owner_id is None and row.name != skill.name else ""
    new_name = not row.pk or row.name != skill.name
    row.name = skill.name
    row.description = skill.description
    row.instructions = skill.instructions
    row.files = dict(skill.files)
    taken = UserError(f"A skill named {row.name} already exists.", code=ErrorCode.CONFLICT)
    if row.owner_id is None and new_name and row.name in get_skill_registry():
        raise taken
    with transaction.atomic():
        try:
            with transaction.atomic():
                row.save()
        except IntegrityError as exc:
            raise taken from exc
        if renamed_from:
            # Agents pick a shared skill by name, so they follow it to its new one.
            _replace_skill_key(renamed_from, row.name)
    return row


def _delete(row: StoredSkill) -> None:
    with transaction.atomic():
        row.delete()
        if row.owner_id is None:
            _replace_skill_key(row.name)


class SkillService(PermissionsMixin):
    """Stored skills: everyone's, for whoever may manage them, and each user's own."""

    domain = PermissionDomain.SKILL

    @classmethod
    async def list_skills(cls, *, user: UserType) -> list[StoredSkill]:
        """The stored skills this user may manage."""
        from django_ai_sdk.skills.models import StoredSkill

        await cls.has_perms(user, Operation.MANAGE_SKILL)
        rows = await sync_to_async(cls.has_queryset_perms)(
            user, Operation.MANAGE_SKILL, queryset=StoredSkill.objects.all()
        )
        return [row async for row in rows]

    @classmethod
    async def get(cls, skill_id: int, *, user: UserType) -> StoredSkill:
        """The stored skill this user may manage, raising NotFound otherwise."""
        from django_ai_sdk.skills.models import StoredSkill

        row = await StoredSkill.objects.filter(id=skill_id).afirst()
        if row is None or not await cls.has_perms(
            user, Operation.MANAGE_SKILL, obj=row, raise_on_deny=False
        ):
            raise NotFound("Skill not found")
        return row

    @classmethod
    async def create(
        cls,
        *,
        user: UserType,
        name: str = "",
        description: str = "",
        instructions: str = "",
        markdown: str = "",
        files: Mapping[str, str] | None = None,
        enabled: bool = True,
        shared: bool = False,
    ) -> StoredSkill:
        """The user's own skill, or everyone's when `shared`; `files` maps paths to texts."""
        from django_ai_sdk.skills.models import StoredSkill

        row = StoredSkill(owner_id=None if shared else user_pk(user), enabled=enabled)
        await cls.has_perms(user, Operation.MANAGE_SKILL, obj=row)
        skill = _read_skill(
            markdown, files, name=name, description=description, instructions=instructions
        )
        return await sync_to_async(_save)(row, skill)

    @classmethod
    async def update(
        cls,
        skill_id: int,
        *,
        user: UserType,
        name: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
        markdown: str = "",
        files: Mapping[str, str] | None = None,
        enabled: bool | None = None,
    ) -> StoredSkill:
        """Changes the given fields; with `markdown`, the fields not given come from it."""
        row = await cls.get(skill_id, user=user)
        fields = {"name": name, "description": description, "instructions": instructions}
        if not markdown:
            fields = {
                key: getattr(row, key) if value is None else value for key, value in fields.items()
            }
        if enabled is not None:
            row.enabled = enabled
        skill = _read_skill(markdown, row.files if files is None else files, **fields)
        return await sync_to_async(_save)(row, skill)

    @classmethod
    async def delete(cls, skill_id: int, *, user: UserType) -> None:
        await sync_to_async(_delete)(await cls.get(skill_id, user=user))


__all__ = [
    "SkillService",
    "acheck_skill_keys",
    "aget_owned_skills",
    "aget_skill_catalog",
    "aget_skill_keys",
    "aget_skill_keys_by_agent",
    "aget_stored_skills",
    "aset_skill_keys",
    "get_skill_keys",
    "get_skill_keys_by_agent",
]
