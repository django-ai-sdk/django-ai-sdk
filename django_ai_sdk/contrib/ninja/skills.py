from __future__ import annotations

from collections.abc import Collection
from typing import Any

from django.core.exceptions import ImproperlyConfigured
from django.http import HttpRequest
from ninja import Router

from django_ai_sdk.contrib.ninja.routing import ApiRouter
from django_ai_sdk.contrib.ninja.schemas import StoredSkillIn, StoredSkillOut, StoredSkillPatch
from django_ai_sdk.skills.conf import SKILLS_APP, is_installed
from django_ai_sdk.skills.services import SkillService

routes = ApiRouter()


@routes.get("/skills/", response=list[StoredSkillOut])
async def list_skills(request: HttpRequest) -> Any:
    return await SkillService.list_skills(user=request.user)


@routes.post("/skills/", response={201: StoredSkillOut})
async def create_skill(request: HttpRequest, payload: StoredSkillIn) -> Any:
    return 201, await SkillService.create(user=request.user, **payload.model_dump())


@routes.patch("/skills/{skill_id}/", response=StoredSkillOut)
async def update_skill(request: HttpRequest, skill_id: int, payload: StoredSkillPatch) -> Any:
    return await SkillService.update(skill_id, user=request.user, **payload.model_dump())


@routes.delete("/skills/{skill_id}/", response={204: None})
async def delete_skill(request: HttpRequest, skill_id: int) -> Any:
    await SkillService.delete(skill_id, user=request.user)
    return 204, None


def get_skills_router(*, exclude: Collection[str] = (), **router_kwargs: Any) -> Router:
    """A new Router with the stored skill endpoints; mount with ``api.add_router("/", ...)``."""
    if not is_installed():
        raise ImproperlyConfigured(f"The skill endpoints need {SKILLS_APP!r} in INSTALLED_APPS.")
    return routes.build(exclude=exclude, **router_kwargs)
