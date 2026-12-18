from __future__ import annotations

import pytest
from django.contrib.auth.models import Permission
from django.test.client import BOUNDARY, MULTIPART_CONTENT, encode_multipart

from django_ai_sdk.skills.models import StoredSkill

SKILL_MD = """---
name: meeting-minutes
description: Use when someone asks for the minutes of a meeting.
---
Decisions first, then actions with an owner and a date.
"""

pytestmark = [
    pytest.mark.django_db,
    pytest.mark.parametrize("root", ["/api/skills/", "/drf/skills/"], ids=["ninja", "drf"]),
]


@pytest.fixture
def user(client, django_user_model):
    user = django_user_model.objects.create_user(email="me@example.com")
    client.force_login(user)
    return user


@pytest.fixture
def manager(client, django_user_model):
    manager = django_user_model.objects.create_user(email="manager@example.com")
    manager.user_permissions.add(Permission.objects.get(codename="change_storedskill"))
    client.force_login(manager)
    return manager


def post(client, root, **data):
    return client.post(root, data, content_type="application/json")


def patch(client, root, skill, **data):
    return client.patch(f"{root}{skill.id}/", data, content_type="application/json")


def test_a_manager_writes_one(client, root, manager):
    response = post(client, root, name="My tone", description="Use for my mails.")

    assert response.status_code == 201
    assert response.json() | {"id": 0} == {
        "id": 0,
        "name": "my-tone",
        "description": "Use for my mails.",
        "instructions": "",
        "files": [],
        "enabled": True,
    }


def test_from_a_skill_md_text_the_typed_fields_win(client, root, manager):
    response = post(client, root, markdown=SKILL_MD, description="Use for minutes.")

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "meeting-minutes"
    assert body["description"] == "Use for minutes."
    assert body["instructions"] == "Decisions first, then actions with an owner and a date."


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"name": "tone"}, "needs a description"),
        ({"name": "!!", "description": "x"}, "must be lowercase letters"),
        ({"markdown": "---\nname: [\n---\nx"}, "not valid YAML"),
        ({"name": "tone", "description": "x", "files": {f"{n}.md": "" for n in range(21)}}, "more than 20 files"),
        ({"name": "tone", "description": "x", "files": {"": "x"}}, "file paths must be 1 to 255"),
    ],
)
def test_a_bad_skill_says_why(client, root, manager, data, message):
    response = post(client, root, **data)

    assert response.status_code == 400
    assert message in response.json()["message"]


def test_one_name_once(client, root, manager):
    post(client, root, name="tone", description="x")
    response = post(client, root, name="tone", description="y")

    assert response.status_code == 409
    assert response.json()["message"] == "A skill named tone already exists."


def test_without_the_permission_nobody_lists_writes_or_changes_skills(client, root, user):
    skill = StoredSkill.objects.create(name="tone", description="x")

    assert client.get(root).status_code == 403
    assert post(client, root, name="mine", description="x").status_code == 403
    assert patch(client, root, skill, enabled=False).status_code == 404
    assert client.delete(f"{root}{skill.id}/").status_code == 404
    assert StoredSkill.objects.get().enabled


def test_a_manager_lists_and_deletes(client, root, manager):
    StoredSkill.objects.create(name="b-tone", description="x")
    skill = StoredSkill.objects.create(name="a-tone", description="x")

    assert [item["name"] for item in client.get(root).json()] == ["a-tone", "b-tone"]
    assert client.delete(f"{root}{skill.id}/").status_code == 204
    assert list(StoredSkill.objects.values_list("name", flat=True)) == ["b-tone"]


def test_a_patch_changes_only_what_it_sends(client, root, manager):
    skill = StoredSkill.objects.create(
        name="tone", description="Use for mails.", instructions="Short."
    )

    response = patch(client, root, skill, enabled=False, name="Mail tone")

    assert response.status_code == 200
    skill.refresh_from_db()
    assert (skill.name, skill.description, skill.instructions, skill.enabled) == (
        "mail-tone",
        "Use for mails.",
        "Short.",
        False,
    )


def test_files_come_along_and_a_patch_without_them_keeps_them(client, root, manager):
    response = post(client, root, markdown=SKILL_MD, files={"references/template.md": "# Minutes"})
    skill = StoredSkill.objects.get()

    assert response.json()["files"] == ["references/template.md"]
    assert skill.to_skill().files == {"references/template.md": "# Minutes"}

    patch(client, root, skill, enabled=False)
    skill.refresh_from_db()
    assert skill.files == {"references/template.md": "# Minutes"}

    patch(client, root, skill, files={"a.md": "A"})
    skill.refresh_from_db()
    assert skill.files == {"a.md": "A"}


def test_a_patch_with_a_skill_md_text_replaces_the_rest(client, root, manager):
    skill = StoredSkill.objects.create(
        name="tone", description="Use for mails.", instructions="Short."
    )

    assert patch(client, root, skill, markdown=SKILL_MD, name="tone").status_code == 200

    skill.refresh_from_db()
    assert skill.name == "tone"
    assert skill.description == "Use when someone asks for the minutes of a meeting."
    assert skill.instructions.startswith("Decisions first")


def test_a_form_patch_leaves_out_what_it_does_not_send(client, root, manager):
    if root != "/drf/skills/":
        pytest.skip("Only DRF reads form data")
    skill = StoredSkill.objects.create(name="tone", description="x")

    body = encode_multipart(BOUNDARY, {"description": "y"})
    response = client.patch(f"{root}{skill.id}/", body, content_type=MULTIPART_CONTENT)

    assert response.status_code == 200
    skill.refresh_from_db()
    assert (skill.description, skill.enabled) == ("y", True)
