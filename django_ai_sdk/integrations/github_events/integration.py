from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from django_ai_sdk.integrations.github_events.verify import is_signed_by_github
from django_ai_sdk.integrations.webhooks.base import (
    UNSIGNED_DEDUP_TTL,
    InboundEvent,
    WebhookIntegration,
)
from django_ai_sdk.logger import get_logger

if TYPE_CHECKING:
    from django.http import HttpRequest, HttpResponse

logger = get_logger(__name__)

API_BASE = "https://api.github.com"

# GitHub rejects a comment body longer than this.
MAX_COMMENT_LENGTH = 65536

DEFAULT_ACTIONS = frozenset({"opened", "reopened", "synchronize", "ready_for_review"})

SIGNATURE_HEADER = "X-Hub-Signature-256"
EVENT_HEADER = "X-GitHub-Event"


class GitHubEventsIntegration(WebhookIntegration):
    name = "github_events"
    label = "GitHub"
    dedup_ttl = UNSIGNED_DEDUP_TTL
    thread_per_ref = True

    def missing_config(self) -> str | None:
        if missing := self.missing_secrets(
            "WEBHOOK_SECRET",
            "TOKEN",
            hint="the secret from the webhook settings, and a token that may comment on "
            "pull requests.",
        ):
            return missing
        if not self.get_config().get("ALLOW_WORKSPACES"):
            return (
                "No repositories. Set AI_SDK_INTEGRATIONS['github_events']"
                f"['ALLOW_WORKSPACES'] to owner/repo names, or to {self.ANY!r}."
            )
        return self.missing_audience("GitHub logins")

    def verify(self, request: HttpRequest) -> bool:
        return is_signed_by_github(
            self.secret("WEBHOOK_SECRET"),
            request.headers.get(SIGNATURE_HEADER, ""),
            request.body,
        )

    def parse(self, request: HttpRequest) -> InboundEvent | HttpResponse | None:
        if request.headers.get(EVENT_HEADER, "") != "pull_request":
            return None
        body = self.read_json_body(request)
        if body is None:
            return None

        action = body.get("action", "")
        pr = body.get("pull_request") or {}
        actions = frozenset(self.get_config().get("ACTIONS") or DEFAULT_ACTIONS)
        if action not in actions or (pr.get("draft") and action != "ready_for_review"):
            return None

        repository = (body.get("repository") or {}).get("full_name", "")
        number = pr.get("number")
        sender = (body.get("sender") or {}).get("login", "")
        if not repository or number is None:
            return None
        bot = self.secret("BOT_USERNAME")
        if bot and sender.lower() == bot.lower():
            return None

        head = (pr.get("head") or {}).get("sha", "")
        parts = [
            f"Pull request #{number} in {repository} ({action}): {pr.get('title') or ''}",
            (pr.get("body") or "").strip(),
            f"{pr.get('html_url') or ''}\nHead: {head}",
        ]
        return InboundEvent(
            integration=self.name,
            # Signed body, not the unsigned delivery id, so a replay is still a repeat.
            event_id=hashlib.sha256(request.body).hexdigest(),
            text="\n\n".join(part for part in parts if part),
            conversation_id=repository,
            thread_ref=str(number),
            external_user_id=sender,
            workspace_id=repository,
        )

    async def reply(self, event: InboundEvent, text: str) -> None:
        # PR comments are posted through the issues API.
        url = f"{API_BASE}/repos/{event.conversation_id}/issues/{event.thread_ref}/comments"
        response = await self.post_reply(
            url,
            json={"body": text[:MAX_COMMENT_LENGTH]},
            headers={
                "Authorization": f"Bearer {self.secret('TOKEN')}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        if response is not None and not response.is_success:
            logger.error(
                "GitHub refused a comment on %s#%s: %s %s",
                event.conversation_id,
                event.thread_ref,
                response.status_code,
                response.text,
            )
