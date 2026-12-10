from __future__ import annotations

import base64
import hashlib
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from django.conf import settings

from django_ai_sdk.logger import get_logger

logger = get_logger(__name__)


def encrypt(text: str) -> str:
    return get_fernet().encrypt(text.encode()).decode()


def decrypt(token: str, *, label: str = "") -> str:
    if not token:
        return ""
    try:
        return get_fernet().decrypt(token.encode()).decode()
    except InvalidToken:
        logger.error(
            "Could not decrypt %s: neither SECRET_KEY nor any SECRET_KEY_FALLBACKS entry opens it",
            label or "a stored value",
        )
        return ""


def get_fernet() -> MultiFernet:
    return build_fernet((settings.SECRET_KEY, *getattr(settings, "SECRET_KEY_FALLBACKS", [])))


@lru_cache(maxsize=8)
def build_fernet(keys: tuple[str | bytes, ...]) -> MultiFernet:
    return MultiFernet([derive_fernet(key) for key in keys])


def derive_fernet(secret: str | bytes) -> Fernet:
    raw = secret.encode() if isinstance(secret, str) else secret
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(raw).digest()))


__all__ = ["decrypt", "encrypt"]
