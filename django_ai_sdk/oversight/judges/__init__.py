from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from django_ai_sdk.oversight.judges.base import Judge
    from django_ai_sdk.oversight.judges.classifier import Classifier

_MODULES = {
    "Judge": f"{__name__}.base",
    "Classifier": f"{__name__}.classifier",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MODULES[name]), name)


__all__ = [
    "Classifier",
    "Judge",
]
