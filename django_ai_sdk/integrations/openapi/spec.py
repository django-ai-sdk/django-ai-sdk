"""Reads an OpenAPI 3 spec into the operations an integration offers as tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from django_ai_sdk.errors import UserError

METHODS = ("get", "post", "put", "patch", "delete")
# A recursive schema is cut off here; deeper levels become a plain object.
MAX_REF_DEPTH = 6
# Longer descriptions only cost tokens on every request.
MAX_DESCRIPTION = 600
# JSON Schema's own formats. Others (OpenAPI's "int32", a vendor's "json") make
# providers that compile tool schemas into a grammar, such as vLLM, refuse the call.
FORMATS = {
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "time",
    "uri",
    "uuid",
}


@dataclass
class Parameter:
    name: str
    location: str  # "path", "query" or "header"
    required: bool
    schema: dict[str, Any]
    description: str = ""


@dataclass
class Operation:
    id: str
    method: str
    path: str
    description: str
    parameters: list[Parameter] = field(default_factory=list)
    body_schema: dict[str, Any] | None = None
    body_required: bool = False

    @property
    def tool_name(self) -> str:
        return tool_name(self.id)

    def input_schema(self) -> dict[str, Any]:
        """One JSON Schema object: the parameters by name, the body as `body`."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in self.parameters:
            schema = dict(param.schema or {"type": "string"})
            if param.description and "description" not in schema:
                schema["description"] = _short(param.description)
            properties[param.name] = schema
            if param.required:
                required.append(param.name)
        if self.body_schema is not None:
            properties["body"] = self.body_schema
            if self.body_required:
                required.append("body")
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema


@dataclass
class KeyPlacement:
    """Where a request carries the key: a header or query parameter, after a prefix."""

    location: str
    name: str
    prefix: str = ""
    basic: bool = False


BEARER = KeyPlacement("header", "Authorization", "Bearer ")


def key_placement(spec: dict[str, Any]) -> KeyPlacement:
    """The spec's first usable security scheme; a bearer header when it names none."""
    schemes = (spec.get("components") or {}).get("securitySchemes") or {}
    if not isinstance(schemes, dict):
        return BEARER
    required = [
        name for item in spec.get("security") or [] if isinstance(item, dict) for name in item
    ]
    for name in [*required, *schemes]:
        scheme = schemes.get(name)
        if not isinstance(scheme, dict):
            continue
        kind = scheme.get("type")
        if kind == "apiKey" and scheme.get("in") in ("header", "query") and scheme.get("name"):
            return KeyPlacement(scheme["in"], str(scheme["name"]))
        if kind == "http" and str(scheme.get("scheme", "")).lower() == "basic":
            return KeyPlacement("header", "Authorization", "Basic ", basic=True)
        if kind in ("http", "oauth2", "openIdConnect"):
            return BEARER
    return BEARER


def parse(text: str) -> dict[str, Any]:
    """A spec from JSON or YAML text; raises UserError when it isn't one."""
    text = (text or "").strip()
    if not text:
        raise UserError("The OpenAPI spec is empty.")
    try:
        spec = json.loads(text)
    except ValueError:
        try:
            spec = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise UserError("The OpenAPI spec is neither valid JSON nor YAML.") from exc
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        raise UserError("The OpenAPI spec has no `paths`.")
    if not str(spec.get("openapi", "")).startswith("3"):
        raise UserError("Only OpenAPI 3 specs are supported.")
    return spec


def default_base_url(spec: dict[str, Any]) -> str:
    servers = spec.get("servers") or []
    if servers and isinstance(servers[0], dict):
        return str(servers[0].get("url") or "")
    return ""


def operations(spec: dict[str, Any], allowed: list[str] | None = None) -> list[Operation]:
    """Every operation in the spec, or only those in `allowed` (ids or tool names)."""
    wanted = {tool_name(name) for name in allowed or []}
    result: list[Operation] = []
    seen: set[str] = set()
    for path, item in spec["paths"].items():
        if not isinstance(item, dict):
            continue
        shared = item.get("parameters") or []
        for method in METHODS:
            op = item.get(method)
            if not isinstance(op, dict):
                continue
            op_id = str(op.get("operationId") or f"{method}_{path}")
            name = tool_name(op_id)
            if (wanted and name not in wanted) or name in seen:
                continue
            seen.add(name)
            result.append(_operation(spec, op_id, method, path, op, shared))
    return result


def tool_name(operation_id: str) -> str:
    """`getPage` -> `get_page`; only lowercase letters, digits and underscores."""
    name = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", operation_id)
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return (name or "operation")[:60]


def _operation(
    spec: dict[str, Any],
    op_id: str,
    method: str,
    path: str,
    op: dict[str, Any],
    shared: list[Any],
) -> Operation:
    params: dict[tuple[str, str], Parameter] = {}
    for raw in [*shared, *(op.get("parameters") or [])]:
        param = _resolve(spec, raw, 0)
        if not isinstance(param, dict):
            continue
        location = param.get("in")
        if location not in ("path", "query", "header"):
            continue
        name = str(param.get("name") or "")
        if not name:
            continue
        params[(location, name)] = Parameter(
            name=name,
            location=location,
            required=bool(param.get("required")) or location == "path",
            schema=_resolve(spec, param.get("schema") or {"type": "string"}, 0),
            description=str(param.get("description") or ""),
        )

    body_schema = None
    body_required = False
    body = _resolve(spec, op.get("requestBody") or {}, 0)
    content = body.get("content") if isinstance(body, dict) else None
    if isinstance(content, dict):
        json_body = next(
            (value for key, value in content.items() if "json" in key and isinstance(value, dict)),
            None,
        )
        if json_body is not None:
            body_schema = _resolve(spec, json_body.get("schema") or {"type": "object"}, 0)
            body_required = bool(body.get("required"))

    description = (
        " ".join(part for part in (op.get("summary"), op.get("description")) if part)
        or f"{method.upper()} {path}"
    )
    return Operation(
        id=op_id,
        method=method,
        path=path,
        description=_short(description),
        parameters=list(params.values()),
        body_schema=body_schema,
        body_required=body_required,
    )


def _resolve(spec: dict[str, Any], node: Any, depth: int) -> Any:
    """A copy of node with local `$ref`s replaced by what they point at."""
    if isinstance(node, list):
        return [_resolve(spec, item, depth) for item in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str):
        if depth >= MAX_REF_DEPTH or not ref.startswith("#/"):
            return {"type": "object"}
        target: Any = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = target.get(part) if isinstance(target, dict) else None
        if not isinstance(target, dict):
            return {"type": "object"}
        return _resolve(spec, target, depth + 1)
    return {
        key: _resolve(spec, value, depth)
        for key, value in node.items()
        # Examples and vendor keys only make the schema longer.
        if key not in ("example", "examples")
        and not key.startswith("x-")
        # A property may be called "format": only the keyword is a string.
        and not (key == "format" and isinstance(value, str) and value not in FORMATS)
    }


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_DESCRIPTION else text[: MAX_DESCRIPTION - 1] + "…"
