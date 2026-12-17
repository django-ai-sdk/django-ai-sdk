"""Reads an OpenAPI 3 spec into the operations an integration offers as tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import yaml

from django_ai_sdk.errors import UserError

if TYPE_CHECKING:
    from collections.abc import Iterator

type Method = Literal["get", "post", "put", "patch", "delete"]
type ParameterLocation = Literal["path", "query", "header"]

METHODS: tuple[Method, ...] = ("get", "post", "put", "patch", "delete")
MAX_REF_DEPTH = 6
MAX_SCHEMA_NODES = 10_000
MAX_DESCRIPTION = 600
MAX_SPEC_LENGTH = 16 * 1024 * 1024
FORMATS = frozenset("date date-time duration email hostname ipv4 ipv6 time uri uuid".split())


@dataclass
class Parameter:
    name: str
    location: ParameterLocation
    required: bool
    schema: dict[str, Any]
    description: str = ""


@dataclass
class Operation:
    id: str
    method: Method
    path: str
    description: str
    parameters: list[Parameter] = field(default_factory=list)
    body_schema: dict[str, Any] | None = None
    body_required: bool = False

    @property
    def tool_name(self) -> str:
        return to_tool_name(self.id)

    def input_schema(self) -> dict[str, Any]:
        """One JSON Schema object: the parameters by name, the body as `body`."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in self.parameters:
            schema = dict(param.schema)
            if param.description and "description" not in schema:
                schema["description"] = get_short_text(param.description)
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


@dataclass(frozen=True)
class OperationSummary:
    id: str
    description: str

    @property
    def tool_name(self) -> str:
        return to_tool_name(self.id)


@dataclass(frozen=True)
class KeyPlacement:
    """Where a request carries the key: a header or query parameter, after a prefix."""

    location: Literal["header", "query"]
    name: str
    prefix: str = ""
    is_basic_auth: bool = False


BEARER = KeyPlacement("header", "Authorization", "Bearer ")


def read_key_placement(spec: dict[str, Any]) -> KeyPlacement:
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
            return KeyPlacement("header", "Authorization", "Basic ", is_basic_auth=True)
        if kind in ("http", "oauth2", "openIdConnect"):
            return BEARER
    return BEARER


def parse_spec(text: str) -> dict[str, Any]:
    """A spec from JSON or YAML text; raises UserError when it isn't one."""
    if len(text or "") > MAX_SPEC_LENGTH:
        raise UserError(f"The OpenAPI spec is longer than {MAX_SPEC_LENGTH:,} characters.")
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


def get_default_base_url(spec: dict[str, Any]) -> str:
    servers = spec.get("servers") or []
    if servers and isinstance(servers[0], dict):
        return str(servers[0].get("url") or "")
    return ""


def get_operations(spec: dict[str, Any], allowed: list[str] | None = None) -> list[Operation]:
    """Every operation in the spec, or only those in `allowed` (ids or tool names)."""
    return [
        get_operation(RefResolver(spec, op_id), op_id, method, path, op, shared)
        for op_id, method, path, op, shared in get_operation_entries(spec, allowed)
    ]


def get_operation_summaries(spec: dict[str, Any]) -> list[OperationSummary]:
    """Every operation in the spec by id and description, without reading its schemas."""
    return [
        OperationSummary(id=op_id, description=get_operation_description(method, path, op))
        for op_id, method, path, op, _ in get_operation_entries(spec)
    ]


def get_operation_entries(
    spec: dict[str, Any], allowed: list[str] | None = None
) -> Iterator[tuple[str, Method, str, dict[str, Any], list[Any]]]:
    wanted = {to_tool_name(name) for name in allowed or []}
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
            name = to_tool_name(op_id)
            if (wanted and name not in wanted) or name in seen:
                continue
            seen.add(name)
            yield op_id, method, path, op, shared


def to_tool_name(operation_id: str) -> str:
    """`getPage` -> `get_page`; only lowercase letters, digits and underscores."""
    name = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", operation_id)
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return (name or "operation")[:60]


def get_operation(
    refs: RefResolver,
    op_id: str,
    method: Method,
    path: str,
    op: dict[str, Any],
    shared: list[Any],
) -> Operation:
    params: dict[tuple[str, str], Parameter] = {}
    for raw in [*shared, *(op.get("parameters") or [])]:
        param = refs.resolve(raw)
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
            schema=get_schema_or_default(param.get("schema"), "string"),
            description=str(param.get("description") or ""),
        )

    body_schema = None
    body_required = False
    body = refs.resolve(op.get("requestBody") or {})
    content = body.get("content") if isinstance(body, dict) else None
    if isinstance(content, dict):
        json_body = next(
            (value for key, value in content.items() if "json" in key and isinstance(value, dict)),
            None,
        )
        if json_body is not None:
            body_schema = get_schema_or_default(json_body.get("schema"), "object")
            body_required = bool(body.get("required"))

    return Operation(
        id=op_id,
        method=method,
        path=path,
        description=get_operation_description(method, path, op),
        parameters=list(params.values()),
        body_schema=body_schema,
        body_required=body_required,
    )


def get_operation_description(method: Method, path: str, op: dict[str, Any]) -> str:
    description = " ".join(part for part in (op.get("summary"), op.get("description")) if part)
    return get_short_text(description or f"{method.upper()} {path}")


def get_schema_or_default(schema: Any, default_type: str) -> dict[str, Any]:
    return schema if isinstance(schema, dict) and schema else {"type": default_type}


class RefResolver:
    """Copies an operation's nodes with local `$ref`s replaced, up to MAX_SCHEMA_NODES."""

    def __init__(self, spec: dict[str, Any], op_id: str) -> None:
        self.spec = spec
        self.op_id = op_id
        self.nodes_left = MAX_SCHEMA_NODES

    def resolve(self, node: Any, depth: int = 0) -> Any:
        self.nodes_left -= 1
        if self.nodes_left < 0:
            raise UserError(
                f"The schemas of {self.op_id!r} expand too far; simplify the spec's `$ref`s."
            )
        if isinstance(node, list):
            return [self.resolve(item, depth) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            if depth >= MAX_REF_DEPTH or not ref.startswith("#/"):
                return {"type": "object"}
            target: Any = self.spec
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                target = target.get(part) if isinstance(target, dict) else None
            if not isinstance(target, dict):
                return {"type": "object"}
            return self.resolve(target, depth + 1)
        return {
            key: self.resolve(value, depth)
            for key, value in node.items()
            if key not in ("example", "examples")
            and not key.startswith("x-")
            and not (key == "format" and isinstance(value, str) and value not in FORMATS)
        }


def get_short_text(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_DESCRIPTION else text[: MAX_DESCRIPTION - 1] + "…"
