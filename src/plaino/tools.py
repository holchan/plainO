"""Explicit synchronous function dispatch with caller-owned observations."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
import inspect
from functools import partial
import json
import math
import re
from threading import Lock
from typing import Any


_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 200000


def _scalar_string(value: str) -> None:
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError("strings must contain only Unicode scalar values")


def _argument_bytes(value: str, allowance: int) -> None:
    """Count strict UTF-8 widths without allocating an encoded copy or slices."""
    if len(value) > allowance:
        raise ValueError("argument text exceeds byte allowance")
    used = 0
    for character in value:
        scalar = ord(character)
        if 0xD800 <= scalar <= 0xDFFF:
            raise ValueError("strings must contain only Unicode scalar values")
        if scalar <= 0x7F:
            used += 1
        elif scalar <= 0x7FF:
            used += 2
        elif scalar <= 0xFFFF:
            used += 3
        else:
            used += 4
        if used > allowance:
            raise ValueError("argument text exceeds byte allowance")


def _json_value(value: Any) -> None:
    """Admit strict JSON within one occurrence budget before it can expand."""
    nodes = 0
    ancestors: set[int] = set()

    def visit(item: Any, depth: int) -> None:
        nonlocal nodes
        if depth > _MAX_JSON_DEPTH:
            raise ValueError("JSON value exceeds maximum depth")
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise ValueError("JSON value exceeds maximum node count")
        if type(item) is str:
            _scalar_string(item)
            return
        if item is None or type(item) in (bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) not in (list, dict):
            raise ValueError("value must contain only finite JSON data")
        identity = id(item)
        if identity in ancestors:
            raise ValueError("JSON value contains a cycle")
        ancestors.add(identity)
        # Remove only on exit: sharing off the active path is legal, but each
        # occurrence must pay for all its descendants as serialization would.
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("value must contain only finite JSON data")
                visit(key, depth + 1)
                visit(child, depth + 1)
        else:
            for child in item:
                visit(child, depth + 1)
        ancestors.remove(identity)

    visit(value, 0)


def _encode(value: Any) -> str:
    _json_value(value)
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def _pairs(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


_TYPES = {
    "object": lambda value: type(value) is dict,
    "array": lambda value: type(value) is list,
    "string": lambda value: type(value) is str,
    "integer": lambda value: type(value) is int,
    "number": lambda value: type(value) in (int, float),
    "boolean": lambda value: type(value) is bool,
    "null": lambda value: value is None,
}


def _schema(schema: dict) -> None:
    if type(schema) is not dict:
        raise ValueError("each parameter schema must be an object")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError("each parameter schema needs one supported type")
    allowed = {"type", "description", "enum"}
    if kind == "object":
        allowed |= {"properties", "required", "additionalProperties"}
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if type(properties) is not dict or any(not key for key in properties):
            raise ValueError("properties must map nonempty names to schemas")
        if (type(required) is not list or any(type(key) is not str for key in required)
                or len(required) != len(set(required)) or not set(required) <= properties.keys()):
            raise ValueError("required must contain distinct declared property names")
        if type(schema.get("additionalProperties", True)) is not bool:
            raise ValueError("additionalProperties must be a boolean")
        for child in properties.values():
            _schema(child)
    if kind == "array":
        allowed.add("items")
        if "items" not in schema:
            raise ValueError("array schemas require items")
        _schema(schema["items"])
    if set(schema) - allowed:
        raise ValueError("unsupported parameter schema keyword")
    if "description" in schema and type(schema["description"]) is not str:
        raise ValueError("schema description must be a string")
    if "enum" in schema:
        if type(schema["enum"]) is not list or not schema["enum"]:
            raise ValueError("enum must be a nonempty array")
        for value in schema["enum"]:
            _arguments(value, {key: val for key, val in schema.items() if key != "enum"})


def _arguments(value: Any, schema: dict) -> None:
    if not _TYPES[schema["type"]](value):
        raise ValueError("argument type does not match parameter schema")
    if "enum" in schema and not any(
        _equal(value, option) for option in schema["enum"]
    ):
        raise ValueError("argument is outside the allowed enum")
    if schema["type"] == "object":
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])) <= value.keys():
            raise ValueError("required argument is missing")
        if not schema.get("additionalProperties", True) and value.keys() - properties.keys():
            raise ValueError("undeclared argument is not allowed")
        for key, item in value.items():
            if key in properties:
                _arguments(item, properties[key])
    elif schema["type"] == "array":
        for item in value:
            _arguments(item, schema["items"])


def _equal(left: Any, right: Any) -> bool:
    if type(left) is dict and type(right) is dict:
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if type(left) is list and type(right) is list:
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    return left == right


@dataclass(frozen=True)
class _Tool:
    specification: dict
    handler: Callable
    signature: inspect.Signature


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _ToolSnapshot:
    _bound: "ToolRegistry"

    def specifications(self) -> list[dict]:
        return self._bound.specifications()

    def dispatch(self, call: dict) -> dict:
        return self._bound.dispatch(call)


class ObservationError(RuntimeError):
    """An observer failed; observation retains the fact that could not be delivered."""

    def __init__(self, observation: dict):
        super().__init__(f"tool observation callback failed during {observation['phase']}")
        self.observation = deepcopy(observation)


def _signature_target(handler: Callable) -> Callable:
    """Describe actual partial invocation without changing the execution target."""
    if isinstance(handler, partial):
        if type(handler).__call__ is not partial.__call__:
            # inspect.signature(partial_instance) describes func even when
            # Python invokes an override that need not forward args/keywords.
            method = inspect.getattr_static(type(handler), "__call__")
            # Functions bind the instance; builtins such as pow are used as-is.
            return method.__get__(handler, type(handler)) if hasattr(method, "__get__") else method
        target = _signature_target(handler.func)
        if target is not handler.func:
            # Only these outer bindings reach the override. Let inspect apply
            # standard partial signature rules to an introspection-only copy.
            return partial(target, *handler.args, **handler.keywords)
    return handler


class ToolRegistry:
    """Register definitions without execution; only dispatch can invoke handlers.

    observe receives detached dictionaries synchronously. Its attempted callback
    must return before validation/handler execution proceeds. Call IDs are consumed
    for this registry's lifetime, including failures; no retry occurs implicitly.
    """

    def __init__(self, *, observe: Callable[[dict], None] | None = None,
                 max_argument_bytes: int | None = None):
        if max_argument_bytes is not None and (
            type(max_argument_bytes) is not int or max_argument_bytes < 0
        ):
            raise ValueError("max_argument_bytes must be a nonnegative integer or None")
        self._max_argument_bytes = max_argument_bytes
        if observe is not None and (not callable(observe) or inspect.iscoroutinefunction(observe)
                                    or inspect.isasyncgenfunction(observe)
                                    or inspect.isgeneratorfunction(observe)):
            raise TypeError("observe must be a synchronous callable or None")
        self._observe = observe
        self._tools: dict[str, _Tool] = {}
        self._call_ids: set[str] = set()
        self._lock = Lock()

    def register(self, name: str, description: str, parameters: dict, handler: Callable) -> None:
        """Register a synchronous handler invoked with decoded keyword arguments."""
        self.register_many([(name, description, parameters, handler)])

    def register_many(self, definitions: Iterable[tuple[str, str, dict, Callable]]) -> None:
        """Validate all definitions, then publish the complete batch or none of it."""
        pending: dict[str, _Tool] = {}
        for name, description, parameters, handler in definitions:
            tool = self._prepare_tool(name, description, parameters, handler)
            if name in pending:
                raise ValueError("tool name is already registered in this batch")
            pending[name] = tool
        with self._lock:
            if self._tools.keys() & pending.keys():
                raise ValueError("tool name is already registered")
            self._tools = self._tools | pending

    @staticmethod
    def _prepare_tool(name: str, description: str, parameters: dict, handler: Callable) -> _Tool:
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None:
            raise ValueError("name must contain 1-64 ASCII letters, digits, underscores or hyphens")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("description must be a nonempty string")
        _scalar_string(description)
        target = handler
        while isinstance(target, partial):
            # A subclass override owns execution, not the wrapped function.
            # Inspect it directly: inspect's predicates also unwrap partials.
            if type(target).__call__ is not partial.__call__:
                target = type(target).__call__
                break
            target = target.func
        if not callable(handler) or any(
            deferred(candidate)
            for candidate in (target, getattr(type(target), "__call__", None))
            for deferred in (inspect.iscoroutinefunction, inspect.isasyncgenfunction,
                             inspect.isgeneratorfunction)
        ):
            raise TypeError("handler must be a synchronous callable")
        signature = inspect.signature(_signature_target(handler))
        try:
            snapshot = json.loads(_encode(parameters))
            _schema(snapshot)
            if snapshot["type"] != "object":
                raise ValueError("parameters must describe an object")
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError("invalid parameters: " + str(error)) from error
        specification = {
            "type": "function", "name": name, "description": description,
            "parameters": snapshot, "strict": False,
        }
        return _Tool(specification, handler, signature)

    def snapshot(self, *, names: tuple[str, ...] | None = None) -> _ToolSnapshot:
        """Pin all tools or an ordered tuple of distinct registered names.

        Registration replaces the map. Share only the dispatch dependencies,
        without copying host state or invoking serialization hooks.
        """
        if (type(self) is not ToolRegistry
                or inspect.getattr_static(self, "dispatch") is not _BASE_DISPATCH
                or inspect.getattr_static(self, "specifications") is not _BASE_SPECIFICATIONS
                or type(self).__getattribute__ is not object.__getattribute__):
            raise TypeError("snapshot requires a base ToolRegistry; wrap its snapshot "
                            "for custom dispatch or specifications")
        if names is not None and (type(names) is not tuple or any(type(name) is not str for name in names)):
            raise ValueError("names must be a tuple of distinct registered tool names or None")
        bound = ToolRegistry()
        with self._lock:
            published = self._tools
            bound._lock = self._lock
            bound._call_ids = self._call_ids
            bound._observe = self._observe
            bound._max_argument_bytes = self._max_argument_bytes
        if names is None:
            bound._tools = published
        elif names:
            requested = set(names)
            selected = {}
            for name, tool in published.items():
                if str.__str__(name) in requested:
                    if type(name) is not str:
                        raise ValueError("selected tools must be registered with plain string names")
                    selected[name] = tool
            if len(selected) != len(names):
                raise ValueError("names must contain distinct registered tool names")
            bound._tools = {name: selected[name] for name in names}
        return _ToolSnapshot(bound)

    def specifications(self) -> list[dict]:
        """Return independent Responses function-tool definitions in registration order."""
        with self._lock:
            return [deepcopy(tool.specification) for tool in self._tools.values()]

    def _notify(self, observation: dict) -> None:
        if self._observe is not None:
            try:
                returned = self._observe(deepcopy(observation))
                if (inspect.isawaitable(returned) or inspect.isasyncgen(returned)
                        or inspect.isgenerator(returned)):
                    if inspect.iscoroutine(returned):
                        returned.close()
                    raise TypeError("observe must complete synchronously")
            except Exception as error:
                raise ObservationError(observation) from error

    @staticmethod
    def _failure(call_id: str, code: str, message: str, **details: str) -> dict:
        return {
            "type": "function_call_output", "call_id": call_id,
            "output": _encode({"error": {"code": code, "message": message, **details}}),
        }

    def dispatch(self, call: dict) -> dict:
        """Consume one explicit call, observe the attempt, and return its JSON outcome."""
        if type(call) is not dict:
            raise TypeError("call must be a dictionary")
        call_id = call.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError("call_id must be a nonempty string")
        _scalar_string(call_id)
        # Capture only protocol fields; provider metadata is not executable input.
        captured = {key: deepcopy(call[key]) for key in ("call_id", "name", "arguments") if key in call}
        with self._lock:
            if call_id in self._call_ids:
                return self._failure(call_id, "duplicate_call", "Call ID was already consumed; reconcile its original outcome.")
            self._call_ids.add(call_id)
            name = captured.get("name")
            tool = self._tools.get(name) if isinstance(name, str) else None
        self._notify({"phase": "attempted", "call": captured})
        handler_started = False
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None:
            result = self._failure(call_id, "invalid_call", "A valid tool name is required.")
        elif tool is None:
            result = self._failure(call_id, "unknown_tool", "Tool name is not registered.")
        else:
            try:
                if type(captured.get("arguments")) is not str:
                    raise ValueError("arguments must be a JSON string")
                if self._max_argument_bytes is not None:
                    _argument_bytes(captured["arguments"], self._max_argument_bytes)
                arguments = json.loads(captured["arguments"], object_pairs_hook=_pairs)
                _json_value(arguments)
                _arguments(arguments, tool.specification["parameters"])
                tool.signature.bind(**arguments)
            except (TypeError, ValueError, RecursionError):
                result = self._failure(call_id, "invalid_arguments", "Arguments must be finite JSON matching the schema and handler signature.")
            else:
                handler_started = True
                try:
                    value = tool.handler(**arguments)
                except Exception as error:
                    result = self._failure(call_id, "handler_error", "Handler raised an exception; effects may have occurred.", exception_type=type(error).__name__)
                else:
                    try:
                        if inspect.iscoroutine(value):
                            value.close()
                        output = _encode(value)
                    except (TypeError, ValueError, RecursionError):
                        result = self._failure(call_id, "invalid_result", "Handler returned unsupported JSON; effects may have occurred.")
                    else:
                        result = {"type": "function_call_output", "call_id": call_id, "output": output}
                        self._notify({"phase": "completed", "call": captured, "result": result, "handler_started": True})
                        return result
        self._notify({"phase": "failed", "call": captured, "result": result, "handler_started": handler_started})
        return result


_BASE_DISPATCH = ToolRegistry.dispatch
_BASE_SPECIFICATIONS = ToolRegistry.specifications
