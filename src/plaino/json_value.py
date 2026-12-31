"""Select one original JSON scalar from a revision-pinned scoped file."""

from dataclasses import dataclass
import hashlib
import json
import math
import re

from plaino.file_tools import ScopedFiles, _FileError, _parts
from plaino.world_tools import WorldPreconditionError, WorldTool


@dataclass(frozen=True)
class JsonValueLimits:
    max_source_bytes: int = 65536
    max_depth: int = 64
    max_nodes: int = 10000
    max_token_bytes: int = 4096

    def __post_init__(self):
        for limit in (self.max_source_bytes, self.max_nodes, self.max_token_bytes):
            if type(limit) is not int or limit < 1:
                raise ValueError("Byte and node limits must be positive integers.")
        if type(self.max_depth) is not int or not 0 <= self.max_depth <= 128:
            raise ValueError("max_depth must be an integer from 0 to 128.")


class _Rejected(Exception):
    pass


def _location(path, revision, pointer, limits):
    if (type(path) is not str or not path or type(revision) is not str
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", revision)):
        raise _Rejected("invalid_arguments")
    if type(pointer) is not str or (pointer and not pointer.startswith("/")):
        raise _Rejected("invalid_pointer")
    if len(pointer) > 2 * limits.max_source_bytes:
        raise _Rejected("pointer_too_long")
    if pointer.count("/") > limits.max_depth:
        raise _Rejected("depth_limit")
    if re.search(r"~(?![01])|[\ud800-\udfff]", pointer):
        raise _Rejected("invalid_pointer")
    try:
        _parts(path)
    except _FileError as error:
        raise _Rejected(error.code) from None
    return tuple(part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:])


class _Selection:
    """Walk every value, retaining only active object keys and the matched span."""

    def __init__(self, text, parts, limits):
        self.text = text
        self.parts = parts
        self.limits = limits
        self.decoder = json.JSONDecoder()
        self.position = 0
        self.nodes = 0
        self.selected = None

    def resolve(self):
        self._value(0, True)
        if self._peek():
            raise _Rejected("invalid_json")
        if self.selected is None:
            raise _Rejected("not_found")
        return self.selected

    def _peek(self):
        while self.position < len(self.text) and self.text[self.position] in " \t\r\n":
            self.position += 1
        return self.text[self.position:self.position + 1]

    def _take(self, symbol):
        if self._peek() != symbol:
            return False
        self.position += 1
        return True

    def _scalar(self):
        try:
            value, self.position = self.decoder.raw_decode(self.text, self.position)
            if isinstance(value, str):
                value.encode("utf-8")
        except (ValueError, OverflowError):
            raise _Rejected("invalid_json") from None
        if isinstance(value, float) and not math.isfinite(value):
            raise _Rejected("nonfinite_number")
        return value

    def _value(self, depth, matched):
        if depth > self.limits.max_depth:
            raise _Rejected("depth_limit")
        self.nodes += 1
        if self.nodes > self.limits.max_nodes:
            raise _Rejected("node_limit")
        symbol = self._peek()
        target = matched and depth == len(self.parts)
        if symbol not in ("{", "["):
            start = self.position
            value = self._scalar()
            if target:
                if self.position - start > self.limits.max_token_bytes:
                    raise _Rejected("token_too_large")
                raw = self.text[start:self.position]
                if len(raw.encode("utf-8")) > self.limits.max_token_bytes:
                    raise _Rejected("token_too_large")
                self.selected = {"start": start, "end": self.position, "text": raw, "value": value}
            return
        if target:
            raise _Rejected("not_scalar")
        self.position += 1
        wanted = self.parts[depth] if matched else None
        if symbol == "{":
            self._object(depth, wanted)
        else:
            self._array(depth, wanted)

    def _object(self, depth, wanted):
        if self._take("}"):
            return
        keys = set()
        while True:
            if self._peek() != '"':
                raise _Rejected("invalid_json")
            key = self._scalar()
            if key in keys:
                raise _Rejected("duplicate_key")
            keys.add(key)
            if not self._take(":"):
                raise _Rejected("invalid_json")
            self._value(depth + 1, key == wanted)
            if self._take("}"):
                return
            if not self._take(","):
                raise _Rejected("invalid_json")

    def _array(self, depth, wanted):
        if wanted is not None and not re.fullmatch(r"0|[1-9][0-9]*", wanted):
            raise _Rejected("invalid_index")
        if self._take("]"):
            return
        index = 0
        while True:
            self._value(depth + 1, str(index) == wanted)
            if self._take("]"):
                return
            if not self._take(","):
                raise _Rejected("invalid_json")
            index += 1


def _configure(files, limits):
    if not isinstance(files, ScopedFiles) or not isinstance(limits, JsonValueLimits):
        raise TypeError("Supply ScopedFiles and JsonValueLimits.")
    if files._max_source_bytes > limits.max_source_bytes:
        raise ValueError("ScopedFiles max_source_bytes must not exceed the JSON source limit.")


def _source_sizes(result, kind, path, revision):
    if type(result) is not dict:
        raise _Rejected("stale_revision")
    if "error" in result:
        error = result["error"]
        code = error.get("code") if type(error) is dict else None
        if type(code) is str and code in {
            "invalid_arguments", "invalid_path", "invalid_range", "unsafe_path", "not_regular_file",
            "source_changed", "source_too_large", "read_too_large", "invalid_encoding", "not_found",
            "stale_revision", "file_unavailable",
        }:
            raise _Rejected(code)
        raise _Rejected("file_unavailable")
    source = result.get("source")
    if (result.get("kind") != kind or type(source) is not dict
            or source.get("path") != path or source.get("revision") != revision
            or source.get("encoding") != "utf-8"
            or type(source.get("bytes")) is not int or type(source.get("characters")) is not int
            or not 0 <= source["characters"] <= source["bytes"] <= 4 * source["characters"]):
        raise _Rejected("stale_revision")
    return source["characters"], source["bytes"]


def _verified_text(files, path, revision, max_source_bytes):
    inspected = files.inspect_file(path)
    characters, size = _source_sizes(inspected, "file_metadata", path, revision)
    if size > max_source_bytes or size > files._max_source_bytes:
        raise _Rejected("source_too_large")
    if size > files._max_read_bytes:
        raise _Rejected("read_too_large")
    captured = files.read_file(path, revision, 0, characters, size)
    if _source_sizes(captured, "evidence", path, revision) != (characters, size):
        raise _Rejected("stale_revision")
    text = captured.get("text")
    if (type(captured.get("start")) is not int or captured["start"] != 0
            or type(captured.get("end")) is not int or captured["end"] != characters
            or type(captured.get("selected_bytes")) is not int or captured["selected_bytes"] != size
            or type(text) is not str or len(text) != characters):
        raise _Rejected("stale_revision")
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError:
        raise _Rejected("stale_revision") from None
    if len(raw) != size or "sha256:" + hashlib.sha256(raw).hexdigest() != revision:
        raise _Rejected("stale_revision")
    return text


def read_json_value(files: ScopedFiles, *, path: str, revision: str, pointer: str,
                    limits: JsonValueLimits) -> dict:
    """Return a scalar with its exact character range, or a content-free error."""
    _configure(files, limits)
    try:
        parts = _location(path, revision, pointer, limits)
        text = _verified_text(files, path, revision, limits.max_source_bytes)
        selected = _Selection(text, parts, limits).resolve()
        return {"path": path, "revision": revision, "pointer": pointer, **selected}
    except _Rejected as error:
        return {"error": {"code": str(error), "message": "Cannot select the pinned JSON scalar."}}


def read_json_value_tool(files: ScopedFiles, *, binding: str, limits: JsonValueLimits) -> WorldTool:
    """Define a read tool without inspecting a file or granting authority."""
    _configure(files, limits)

    def preflight(*, path, revision, pointer):
        try:
            _location(path, revision, pointer, limits)
        except _Rejected as error:
            raise WorldPreconditionError(str(error)) from None

    def execute(*, path, revision, pointer):
        return read_json_value(files, path=path, revision=revision, pointer=pointer, limits=limits)

    fields = ["path", "revision", "pointer"]
    return WorldTool(
        "read_json_value", "Read one scalar at an RFC 6901 pointer in a pinned UTF-8 JSON file.",
        {"type": "object", "properties": {name: {"type": "string"} for name in fields},
         "required": fields, "additionalProperties": False},
        "read", binding, preflight, execute,
    )
