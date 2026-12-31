"""Select one decoded TOML string from a pinned scoped file."""

from dataclasses import dataclass
import hashlib
import re
import tomllib
from typing import Protocol

from plaino.world_tools import WorldPreconditionError, WorldTool


class TomlReader(Protocol):
    """The public ScopedFiles operations needed by a local selector."""

    def inspect_file(self, path: str) -> dict: ...

    def read_file(self, path: str, revision: str, start: int, end: int, max_bytes: int) -> dict: ...


@dataclass(frozen=True)
class TomlStringLimits:
    max_source_bytes: int = 65536
    max_path_depth: int = 32
    max_result_bytes: int = 4096

    def __post_init__(self):
        for limit in (self.max_source_bytes, self.max_result_bytes):
            if type(limit) is not int or limit < 1:
                raise ValueError("Byte limits must be positive integers.")
        if type(self.max_path_depth) is not int or not 1 <= self.max_path_depth <= 128:
            raise ValueError("max_path_depth must be an integer from 1 to 128.")


class _Rejected(Exception):
    pass


def _configure(files, limits):
    if (not isinstance(limits, TomlStringLimits)
            or not callable(getattr(files, "inspect_file", None))
            or not callable(getattr(files, "read_file", None))):
        raise TypeError("Supply a ScopedFiles-compatible reader and TomlStringLimits.")


def _arguments(path, revision, key_path, max_bytes, limits) -> list[str]:
    if (type(path) is not str or not path or len(path) > 4096
            or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF
                   or char in '\\:<>"|?*' for char in path)):
        raise _Rejected("invalid_path")
    for part in path.split("/"):
        if (part in ("", ".", "..") or part.endswith((" ", "."))
                or re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\..*)?", part)):
            raise _Rejected("invalid_path")
    if type(revision) is not str or not re.fullmatch(r"sha256:[0-9a-f]{64}", revision):
        raise _Rejected("invalid_revision")
    if type(key_path) is not list or not key_path:
        raise _Rejected("invalid_key_path")
    if len(key_path) > limits.max_path_depth:
        raise _Rejected("depth_limit")
    key_path = key_path.copy()
    if any(type(part) is not str or not part or len(part) > limits.max_source_bytes
           or re.search(r"[\ud800-\udfff]", part) for part in key_path):
        raise _Rejected("invalid_key_path")
    if sum(len(part.encode("utf-8")) for part in key_path) > limits.max_source_bytes:
        raise _Rejected("invalid_key_path")
    if type(max_bytes) is not int or not 0 <= max_bytes <= limits.max_result_bytes:
        raise _Rejected("invalid_byte_limit")
    return key_path


def _checked(result):
    if "error" in result:
        code = result["error"].get("code")
        if code == "stale_revision":
            code = "source_changed"
        if code not in {"source_changed", "source_too_large", "read_too_large", "not_found",
                        "invalid_encoding", "unsafe_path", "not_regular_file", "file_unavailable"}:
            code = "file_unavailable"
        raise _Rejected(code)
    return result


def _inspect(files, path, revision, limits):
    metadata = _checked(files.inspect_file(path))["source"]
    if metadata["revision"] != revision:
        raise _Rejected("source_changed")
    if (metadata["path"] != path or metadata["encoding"] != "utf-8"
            or type(metadata["bytes"]) is not int or metadata["bytes"] < 0
            or type(metadata["characters"]) is not int
            or not 0 <= metadata["characters"] <= metadata["bytes"]):
        raise _Rejected("invalid_source")
    if metadata["bytes"] > limits.max_source_bytes:
        raise _Rejected("source_too_large")
    return {name: metadata[name] for name in ("path", "revision", "encoding", "bytes", "characters")}


def read_toml_string(files: TomlReader, *, path: str, revision: str, key_path: list[str],
                     max_bytes: int, limits: TomlStringLimits = TomlStringLimits()) -> dict:
    """Return a derived string selection, never neighboring text or raw offsets."""
    _configure(files, limits)
    try:
        key_path = _arguments(path, revision, key_path, max_bytes, limits)
        source = _inspect(files, path, revision, limits)
        captured = _checked(files.read_file(path, revision, 0, source["characters"], source["bytes"]))
        if any(captured["source"][name] != value for name, value in source.items()):
            raise _Rejected("source_changed")
        text = captured["text"]
        raw = text.encode("utf-8")
        if (len(raw) != source["bytes"] or len(text) != source["characters"]
                or "sha256:" + hashlib.sha256(raw).hexdigest() != revision):
            raise _Rejected("source_changed")
        try:
            selected = tomllib.loads(text)
        except (ValueError, RecursionError):
            raise _Rejected("invalid_toml") from None
        for part in key_path:
            if type(selected) is not dict:
                raise _Rejected("not_string")
            if part not in selected:
                raise _Rejected("not_found")
            selected = selected[part]
        if type(selected) is not str:
            raise _Rejected("not_string")
        size = len(selected.encode("utf-8"))
        if size > max_bytes:
            raise _Rejected("result_too_large")
        return {"kind": "toml_string_selection", "source": source, "key_path": key_path,
                "value": selected, "selected_bytes": size}
    except _Rejected as error:
        return {"error": {"code": str(error), "message": "Cannot select the pinned TOML string."}}


def toml_string_tool(files: TomlReader, *, binding: str,
                     limits: TomlStringLimits = TomlStringLimits()) -> WorldTool:
    """Define a read with explicit provider/configuration identity; grant nothing."""
    _configure(files, limits)
    if type(binding) is not str or not binding.strip():
        raise ValueError("Supply a nonempty provider/configuration binding.")

    def preflight(*, path, revision, key_path, max_bytes):
        try:
            _arguments(path, revision, key_path, max_bytes, limits)
            _inspect(files, path, revision, limits)
        except _Rejected as error:
            raise WorldPreconditionError(str(error)) from None

    def execute(*, path, revision, key_path, max_bytes):
        return read_toml_string(files, path=path, revision=revision, key_path=key_path,
                                max_bytes=max_bytes, limits=limits)

    return WorldTool(
        "read_toml_string", "Read only one decoded string from a pinned TOML document as derived evidence.",
        {"type": "object", "additionalProperties": False,
         "required": ["path", "revision", "key_path", "max_bytes"], "properties": {
             "path": {"type": "string", "description": "Root-relative file path; forward slashes only."},
             "revision": {"type": "string", "description": "Full original sha256: source revision."},
             "key_path": {"type": "array", "items": {"type": "string"},
                          "description": "Nonempty ordered literal key segments, not a dotted expression."},
             "max_bytes": {"type": "integer", "description": "Selected decoded UTF-8 byte allowance."}}},
        "read", binding, preflight, execute,
    )
