"""Exact declaration names in one revision-pinned UTF-8 Python source."""

import ast
from bisect import bisect_right
import hashlib
import keyword
import re
from typing import TYPE_CHECKING

from plaino.file_tools import ScopedFiles, _FileError, _parts

if TYPE_CHECKING:
    from plaino.world_tools import WorldTool


MAX_BYTES = 1_048_576
MAX_RESULTS = 1_000
_KINDS = {ast.FunctionDef: "def", ast.AsyncFunctionDef: "async def", ast.ClassDef: "class"}
_NEWLINE = re.compile(r"\r\n?|\n")
_GAP = r"(?:[ \t\f]|\\(?:\r\n?|\n))+"
_HEADER = re.compile(rf"(?:async{_GAP})?(?:class|def){_GAP}(?P<name>[^ \t\f\\(:\[]+)")


def _identifier(value: object) -> bool:
    return type(value) is str and value.isidentifier() and not keyword.iskeyword(value)


def _valid_query(*, path, revision, name, max_bytes, max_results, class_name=None) -> bool:
    return (type(path) is str and len(path) <= 4096 and path.endswith(".py")
            and type(revision) is str and re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is not None
            and _identifier(name) and (class_name is None or _identifier(class_name))
            and type(max_bytes) is int and 1 <= max_bytes <= MAX_BYTES
            and type(max_results) is int and 1 <= max_results <= MAX_RESULTS)


def _in_scope(owner: ast.AST):
    """Cross control-flow suites, but stop at each new lexical scope."""
    pending = list(ast.iter_child_nodes(owner))
    while pending:
        node = pending.pop()
        if type(node) in _KINDS:
            yield node
        else:
            pending.extend(ast.iter_child_nodes(node))


def _declarations(text: str, name: str, class_name: str | None):
    """Use parser positions for declarations, not the AST's normalized names.

    Only ASCII indentation can precede a declaration keyword on its line, so
    its UTF-8 column also counts characters. Keep the original physical line
    starts, including a possible BOM and any explicit header line joins.
    """
    source = text.removeprefix("\ufeff")
    module = ast.parse(source)
    starts = [len(text) - len(source)]
    starts.extend(newline.end() for newline in _NEWLINE.finditer(text))

    def header_of(node):
        header = _HEADER.match(text, starts[node.lineno - 1] + node.col_offset)
        if header is None:
            raise ValueError("unrecognized declaration header")
        return header

    if class_name is None:
        declarations = (node for node in ast.walk(module) if type(node) in _KINDS)
    else:
        declarations = (method for owner in _in_scope(module)
                        if isinstance(owner, ast.ClassDef) and header_of(owner)["name"] == class_name
                        for method in _in_scope(owner) if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)))
    for node in sorted(declarations, key=lambda item: item.lineno):
        start, end = header_of(node).span("name")
        if text[start:end] == name:
            hit = {"kind": _KINDS[type(node)], "name": name, "line": bisect_right(starts, start),
                   "start": start, "end": end}
            if class_name is not None:
                hit["class_name"] = class_name
            yield hit


def _file_error_only(result: dict) -> bool:
    error = result.get("error")
    return (result.keys() == {"error"} and isinstance(error, dict) and error.keys() == {"code", "message"}
            and all(type(value) is str and value.strip() for value in error.values()))


def _source_matches(source: object, path: str, revision: str) -> bool:
    return (isinstance(source, dict) and source.keys() == {"path", "revision", "encoding", "bytes", "characters"}
            and source["path"] == path and source["revision"] == revision and source["encoding"] == "utf-8"
            and type(source["characters"]) is int and type(source["bytes"]) is int
            and 0 <= source["characters"] <= source["bytes"])


def _verified_text(read: dict, source: dict, max_bytes: int) -> str | None:
    receipt = read.get("source")
    text = read.get("text")
    if not (read.keys() == {"kind", "source", "start", "end", "selected_bytes", "text"}
            and read["kind"] == "evidence" and _source_matches(receipt, source["path"], source["revision"])
            and receipt["characters"] == source["characters"] and receipt["bytes"] == source["bytes"]
            and type(read.get("start")) is int and read["start"] == 0
            and type(read.get("end")) is int and read["end"] == source["characters"]
            and type(read.get("selected_bytes")) is int and read["selected_bytes"] == source["bytes"]
            and type(text) is str and len(text) == source["characters"]):
        return None
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(raw) != source["bytes"] or len(raw) > max_bytes:
        return None
    if "sha256:" + hashlib.sha256(raw).hexdigest() != source["revision"]:
        return None
    return text


def find_python_definitions(files: ScopedFiles, *, path: str, revision: str, name: str,
                            max_bytes: int, max_results: int, class_name: str | None = None) -> dict:
    """Find literal declaration spans or return an error without partial evidence."""
    if not isinstance(files, ScopedFiles):
        raise TypeError("files must be ScopedFiles")
    if not _valid_query(path=path, revision=revision, name=name, class_name=class_name,
                        max_bytes=max_bytes, max_results=max_results):
        return {"error": {"code": "invalid_arguments",
                          "message": "Use a .py path, revision, identifier and bounded limits."}}
    stale = {"error": {"code": "stale_revision", "message": "Inspect the changed source before searching."}}
    inspected = files.inspect_file(path)
    if not isinstance(inspected, dict):
        return stale
    if "error" in inspected:
        return inspected if _file_error_only(inspected) else stale
    metadata = inspected.get("source")
    if not (inspected.keys() == {"kind", "source"} and inspected["kind"] == "file_metadata"
            and _source_matches(metadata, path, revision)):
        return stale
    source = {"path": path, "revision": revision, "encoding": "utf-8",
              "bytes": metadata["bytes"], "characters": metadata["characters"]}
    if source["bytes"] > max_bytes:
        return {"error": {"code": "read_too_large", "message": "The entire module must fit max_bytes."}}
    read = files.read_file(path, revision, 0, source["characters"], max_bytes)
    if not isinstance(read, dict):
        return stale
    if "error" in read:
        return read if _file_error_only(read) else stale
    text = _verified_text(read, source, max_bytes)
    if text is None:
        return stale
    results = []
    status = "complete"
    try:
        for declaration in _declarations(text, name, class_name):
            if len(results) == max_results:
                status = "truncated"
                break
            results.append({"path": path, "revision": revision, **declaration})
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return {"error": {"code": "invalid_python", "message": "Cannot parse the pinned Python module."}}
    return {"kind": "python_definitions", "source": source, "status": status, "results": results}


def python_definition_tool(files: ScopedFiles, *, binding: str, class_name: str | None = None) -> "WorldTool":
    """Select one read operation. Preflight never opens the proposed path."""
    from plaino.world_tools import WorldPreconditionError, WorldTool

    if not isinstance(files, ScopedFiles):
        raise TypeError("files must be ScopedFiles")
    if type(binding) is not str or not binding.strip():
        raise ValueError("select a binding for this file scope and configuration")
    if class_name is not None and not _identifier(class_name):
        raise ValueError("class_name must be a Python identifier, not a keyword")
    max_read_bytes = min(MAX_BYTES, files._max_read_bytes)

    def preflight(**arguments):
        if arguments.get("class_name") != class_name or not _valid_query(**arguments):
            raise WorldPreconditionError("invalid_arguments")
        try:
            _parts(arguments["path"])
        except _FileError as error:
            raise WorldPreconditionError(error.code) from None
        if arguments["max_bytes"] > max_read_bytes:
            raise WorldPreconditionError("read_too_large")

    def execute(**arguments):
        if arguments.get("class_name") != class_name:
            raise WorldPreconditionError("invalid_arguments")
        return find_python_definitions(files, **arguments)

    properties = {"path": {"type": "string"}, "revision": {"type": "string"},
                  "name": {"type": "string"},
                  "max_bytes": {"type": "integer", "description": f"Positive integer <= {max_read_bytes}."},
                  "max_results": {"type": "integer"}}
    operation = "Find exact def, async def or class name spans in one revision-pinned .py file."
    if class_name is not None:
        properties["class_name"] = {"type": "string", "enum": [class_name]}
        operation = "Find exact method name spans of the selected module-level class in one revision-pinned .py file."
    return WorldTool(
        name="find_python_definitions", effect="read", binding=binding,
        description=f"{operation} Positive limits: max_bytes <= {max_read_bytes}, max_results <= {MAX_RESULTS}.",
        parameters={"type": "object", "properties": properties, "required": list(properties),
                    "additionalProperties": False},
        preflight=preflight, execute=execute,
    )
