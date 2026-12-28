"""Exact declaration names in one revision-pinned UTF-8 Python source."""

import ast
from bisect import bisect_right
from functools import partial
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


def _valid_query(*, path, revision, name, max_bytes, max_results) -> bool:
    return (type(path) is str and len(path) <= 4096 and path.endswith(".py")
            and type(revision) is str and re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is not None
            and type(name) is str and name.isidentifier() and not keyword.iskeyword(name)
            and type(max_bytes) is int and 1 <= max_bytes <= MAX_BYTES
            and type(max_results) is int and 1 <= max_results <= MAX_RESULTS)


def _declarations(text: str, name: str):
    """Use parser positions for declarations, not the AST's normalized names.

    Only ASCII indentation can precede a declaration keyword on its line, so
    its UTF-8 column also counts characters. Keep the original physical line
    starts, including a possible BOM and any explicit header line joins.
    """
    source = text.removeprefix("\ufeff")
    module = ast.parse(source)
    starts = [len(text) - len(source)]
    starts.extend(newline.end() for newline in _NEWLINE.finditer(text))
    declarations = (node for node in ast.walk(module) if type(node) in _KINDS)
    for node in sorted(declarations, key=lambda item: item.lineno):
        header = _HEADER.match(text, starts[node.lineno - 1] + node.col_offset)
        if header is None:
            raise ValueError("unrecognized declaration header")
        start, end = header.span("name")
        if text[start:end] == name:
            yield {"kind": _KINDS[type(node)], "name": name, "line": bisect_right(starts, start),
                   "start": start, "end": end}


def find_python_definitions(files: ScopedFiles, *, path: str, revision: str, name: str,
                            max_bytes: int, max_results: int) -> dict:
    """Find literal declaration spans or return an error without partial evidence."""
    if not isinstance(files, ScopedFiles):
        raise TypeError("files must be ScopedFiles")
    if not _valid_query(path=path, revision=revision, name=name, max_bytes=max_bytes, max_results=max_results):
        return {"error": {"code": "invalid_arguments",
                          "message": "Use a .py path, revision, identifier and bounded limits."}}
    inspected = files.inspect_file(path)
    if "error" in inspected:
        return inspected
    source = inspected["source"]
    if source["revision"] != revision:
        return {"error": {"code": "stale_revision", "message": "Inspect the changed source before searching."}}
    if source["bytes"] > max_bytes:
        return {"error": {"code": "read_too_large", "message": "The entire module must fit max_bytes."}}
    read = files.read_file(path, revision, 0, source["characters"], max_bytes)
    if "error" in read:
        return read
    results = []
    status = "complete"
    try:
        for declaration in _declarations(read["text"], name):
            if len(results) == max_results:
                status = "truncated"
                break
            results.append({"path": path, "revision": revision, **declaration})
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return {"error": {"code": "invalid_python", "message": "Cannot parse the pinned Python module."}}
    return {"kind": "python_definitions", "source": source, "status": status, "results": results}


def python_definition_tool(files: ScopedFiles, *, binding: str) -> "WorldTool":
    """Select one read operation. Preflight never opens the proposed path."""
    from plaino.world_tools import WorldPreconditionError, WorldTool

    if not isinstance(files, ScopedFiles):
        raise TypeError("files must be ScopedFiles")
    if type(binding) is not str or not binding.strip():
        raise ValueError("select a binding for this file scope and configuration")
    max_read_bytes = min(MAX_BYTES, files._max_read_bytes)

    def preflight(**arguments):
        if not _valid_query(**arguments):
            raise WorldPreconditionError("invalid_arguments")
        try:
            _parts(arguments["path"])
        except _FileError as error:
            raise WorldPreconditionError(error.code) from None
        if arguments["max_bytes"] > max_read_bytes:
            raise WorldPreconditionError("read_too_large")

    properties = {"path": {"type": "string"}, "revision": {"type": "string"},
                  "name": {"type": "string"},
                  "max_bytes": {"type": "integer", "description": f"Positive integer <= {max_read_bytes}."},
                  "max_results": {"type": "integer"}}
    return WorldTool(
        name="find_python_definitions", effect="read", binding=binding,
        description=("Find exact def, async def or class name spans in one revision-pinned .py file. "
                     f"Positive limits: max_bytes <= {max_read_bytes}, max_results <= {MAX_RESULTS}."),
        parameters={"type": "object", "properties": properties, "required": list(properties),
                    "additionalProperties": False},
        preflight=preflight, execute=partial(find_python_definitions, files),
    )
