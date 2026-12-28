"""Explicit file capture and bounded historical reads from the original archive."""

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import TYPE_CHECKING

from .cancellation import CancellationToken
from .context import Record, Source
from .context_selection import MissingSourceError, StaleSourceError
from .evidence_store import EvidenceStore, ScopeDeniedError, SourceConflictError
from .file_tools import ScopedFiles, _FileError, _parts

if TYPE_CHECKING:
    from .world_tools import WorldTool


@dataclass(frozen=True, slots=True)
class FileSelection:
    """An immutable root-relative path and expected whole-file byte revision."""

    path: str
    revision: str

    def __post_init__(self) -> None:
        # Reuse ScopedFiles' portable path admission without opening a source.
        try:
            _parts(self.path)
        except _FileError as error:
            raise ValueError(error.message) from None
        if (type(self.revision) is not str
                or re.fullmatch(r"sha256:[0-9a-f]{64}", self.revision) is None):
            raise ValueError("revision must be a lowercase sha256: content revision")


class FileAcquisitionError(RuntimeError):
    """A selected path could not supply its complete, expected UTF-8 original.

    ``path`` is the admitted relative selection; ``code`` preserves scoped-file
    failures. No source body, absolute root or raw operating-system error enters
    the diagnostic. A failure returns no pins and publishes no archive batch.
    """

    def __init__(self, path: str, code: str):
        self.path = path
        self.code = code
        super().__init__(f"File acquisition failed ({code}); inspect and select explicitly again.")


def _checkpoint(cancellation: CancellationToken | None) -> None:
    if cancellation is not None:
        cancellation.checkpoint()


def _metadata(result: dict, selection: FileSelection, kind: str) -> tuple[int, int]:
    if not isinstance(result, dict):
        raise FileAcquisitionError(selection.path, "invalid_result")
    if "error" in result:
        error = result["error"]
        code = error.get("code") if isinstance(error, dict) else None
        raise FileAcquisitionError(
            selection.path, code if type(code) is str else "invalid_result",
        )
    source = result.get("source")
    if (result.get("kind") != kind or not isinstance(source, dict)
            or source.get("path") != selection.path or source.get("encoding") != "utf-8"
            or any(type(source.get(name)) is not int or source[name] < 0
                   for name in ("bytes", "characters"))):
        raise FileAcquisitionError(selection.path, "invalid_result")
    if source.get("revision") != selection.revision:
        raise FileAcquisitionError(selection.path, "stale_revision")
    return source["bytes"], source["characters"]


def acquire_files(
    files: ScopedFiles,
    archive: EvidenceStore,
    *,
    scope: str,
    selections: tuple[FileSelection, ...],
    max_files: int,
    max_archive_bytes: int,
    cancellation: CancellationToken | None = None,
) -> tuple[Source, ...]:
    """Archive one admitted batch and return its exact pins in selection order.

    Validate all configuration, labels, paths, revisions, duplicates and count
    before source acquisition. Charge strict UTF-8 bytes of all five record
    fields, including repeated metadata. Each complete original must also fit
    the supplied ScopedFiles source/read ceilings; these are never increased.

    Inspection and a single full-range read verify each caller-supplied pin.
    Rehash the captured text before one atomic EvidenceStore.archive call. Empty
    selections perform neither acquisition nor publication. Errors propagate
    without retries, partial receipts, index rebuilding or rule adoption.

    Cancellation checkpoints surround source calls and bounded accounting/hash
    chunks, ending immediately before archive admission. For interruption inside
    source calls, construct ScopedFiles with the same token. Once archive.archive
    begins, its actual acceptance result governs; no late checkpoint hides it.
    """
    if cancellation is not None and not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken or None")
    _checkpoint(cancellation)
    if not isinstance(files, ScopedFiles):
        raise TypeError("files must be ScopedFiles")
    if not isinstance(archive, EvidenceStore):
        raise TypeError("archive must be EvidenceStore")
    if (type(scope) is not str or not scope.strip()
            or any("\ud800" <= char <= "\udfff" for char in scope)):
        raise ValueError("scope must be a nonempty Unicode scalar string")
    if scope not in archive.allowed_scopes:
        raise ScopeDeniedError("destination scope is not allowed")
    for name, limit in (("max_files", max_files), ("max_archive_bytes", max_archive_bytes)):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(selections) is not tuple:
        raise TypeError("selections must be a tuple of FileSelection values")
    if len(selections) > max_files:
        raise ValueError("selections exceed max_files")
    pins = []
    paths = set()
    for selection in selections:
        _checkpoint(cancellation)
        if not isinstance(selection, FileSelection):
            raise TypeError("selections must contain FileSelection values")
        FileSelection.__post_init__(selection)
        if selection.path in paths:
            raise ValueError("duplicate selected path")
        paths.add(selection.path)
        pins.append(Source(scope, selection.path, selection.revision, "tool"))
        _checkpoint(cancellation)

    # Account for every repeated label before retaining any original body.
    remaining = max_archive_bytes
    for pin in pins:
        for label in (pin.scope, pin.key, pin.revision, pin.role):
            for start in range(0, len(label), 4096):
                _checkpoint(cancellation)
                remaining -= len(label[start:start + 4096].encode("utf-8", errors="strict"))
                if remaining < 0:
                    raise ValueError("batch exceeds max_archive_bytes")
                _checkpoint(cancellation)

    records = []
    for selection, pin in zip(selections, pins):
        _checkpoint(cancellation)
        inspected = files.inspect_file(selection.path)
        _checkpoint(cancellation)
        size, characters = _metadata(inspected, selection, "file_metadata")
        if size > remaining:
            raise ValueError("batch exceeds max_archive_bytes")
        _checkpoint(cancellation)
        captured = files.read_file(selection.path, selection.revision, 0, characters, size)
        _checkpoint(cancellation)
        read_size, read_characters = _metadata(captured, selection, "evidence")
        text = captured.get("text")
        if (type(text) is not str or len(text) != characters
                or (read_size, read_characters) != (size, characters)
                or type(captured.get("start")) is not int or captured["start"] != 0
                or type(captured.get("end")) is not int or captured["end"] != characters
                or type(captured.get("selected_bytes")) is not int
                or captured["selected_bytes"] != size):
            raise FileAcquisitionError(selection.path, "invalid_result")
        digest = hashlib.sha256()
        captured_size = 0
        try:
            for start in range(0, len(text), 4096):
                _checkpoint(cancellation)
                encoded = text[start:start + 4096].encode("utf-8", errors="strict")
                captured_size += len(encoded)
                digest.update(encoded)
                _checkpoint(cancellation)
        except UnicodeEncodeError:
            raise FileAcquisitionError(selection.path, "invalid_result") from None
        if "sha256:" + digest.hexdigest() != selection.revision:
            raise FileAcquisitionError(selection.path, "stale_revision")
        if captured_size != size:
            raise FileAcquisitionError(selection.path, "invalid_result")
        remaining -= captured_size
        records.append(Record(pin, text))

    if records:
        _checkpoint(cancellation)
        archive.archive(tuple(records))
    return tuple(pins)


def archived_line_world_tool(
    archive: EvidenceStore, *, source: Source, binding: str, max_selected_bytes: int,
) -> "WorldTool":
    """Offer one file pin to WorldTools without reading or authorizing it.

    The host must change binding when the archive or its configuration changes.
    Only WorldTools dispatch enforces a grant; the handler itself is trusted code.
    """
    from .world_tools import WorldPreconditionError, WorldTool

    if not isinstance(archive, EvidenceStore):
        raise TypeError("archive must be EvidenceStore")
    if not isinstance(source, Source):
        raise TypeError("source must be a Source")
    if source.scope not in archive.allowed_scopes:
        raise ScopeDeniedError("source scope is not allowed")
    if source.role != "tool":
        raise ValueError("a captured file must have the tool role")
    FileSelection(source.key, source.revision)
    if (type(binding) is not str or not binding.strip()
            or any("\ud800" <= char <= "\udfff" for char in binding)):
        raise ValueError("binding must be a nonempty Unicode scalar string")
    if type(max_selected_bytes) is not int or max_selected_bytes < 0:
        raise ValueError("max_selected_bytes must be a nonnegative integer")

    pin = source
    identity = asdict(pin)
    configuration = json.dumps({
        "archive": binding, "source": identity, "max_selected_bytes": max_selected_bytes,
    }, sort_keys=True, separators=(",", ":"))
    properties = {
        "source": {
            "type": "object", "additionalProperties": False, "required": list(identity),
            "properties": {name: {"type": "string", "enum": [value]}
                           for name, value in identity.items()},
        },
        "start_line": {"type": "integer"},
        "end_line": {"type": "integer"},
        "max_bytes": {"type": "integer", "description": f"UTF-8 allowance: 0 to {max_selected_bytes}."},
    }

    def preflight(*, source: dict, start_line: int, end_line: int, max_bytes: int) -> None:
        if source != identity:
            raise WorldPreconditionError("foreign_source")
        if type(start_line) is not int or type(end_line) is not int or not 1 <= start_line <= end_line:
            raise WorldPreconditionError("invalid_range")
        if type(max_bytes) is not int or not 0 <= max_bytes <= max_selected_bytes:
            raise WorldPreconditionError("invalid_allowance")

    def execute(*, source: dict, start_line: int, end_line: int, max_bytes: int) -> dict:
        preflight(source=source, start_line=start_line, end_line=end_line, max_bytes=max_bytes)
        try:
            passage = archive.select_lines(
                pin, start_line=start_line, end_line=end_line, max_selected_bytes=max_bytes,
                expected_sha256=pin.revision.removeprefix("sha256:"),
            )
        except (MissingSourceError, StaleSourceError, SourceConflictError, ScopeDeniedError):
            return {"error": {"code": "archive_unavailable"}}
        except ValueError as error:
            if error.args == ("invalid stored evidence record",):
                return {"error": {"code": "archive_unavailable"}}
            if error.args not in (("selection exceeds stored line count",),
                                  ("selection exceeds max_selected_bytes",)):
                raise
            return {"error": {"code": "selection_unavailable"}}
        return {
            "kind": "historical_evidence", "source": asdict(passage.source),
            "start": passage.start, "end": passage.end, "start_line": start_line,
            "end_line": end_line, "selected_bytes": len(passage.text.encode("utf-8")),
            "text": passage.text,
        }

    return WorldTool(
        "read_archived_lines", "Read historical file evidence by inclusive, one-based physical lines.",
        {"type": "object", "properties": properties, "required": list(properties),
         "additionalProperties": False},
        "read", configuration, preflight, execute,
    )


__all__ = ["FileAcquisitionError", "FileSelection", "acquire_files", "archived_line_world_tool"]
