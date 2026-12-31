"""Explicit single-file edits with revision checks and observed publication."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from threading import Lock
from typing import Callable, Protocol, TYPE_CHECKING
from uuid import uuid4

from plaino.cancellation import CancellationRequested, CancellationToken

if TYPE_CHECKING:
    from plaino.session import ToolObservations
    from plaino.tools import ToolRegistry
    from plaino.world_tools import WorldTool


class PatchProvider(Protocol):
    """Synchronous, JSON-valued operations; authorization belongs to the caller."""

    def inspect_edit_file(self, path: str) -> dict: ...

    def preview_edit(self, operation_id: str, path: str, identity: str,
                     revision: str, edits: list[dict]) -> dict: ...

    def apply_edit(self, operation_id: str, path: str, identity: str,
                   revision: str, edits: list[dict]) -> dict: ...

    def readback_edit(self, operation_id: str) -> dict: ...


class _Rejected(Exception):
    def __init__(self, code: str):
        self.code = code


def _revision(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _utf8_size(text: str, cancellation: CancellationToken | None = None) -> int:
    # Each slice and its strict UTF-8 encoding use at most 16 KiB of payload.
    # Validate the entire edit even after overflow so a later surrogate still
    # reports invalid_encoding, as complete encoding did before chunking.
    total = 0
    for start in range(0, len(text), 4096):
        if cancellation is not None:
            cancellation.checkpoint()
        total += len(text[start:start + 4096].encode("utf-8"))
    return total


def _identity(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}"


def _version(info: os.stat_result) -> tuple:
    return (_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _kind(info: os.stat_result, directory: bool) -> None:
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))):
        raise _Rejected("unsafe_path")


def _parts(path: str) -> tuple[str, ...]:
    if (type(path) is not str or not path or len(path) > 4096
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF
                   or c in '\\:<>"|?*' for c in path)):
        raise _Rejected("invalid_path")
    parts = tuple(path.split("/"))
    if any(p in ("", ".", "..") or p.endswith((" ", "."))
           or p.lower().startswith(".plaino-patch")
           or re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\..*)?", p)
           for p in parts):
        raise _Rejected("invalid_path")
    return parts


def _windows_open(path: Path, directory: bool) -> int:
    # Pin directories against rename. Leaf handles also deny writes until closed.
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(str(path), 0x80 if directory else 0x80000000,
                    0x3 if directory else 0x1, None, 3, 0x02200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise


@dataclass(frozen=True)
class _Snapshot:
    raw: bytes
    text: str
    info: os.stat_result

    def source(self, path: str) -> dict:
        return {"path": path, "identity": _identity(self.info),
                "revision": _revision(self.raw), "encoding": "utf-8",
                "bytes": len(self.raw), "characters": len(self.text)}


@dataclass
class _Directory:
    path: Path
    fd: int

    def options(self) -> dict:
        return {} if os.name == "nt" else {"dir_fd": self.fd}

    def name(self, name: str):
        return self.path / name if os.name == "nt" else name

    def unlink(self, name: str) -> None:
        os.unlink(self.name(name), **self.options())


_MESSAGES = {
    "invalid_path": "Use an ordinary root-relative path with forward slashes, without traversal or reserved names.",
    "unsafe_path": "Only regular files through ordinary directories are supported; links and reparse points are rejected.",
    "root_changed": "Configured root identity changed; configure a new provider.",
    "invalid_arguments": "Supply an operation ID, file identity, SHA-256 revision and explicit edits within the configured limits.",
    "invalid_encoding": "Source and replacement text must be valid UTF-8 without normalization.",
    "source_too_large": "Source or complete result exceeds the configured byte limit.",
    "source_changed": "Source changed during preparation; inspect and prepare a new operation.",
    "stale_identity": "File identity differs; inspect and prepare a new operation.",
    "stale_revision": "Source bytes differ; inspect and prepare a new operation.",
    "invalid_range": "Each half-open character range must be in bounds and match its expected text.",
    "overlapping_edits": "Overlapping ranges or edits sharing a start offset are ambiguous and rejected.",
    "busy": "Another cooperating writer holds the root lock; reconcile abandoned work before removing a stale lock.",
    "read_only_target": "Windows read-only targets cannot be replaced; inspect current permissions before authorizing a new operation.",
    "file_unavailable": "Cannot safely access the selected file or stage the replacement.",
    "publication_unknown": "Publication may have occurred. Read back this operation before any potentially duplicate continuation.",
    "operation_consumed": "Operation ID was already attempted. Read back its outcome; do not replay it.",
    "readback_required": "Read back the unresolved operation before authorizing another edit through this provider.",
    "operation_conflict": "Operation ID is bound to different inputs; do not reuse it.",
    "operation_unknown": "No retained attempt exists for this operation. Inspect the file and reconcile caller-owned evidence.",
    "operation_limit": "Retained operation limit reached; reconcile and retain evidence before replacing the provider.",
    "invalid_plan": "Supply a matching exact request and complete preview with valid original and planned byte revisions.",
    "cancelled": "Cancellation was observed before replacement; inspect current state and authorize a new operation ID to continue.",
}


def _failure(code: str, *, status: str = "rejected", **details) -> dict:
    return {"status": status, "error": {"code": code, "message": _MESSAGES[code]}, **details}


@contextmanager
def _handle(fd: int, resource: str):
    # Preserve an observed stop, not merely a token requested during cleanup.
    # In particular, close failures after replacement must still report unknown.
    cancellation = None
    try:
        yield
    except CancellationRequested as error:
        cancellation = error
        raise
    finally:
        try:
            os.close(fd)
        except OSError as error:
            if cancellation is None:
                raise
            cancellation.add_note(
                f"Could not close {resource} handle ({type(error).__name__}); handle release is unconfirmed.")


class LocalPatchProvider:
    """Bounded UTF-8 pathname replacement, with a cooperating root writer lock.

    Attempts are retained only in this instance. This is neither durable dedupe
    nor a filesystem compare-and-set against uncontrolled writers. See the guide.
    """

    def __init__(self, allowed_root: str | Path, *, max_source_bytes: int = 1048576,
                 max_result_bytes: int = 1048576, max_edits: int = 128,
                 max_operations: int = 1024, cancellation: CancellationToken | None = None):
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        if any(type(n) is not int or n < 1 for n in
               (max_source_bytes, max_result_bytes, max_edits, max_operations)):
            raise ValueError("Limits must be positive integers.")
        try:
            self._root = Path(allowed_root).resolve(strict=True)
            info = self._root.stat()
            _kind(info, True)
        except (OSError, ValueError, TypeError, RuntimeError, _Rejected):
            raise ValueError("An existing directory root is required.") from None
        self._root_identity = _identity(info)
        self._max_source_bytes = max_source_bytes
        self._max_result_bytes = max_result_bytes
        self._max_edits = max_edits
        self._max_operations = max_operations
        self._attempts: dict[str, dict] = {}
        self._mutex = Lock()
        self._cancellation = cancellation

    def _checkpoint(self) -> None:
        if self._cancellation is not None:
            self._cancellation.checkpoint()

    @contextmanager
    def _directories(self, parts: tuple[str, ...]):
        with ExitStack() as stack:
            current = self._root
            fd = (_windows_open(current, True) if os.name == "nt" else
                  os.open(current, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
            stack.enter_context(_handle(fd, "directory"))
            info = os.fstat(fd)
            _kind(info, True)
            if _identity(info) != self._root_identity:
                raise _Rejected("root_changed")
            root = _Directory(current, fd)
            for part in parts[:-1]:
                current = current / part
                fd = (_windows_open(current, True) if os.name == "nt" else
                      os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd))
                stack.enter_context(_handle(fd, "directory"))
                _kind(os.fstat(fd), True)
            yield root, _Directory(current, fd)

    def _snapshot(self, directory: _Directory, name: str, *, limit: int,
                  cancellable: bool = True) -> _Snapshot:
        if cancellable:
            self._checkpoint()
        _kind(os.stat(directory.name(name), follow_symlinks=False, **directory.options()), False)
        fd = (_windows_open(directory.path / name, False) if os.name == "nt" else
              os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory.fd))
        with _handle(fd, "source"):
            before = os.fstat(fd)
            _kind(before, False)
            if before.st_size > limit:
                raise _Rejected("source_too_large")
            data = bytearray()
            while len(data) <= limit:
                if cancellable:
                    self._checkpoint()
                chunk = os.read(fd, min(65536, limit + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            if len(data) > limit:
                raise _Rejected("source_too_large")
            after = os.fstat(fd)
            if _version(before) != _version(after):
                raise _Rejected("source_changed")
            if os.name != "nt":
                named = os.stat(name, dir_fd=directory.fd, follow_symlinks=False)
                if _version(after) != _version(named):
                    raise _Rejected("source_changed")
        if cancellable:
            self._checkpoint()
        raw = bytes(data)
        try:
            return _Snapshot(raw, raw.decode("utf-8"), after)
        except UnicodeDecodeError:
            raise _Rejected("invalid_encoding") from None

    @contextmanager
    def _writer(self, root: _Directory):
        lock_name = ".plaino-patch.lock"
        self._checkpoint()
        try:
            os.mkdir(root.name(lock_name), **root.options())
        except FileExistsError:
            raise _Rejected("busy") from None
        cancellation = None
        try:
            yield
        except CancellationRequested as error:
            cancellation = error
            raise
        finally:
            try:
                os.rmdir(root.name(lock_name), **root.options())
            except OSError as error:
                if cancellation is None:
                    raise
                cancellation.add_note(
                    f"Could not remove writer lock ({type(error).__name__}); manual cleanup is required.")

    def inspect_edit_file(self, path: str) -> dict:
        """Read source metadata; do not write or acquire a writer lock."""
        self._checkpoint()
        try:
            parts = _parts(path)
            with self._directories(parts) as (_, directory):
                snapshot = self._snapshot(directory, parts[-1], limit=self._max_source_bytes)
            return {"status": "inspected", "source": snapshot.source(path)}
        except _Rejected as error:
            return _failure(error.code)
        except OSError:
            return _failure("file_unavailable")

    def _request(self, operation_id, path, identity, revision, edits, *,
                 cancellable: bool = True) -> dict:
        if cancellable:
            self._checkpoint()
        _parts(path)
        if (type(operation_id) is not str or re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", operation_id) is None
                or type(identity) is not str or len(identity) > 128
                or re.fullmatch(r"[0-9]+:[0-9]+", identity) is None
                or type(revision) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is None
                or type(edits) is not list or not 1 <= len(edits) <= self._max_edits):
            raise _Rejected("invalid_arguments")
        replacement_bytes = 0
        for edit in edits:
            if cancellable:
                self._checkpoint()
            if (type(edit) is not dict or set(edit) != {"start", "end", "expected", "replacement"}
                    or any(type(edit[k]) is not int for k in ("start", "end"))
                    or any(type(edit[k]) is not str for k in ("expected", "replacement"))):
                raise _Rejected("invalid_arguments")
            if len(edit["expected"]) > self._max_source_bytes:
                raise _Rejected("source_too_large")
            try:
                replacement_bytes += _utf8_size(
                    edit["replacement"], self._cancellation if cancellable else None)
                edit["expected"].encode("utf-8")
            except UnicodeEncodeError:
                raise _Rejected("invalid_encoding") from None
            if replacement_bytes > self._max_result_bytes:
                raise _Rejected("source_too_large")
        if cancellable:
            self._checkpoint()
        return {"operation_id": operation_id, "path": path, "identity": identity,
                "revision": revision, "edits": deepcopy(edits)}

    def _prepare(self, request: dict, source: _Snapshot) -> tuple[bytes, dict]:
        if request["identity"] != _identity(source.info):
            raise _Rejected("stale_identity")
        if request["revision"] != _revision(source.raw):
            raise _Rejected("stale_revision")
        edits = sorted(request["edits"], key=lambda edit: (edit["start"], edit["end"]))
        previous = None
        for edit in edits:
            self._checkpoint()
            start, end = edit["start"], edit["end"]
            if not 0 <= start <= end <= len(source.text) or source.text[start:end] != edit["expected"]:
                raise _Rejected("invalid_range")
            if previous is not None and (start < previous["end"] or start == previous["start"]):
                raise _Rejected("overlapping_edits")
            previous = edit
        chunks, cursor = [], 0
        for edit in edits:
            self._checkpoint()
            chunks.extend((source.text[cursor:edit["start"]], edit["replacement"]))
            cursor = edit["end"]
        chunks.append(source.text[cursor:])
        raw = "".join(chunks).encode("utf-8")
        self._checkpoint()
        if len(raw) > self._max_result_bytes:
            raise _Rejected("source_too_large")
        return raw, {"operation_id": request["operation_id"], "path": request["path"],
                     "old_revision": request["revision"], "new_revision": _revision(raw),
                     "edits": edits, "applied_edits": [], "requires_readback": False}

    def preview_edit(self, operation_id: str, path: str, identity: str,
                     revision: str, edits: list[dict]) -> dict:
        """Validate exact edits and return the complete result without writes."""
        try:
            request = self._request(operation_id, path, identity, revision, edits)
            parts = _parts(path)
            self._checkpoint()
            with self._directories(parts) as (_, directory):
                source = self._snapshot(directory, parts[-1], limit=self._max_source_bytes)
                raw, result = self._prepare(request, source)
            return {**result, "identity": request["identity"],
                    "status": "preview", "text": raw.decode("utf-8")}
        except _Rejected as error:
            return _failure(error.code)
        except OSError:
            return _failure("file_unavailable")

    def _retained_plan(self, request: dict, preview: dict) -> tuple[dict, str]:
        if (type(request) is not dict
                or set(request) != {"operation_id", "path", "identity", "revision", "edits"}
                or type(preview) is not dict
                or set(preview) != {"operation_id", "path", "identity", "old_revision", "new_revision",
                                    "edits", "applied_edits", "requires_readback", "status", "text"}):
            raise _Rejected("invalid_plan")
        admitted = self._request(**request, cancellable=False)
        if (preview["status"] != "preview" or preview["requires_readback"] is not False
                or type(preview["applied_edits"]) is not list or preview["applied_edits"]
                or type(preview["text"]) is not str
                or type(preview["new_revision"]) is not str
                or re.fullmatch(r"sha256:[0-9a-f]{64}", preview["new_revision"]) is None
                or any(preview[key] != admitted[key] for key in ("operation_id", "path", "identity"))
                or preview["old_revision"] != admitted["revision"]):
            raise _Rejected("invalid_plan")
        # Validate both containers before comparing them; neither is provider history.
        pinned = self._request(admitted["operation_id"], admitted["path"], admitted["identity"],
                               admitted["revision"], preview["edits"], cancellable=False)
        edits = sorted(admitted["edits"], key=lambda edit: (edit["start"], edit["end"]))
        if pinned["edits"] != edits:
            raise _Rejected("invalid_plan")
        text = preview["text"]
        try:
            size = _utf8_size(text)
        except UnicodeEncodeError:
            raise _Rejected("invalid_encoding") from None
        if size > self._max_result_bytes:
            raise _Rejected("source_too_large")
        if _revision(text.encode("utf-8")) != preview["new_revision"]:
            raise _Rejected("invalid_plan")
        # Invert the literal replacements using original offsets. This checks the
        # old hash and complete plan without needing the old file on disk.
        spans, original_cursor, result_cursor, previous_start = [], 0, 0, None
        original_size = size
        for edit in edits:
            start, end = edit["start"], edit["end"]
            if not 0 <= start <= end <= self._max_source_bytes or end - start != len(edit["expected"]):
                raise _Rejected("invalid_range")
            if start < original_cursor or start == previous_start:
                raise _Rejected("overlapping_edits")
            replacement = edit["replacement"]
            replacement_start = result_cursor + start - original_cursor
            replacement_end = replacement_start + len(replacement)
            if replacement_end > len(text) or text[replacement_start:replacement_end] != replacement:
                raise _Rejected("invalid_plan")
            original_size += _utf8_size(edit["expected"]) - _utf8_size(replacement)
            spans.append((result_cursor, replacement_start, edit["expected"]))
            original_cursor, result_cursor, previous_start = end, replacement_end, start
        if original_size > self._max_source_bytes:
            raise _Rejected("source_too_large")
        chunks = []
        for start, end, expected in spans:
            chunks.extend((text[start:end], expected))
        chunks.append(text[result_cursor:])
        if _revision("".join(chunks).encode("utf-8")) != admitted["revision"]:
            raise _Rejected("invalid_plan")
        return admitted, preview["new_revision"]

    def compare_edit(self, request: dict, preview: dict) -> dict:
        """Compare caller-retained evidence with current bytes, without adopting it.

        Matching planned bytes take precedence for no-op plans. This observation
        does not establish causality or reconcile any in-memory or durable fence.
        """
        try:
            admitted, planned_revision = self._retained_plan(request, preview)
        except _Rejected as error:
            return _failure(error.code)
        try:
            parts = _parts(admitted["path"])
            with self._directories(parts) as (_, directory):
                source = self._snapshot(directory, parts[-1], limit=max(
                    self._max_source_bytes, self._max_result_bytes),
                    cancellable=False).source(admitted["path"])
            state = ("expected" if source["revision"] == planned_revision else
                     "original" if source["revision"] == admitted["revision"]
                     and source["identity"] == admitted["identity"] else "other")
            return {"status": "comparison", "operation_id": admitted["operation_id"],
                    "path": admitted["path"], "original_identity": admitted["identity"],
                    "old_revision": admitted["revision"], "new_revision": planned_revision,
                    "observed_state": state, "source": source}
        except (_Rejected, OSError) as error:
            code = error.code if isinstance(error, _Rejected) else "file_unavailable"
            return _failure(code, status="unknown", operation_id=admitted["operation_id"])

    @contextmanager
    def _stage(self, directory: _Directory, name: str, raw: bytes, mode: int):
        self._checkpoint()
        fd = os.open(directory.name(name), os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_BINARY", 0), 0o600, **directory.options())
        cancellation = None
        try:
            with _handle(fd, "stage"):
                view = memoryview(raw)
                while view:
                    self._checkpoint()
                    count = os.write(fd, view[:65536])
                    if count <= 0:
                        raise OSError("Incomplete stage write")
                    view = view[count:]
                self._checkpoint()
                if os.name == "nt":
                    os.chmod(directory.path / name, stat.S_IMODE(mode))
                else:
                    os.fchmod(fd, stat.S_IMODE(mode))
                os.fsync(fd)
                self._checkpoint()
                identity = _identity(os.fstat(fd))
            yield identity
        except CancellationRequested as error:
            cancellation = error
            raise
        finally:
            try:
                directory.unlink(name)
            except FileNotFoundError:
                pass
            except OSError as error:
                if cancellation is None:
                    raise
                cancellation.add_note(
                    f"Could not remove stage ({type(error).__name__}); manual cleanup is required.")

    def _replace(self, directory: _Directory, stage: str, target: str) -> None:
        if os.name == "nt":
            os.replace(directory.path / stage, directory.path / target)
        else:
            os.replace(stage, target, src_dir_fd=directory.fd, dst_dir_fd=directory.fd)

    def _publish(self, request: dict) -> dict:
        parts = _parts(request["path"])
        result = {"operation_id": request["operation_id"], "applied_edits": [],
                  "requires_readback": False}
        publishing = False
        try:
            self._checkpoint()
            with self._directories(parts) as (root, directory), self._writer(root):
                source = self._snapshot(directory, parts[-1], limit=self._max_source_bytes)
                raw, result = self._prepare(request, source)
                # Windows cannot replace a read-only target. Reject before its
                # attribute can be copied to a stage that cleanup cannot unlink.
                if (os.name == "nt"
                        and source.info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY):
                    raise _Rejected("read_only_target")
                stage = ".plaino-patch-" + uuid4().hex + ".tmp"
                with self._stage(directory, stage, raw, source.info.st_mode) as stage_identity:
                    current = self._snapshot(directory, parts[-1], limit=self._max_source_bytes)
                    if current.raw != source.raw or _version(current.info) != _version(source.info):
                        raise _Rejected("source_changed")
                    # Closing the final source read handle permits Windows replacement.
                    # No OS compare-and-set spans this final check and os.replace.
                    self._checkpoint()
                    publishing = True
                    self._replace(directory, stage, parts[-1])
                    observed = self._snapshot(directory, parts[-1], limit=self._max_result_bytes,
                                              cancellable=False)
                    result["observed_source"] = observed.source(request["path"])
                    if observed.raw != raw or _identity(observed.info) != stage_identity:
                        raise _Rejected("publication_unknown")
                    result = {**result, "status": "applied", "applied_edits": result["edits"]}
            return result
        except (_Rejected, OSError, CancellationRequested) as error:
            if publishing:
                return {**result, **_failure("publication_unknown", status="unknown"),
                        "applied_edits": None, "requires_readback": True}
            if isinstance(error, CancellationRequested):
                # apply_edit owns the mutex and installed this attempt before entry.
                # Cleanup diagnostics must not replace proven prepublication stop.
                if getattr(error, "__notes__", None):
                    result["cleanup_errors"] = list(error.__notes__)
                self._attempts[request["operation_id"]]["result"] = {
                    **result, **_failure("cancelled"), "applied_edits": [],
                    "requires_readback": False}
                raise
            code = error.code if isinstance(error, _Rejected) else "file_unavailable"
            return {**result, **_failure(code), "applied_edits": []}

    def apply_edit(self, operation_id: str, path: str, identity: str,
                   revision: str, edits: list[dict]) -> dict:
        """Explicitly attempt one operation; never retry an already consumed ID."""
        with self._mutex:
            prior = self._attempts.get(operation_id) if type(operation_id) is str else None
            pending_id = next((key for key, pending in self._attempts.items()
                               if pending["result"].get("requires_readback")
                               and not pending.get("reconciled", False)), None)
            try:
                # Replay and unknown-outcome guards remain visible after a request.
                request = self._request(operation_id, path, identity, revision, edits,
                                        cancellable=prior is None and pending_id is None)
            except _Rejected as error:
                return _failure(error.code)
            if prior is not None:
                code = "operation_consumed" if request == prior["request"] else "operation_conflict"
                return _failure(code, operation_id=operation_id,
                                requires_readback=prior["result"].get("requires_readback", False)
                                and not prior.get("reconciled", False))
            if pending_id is not None:
                return _failure("readback_required", operation_id=pending_id, requires_readback=True)
            if len(self._attempts) >= self._max_operations:
                return _failure("operation_limit")
            self._checkpoint()
            # Install an unknown marker before crossing any publication boundary.
            attempt = {"request": request, "result": _failure("publication_unknown", status="unknown",
                       operation_id=operation_id, requires_readback=True)}
            self._attempts[operation_id] = attempt
            attempt["result"] = self._publish(request)
            return deepcopy(attempt["result"])

    def readback_edit(self, operation_id: str) -> dict:
        """Observe current bytes for a retained attempt; do not replay or infer causality."""
        if type(operation_id) is not str:
            return _failure("invalid_arguments")
        with self._mutex:
            attempt = self._attempts.get(operation_id)
            if attempt is None:
                return _failure("operation_unknown")
            request, result = attempt["request"], attempt["result"]
            try:
                parts = _parts(request["path"])
                with self._directories(parts) as (_, directory):
                    source = self._snapshot(directory, parts[-1], limit=max(
                        self._max_source_bytes, self._max_result_bytes),
                        cancellable=False).source(request["path"])
                state = ("expected" if source["revision"] == result.get("new_revision") else
                         "original" if source["revision"] == request["revision"]
                         and source["identity"] == request["identity"] else "other")
                attempt["reconciled"] = True
                return {"status": "readback", "operation_id": operation_id, "observed_state": state,
                        "source": source, "attempt": deepcopy(result), "requires_readback": False}
            except (_Rejected, OSError) as error:
                code = error.code if isinstance(error, _Rejected) else "file_unavailable"
                return _failure(code, status="unknown", operation_id=operation_id, requires_readback=True)


def _unique_fields(pairs: list) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return fields


def _nonempty_text(value) -> bool:
    return type(value) is str and bool(value.strip())


def _ordered_edits(edits: list) -> list:
    if type(edits) is not list or any(
        type(edit) is not dict or set(edit) != {"start", "end", "expected", "replacement"}
        or type(edit["start"]) is not int or type(edit["end"]) is not int
        or type(edit["expected"]) is not str or type(edit["replacement"]) is not str
        for edit in edits
    ):
        raise ValueError("invalid patch edits")
    return sorted(edits, key=lambda edit: (edit["start"], edit["end"]))


def _shifted_gap(unmatched: str, gap: int) -> tuple[str, int]:
    """Equality forces the gap to repeat the unmatched prefix, rotating it past the gap."""
    repeats, offset = divmod(gap, len(unmatched))
    prefix = unmatched[:offset]
    size = (repeats * _utf8_size(unmatched) if repeats else 0) + _utf8_size(prefix)
    return unmatched[offset:] + prefix, size


def _consistent_application(edits: list, observed: dict, *, same_revision: bool) -> bool:
    """Check the known spans without assuming anything about the untouched suffix."""
    if not edits:
        return False
    previous_start, cursor = -1, 0
    original = edited = ""
    known_chars = known_bytes = free_chars = 0
    for edit in edits:
        start, expected, replacement = edit["start"], edit["expected"], edit["replacement"]
        gap = start - cursor
        if gap < 0 or start == previous_start or edit["end"] - start != len(expected):
            return False
        if gap and (original or edited):
            if original:
                original, size = _shifted_gap(original, gap)
            else:
                edited, size = _shifted_gap(edited, gap)
            known_chars += gap
            known_bytes += size
        else:
            free_chars += gap
        if same_revision:
            original += expected
            edited += replacement
            overlap = min(len(original), len(edited))
            if original[:overlap] != edited[:overlap]:
                return False
            original, edited = original[overlap:], edited[overlap:]
        known_chars += len(replacement)
        known_bytes += _utf8_size(replacement)
        previous_start, cursor = start, edit["end"]

    if original or edited:
        return False
    if "characters" in observed:
        characters = observed["characters"]
        if type(characters) is not int or characters < known_chars + free_chars:
            return False
        free_chars = characters - known_chars
    if "bytes" in observed:
        byte_count = observed["bytes"]
        if type(byte_count) is not int or byte_count < known_bytes + free_chars:
            return False
        if "characters" in observed and byte_count > known_bytes + 4 * free_chars:
            return False
    return True


def _patch_settled(call: dict, result: dict) -> bool:
    try:
        if (result["type"] != "function_call_output" or not _nonempty_text(call["call_id"])
                or result["call_id"] != call["call_id"] or type(result["output"]) is not str
                or type(call["arguments"]) is not str):
            return False
        request = json.loads(call["arguments"], object_pairs_hook=_unique_fields)
        native = json.loads(result["output"], object_pairs_hook=_unique_fields)
        if (type(request) is not dict or type(native) is not dict
                or set(request) != {"operation_id", "path", "identity", "revision", "edits"}):
            return False
        operation_id, path, revision = request["operation_id"], request["path"], request["revision"]
        if (not all(_nonempty_text(value) for value in (operation_id, path, revision, request["identity"]))
                or native["operation_id"] != operation_id or native["requires_readback"] is not False
                or native.get("path", path) != path or native.get("old_revision", revision) != revision
                or native.get("identity", request["identity"]) != request["identity"]):
            return False
        edits = _ordered_edits(request["edits"])
        if "edits" in native and _ordered_edits(native["edits"]) != edits:
            return False
        new_revision = native.get("new_revision")
        if "new_revision" in native and not _nonempty_text(new_revision):
            return False
        error = native.get("error")
        if native["status"] == "rejected":
            return (type(error) is dict and _nonempty_text(error.get("code"))
                    and type(error.get("message", "")) is str
                    and error["code"] not in ("publication_unknown", "readback_required", "operation_unknown")
                    and native["applied_edits"] == []
                    and "observed_source" not in native and "observed_revision" not in native)
        if (native["status"] != "applied" or error is not None or native["old_revision"] != revision
                or not _nonempty_text(new_revision)
                or _ordered_edits(native["applied_edits"]) != edits):
            return False
        observed = native.get("observed_source", {})
        if "observed_source" in native:
            if (type(observed) is not dict or observed["revision"] != new_revision
                    or observed.get("path", path) != path
                    or ("identity" in observed and not _nonempty_text(observed["identity"]))):
                return False
            encoding = observed.get("encoding", "utf-8")
            if type(encoding) is not str or encoding.lower() not in ("utf-8", "utf8", "utf_8"):
                return False
        return (native.get("observed_revision", new_revision) == new_revision
                and _consistent_application(edits, observed, same_revision=new_revision == revision))
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def patch_turn_observer(observations: "ToolObservations") -> Callable[[dict], None]:
    """Forward native settlement to the same ToolObservations used by either runner.

    A failed started terminal retains registry completion without settling the edit.
    """
    def observe(event: dict) -> None:
        if (event.get("phase") == "completed" and event.get("handler_started") is True
                and event["call"].get("name") == "apply_edit"
                and not _patch_settled(event["call"], event.get("result"))):
            event = {**event, "phase": "failed", "registry_observation": deepcopy(event)}
        return observations(event)

    return observe


def patch_world_tool(provider: PatchProvider, *, binding: str,
                     request: dict, preview: dict) -> "WorldTool":
    """Select one reviewed replacement; current authority still belongs to the host."""
    from plaino.world_tools import WorldPreconditionError, WorldTool, _capture

    if type(binding) is not str or not binding.strip():
        raise ValueError("select a trusted patch binding revision")
    request, preview = _capture(request), _capture(preview)
    def encoded(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    try:
        if (type(request) is not dict
                or set(request) != {"operation_id", "path", "identity", "revision", "edits"}
                or not all(_nonempty_text(request[key]) for key in
                           ("operation_id", "path", "identity", "revision"))):
            raise ValueError("invalid reviewed request")
        _parts(request["path"])
        edits = _ordered_edits(request["edits"])
        if (type(preview) is not dict or preview["status"] != "preview" or preview.get("error") is not None
                or preview["requires_readback"] is not False
                or type(preview["applied_edits"]) is not list or preview["applied_edits"]
                or any(preview[key] != request[key] for key in ("operation_id", "path", "identity"))
                or preview["old_revision"] != request["revision"]
                or not _nonempty_text(preview["new_revision"])
                or _ordered_edits(preview["edits"]) != edits
                or not _consistent_application(edits, {}, same_revision=(
                    preview["new_revision"] == request["revision"]))):
            raise ValueError("invalid reviewed preview")
        for edit in edits:
            edit["expected"].encode("utf-8")
        reviewed_sizes = {}
        if "text" in preview:
            text, shift = preview["text"], 0
            if type(text) is not str:
                raise ValueError("invalid reviewed text")
            reviewed_sizes = {"characters": len(text), "bytes": _utf8_size(text)}
            for edit in edits:
                start = edit["start"] + shift
                end = start + len(edit["replacement"])
                if end > len(text) or text[start:end] != edit["replacement"]:
                    raise ValueError("contradictory reviewed text")
                shift += len(edit["replacement"]) - len(edit["expected"])
    except (KeyError, TypeError, ValueError, _Rejected):
        raise ValueError("invalid reviewed patch") from None
    pinned_request, pinned_preview = encoded(request), encoded(preview)

    def exact(arguments):
        try:
            if encoded(_capture(arguments)) == pinned_request:
                return
        except (TypeError, ValueError, RecursionError):
            pass
        raise WorldPreconditionError("unreviewed_patch") from None

    def preflight(**arguments):
        exact(arguments)
        current = provider.preview_edit(**deepcopy(request))
        try:
            if encoded(_capture(current)) == pinned_preview:
                return
        except (TypeError, ValueError, RecursionError):
            pass
        raise WorldPreconditionError("stale_patch_preview") from None

    def execute(**arguments):
        exact(arguments)
        return provider.apply_edit(**deepcopy(request))

    def settled(call, result):
        if not _patch_settled(call, result):
            return False
        arguments = json.loads(call["arguments"], object_pairs_hook=_unique_fields)
        native = json.loads(result["output"], object_pairs_hook=_unique_fields)
        if encoded(arguments) != pinned_request:
            return False
        if native["status"] == "rejected":
            return True
        observed = native.get("observed_source", {})
        return (native["new_revision"] == preview["new_revision"]
                and all(observed.get(field, size) == size for field, size in reviewed_sizes.items()))

    name, description, parameters, _ = _patch_definitions(provider)[2]
    return WorldTool(name, description, parameters, "write", binding, preflight, execute, settled=settled)


def _patch_definitions(provider: PatchProvider) -> list:
    string = {"type": "string"}
    edit = {"type": "object", "properties": {
        "start": {"type": "integer"}, "end": {"type": "integer"},
        "expected": string, "replacement": string,
    }, "required": ["start", "end", "expected", "replacement"], "additionalProperties": False}
    request = {"type": "object", "properties": {
        "operation_id": string, "path": string, "identity": string, "revision": string,
        "edits": {"type": "array", "items": edit},
    }, "required": ["operation_id", "path", "identity", "revision", "edits"], "additionalProperties": False}
    return [
        ("inspect_edit_file", "Inspect one bounded UTF-8 file's identity and byte revision.", {
            "type": "object", "properties": {"path": string}, "required": ["path"],
            "additionalProperties": False,
        }, provider.inspect_edit_file),
        ("preview_edit", "Validate explicit edits against exact identity, revision and expected ranges without writes.",
         request, provider.preview_edit),
        ("apply_edit", "Explicitly publish one authorized single-file replacement; unknown outcomes require readback.",
         request, provider.apply_edit),
        ("readback_edit", "Observe a prior operation's file without retrying its edits.", {
            "type": "object", "properties": {"operation_id": string}, "required": ["operation_id"],
            "additionalProperties": False,
        }, provider.readback_edit),
    ]


def register_patch_tools(registry: "ToolRegistry", provider: PatchProvider) -> None:
    """Register an interchangeable provider atomically; do not call its operations."""
    registry.register_many(_patch_definitions(provider))
