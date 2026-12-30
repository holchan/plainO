"""Explicit, bounded source discovery and literal search with replaceable providers."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
import hashlib
import inspect
import os
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING, Protocol

from plaino.cancellation import CancellationToken

if TYPE_CHECKING:
    from plaino.tools import ToolRegistry


class ProviderUnavailable(RuntimeError):
    """A provider cannot serve this request; the caller decides what happens next."""


class _SearchError(Exception):
    def __init__(self, code: str):
        self.code = code


def _text(value: str, *, empty: bool = False) -> None:
    if (type(value) is not str or len(value) > 4096 or (not empty and not value)
            or any(0xD800 <= ord(char) <= 0xDFFF for char in value)):
        raise ValueError("Use bounded Unicode scalar strings.")


def _path(value: str) -> tuple[str, ...]:
    _text(value, empty=True)
    if value == "":
        return ()
    parts = tuple(value.split("/"))
    if any(
        part in ("", ".", "..") or part.endswith((" ", "."))
        or any(ord(char) < 32 or char in '\\:<>"|?*' for char in part)
        or re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\..*)?", part)
        for part in parts
    ):
        raise ValueError("Use ordinary root-relative paths with forward slashes.")
    return parts


def _patterns(values) -> tuple[str, ...]:
    if type(values) not in (tuple, list) or len(values) > 32:
        raise ValueError("Supply at most 32 path patterns.")
    for value in values:
        _text(value)
        if (any(ord(char) < 32 or char in '\\:<>"|' for char in value)
                or any(part in ("", ".", "..") for part in value.split("/"))):
            raise ValueError("Patterns must be root-relative, without traversal.")
    return tuple(values)


def _integer(value: int, maximum: int) -> None:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError("Limits must be positive integers within configured ceilings.")


def _anchor(value: dict | None, pins: dict[str, str]) -> tuple[str, str, int, int] | None:
    if value is None:
        return None
    if type(value) is not dict or value.keys() != {"path", "revision", "start", "end"}:
        raise ValueError("Supply a pinned match path, revision and character range.")
    path, revision = value["path"], value["revision"]
    start, end = value["start"], value["end"]
    if (type(path) is not str or type(revision) is not str or pins.get(path) != revision
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= 2**31 - 1):
        raise ValueError("Use a selected revision pin and nonempty character range.")
    return path, revision, start, end


def _identity(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}"


def _version(info: os.stat_result) -> tuple:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _kind(info: os.stat_result, directory: bool) -> None:
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise _SearchError("unsafe_path")
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise _SearchError("unsupported_file")


def _windows_open(path: Path, directory: bool) -> int:
    """Open the reparse point itself; hold ancestors against rename/delete."""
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
class SearchRequest:
    operation: str
    query: str
    path: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    max_files: int
    max_bytes: int
    max_results: int
    expected_revisions: tuple[tuple[str, str], ...] = ()
    context_chars: int = 0
    max_context_bytes: int = 0
    ignore_case: bool = False
    after_match: tuple[str, str, int, int] | None = None


class SearchProvider(Protocol):
    def execute(self, sources: "SearchSources", request: SearchRequest) -> dict:
        """Return a synchronous JSON-compatible dictionary; preserve revisions."""
        ...


class SearchSources:
    """Per-call filesystem access and accounting; providers share no mutable scan state.

    Use paths() once. Only text search may read() selected paths. Paths are validated
    again at every access. Custom providers are trusted Python extensions, not sandboxed code.
    """

    def __init__(self, root: Path, root_identity: str, request: SearchRequest,
                 max_entries: int, max_depth: int, *, cancellation: CancellationToken | None = None):
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        self._cancellation = cancellation
        self._root = root
        self._root_identity = root_identity
        self.request = request
        self._max_entries = max_entries
        self._max_depth = max_depth
        self.files = 0
        self.bytes = 0
        self.entries = 0
        self.reasons: set[str] = set()
        self.issues: list[dict] = []
        self._enumerated = False
        self._candidates: set[str] = set()
        self._pins = dict(request.expected_revisions)

    def checkpoint(self) -> None:
        """Observe host cancellation without recording stop or external outcome facts."""
        if self._cancellation is not None:
            self._cancellation.checkpoint()

    @contextmanager
    def _open(self, parts: tuple[str, ...], *, directory: bool):
        self.checkpoint()
        with ExitStack() as stack:
            current = self._root
            fd = (_windows_open(current, True) if os.name == "nt" else
                  os.open(current, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            _kind(info, True)
            if _identity(info) != self._root_identity:
                raise _SearchError("source_changed")
            parent = fd
            for index, part in enumerate(parts):
                self.checkpoint()
                child_directory = index < len(parts) - 1 or directory
                current = current / part
                if os.name == "nt":
                    child = _windows_open(current, child_directory)
                else:
                    _kind(os.stat(part, dir_fd=fd, follow_symlinks=False), child_directory)
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                    if child_directory:
                        flags |= os.O_DIRECTORY
                    child = os.open(part, flags, dir_fd=fd)
                stack.callback(os.close, child)
                _kind(os.fstat(child), child_directory)
                parent, fd = fd, child
            yield fd, parent, current

    def issue(self, path: str, code: str) -> None:
        self.issues.append({"path": path, "code": code})

    def paths(self) -> Iterator[dict]:
        """Discover regular files in lexical path order, without reading contents."""
        if self._enumerated:
            raise ValueError("Directory enumeration is single-use per request.")
        self._enumerated = True
        yield from self._walk(_path(self.request.path), 0)

    def _walk(self, parts: tuple[str, ...], depth: int) -> Iterator[dict]:
        path = "/".join(parts)
        try:
            with self._open(parts, directory=True) as (fd, _, current):
                children = []
                with os.scandir(current if os.name == "nt" else fd) as entries:
                    while True:
                        self.checkpoint()
                        try:
                            entry = next(entries)
                        except StopIteration:
                            break
                        if self.entries == self._max_entries:
                            # One excess observation proves overflow without
                            # inspecting it or publishing an OS-order prefix.
                            self.reasons.add("max_entries")
                            return
                        self.entries += 1
                        child_path = "/".join((*parts, entry.name))
                        try:
                            _path(child_path)
                            # Windows DirEntry.stat may cache zero device/inode
                            # values. Query the name without following reparse
                            # points while _open holds its ancestors in place.
                            info = (os.stat(current / entry.name, follow_symlinks=False)
                                    if os.name == "nt" else entry.stat(follow_symlinks=False))
                            is_directory = stat.S_ISDIR(info.st_mode)
                            _kind(info, is_directory)
                        except ValueError:
                            self.issue(path, "unsupported_path")
                            continue
                        except _SearchError as error:
                            self.issue(child_path, error.code)
                            continue
                        children.append((entry.name + ("/" if is_directory else ""),
                                         entry.name, info, is_directory))
            # Reopen each later access safely rather than retaining one full
            # ancestor-handle chain per recursion level or suspended iterator.
            for _, name, info, is_directory in sorted(children):
                self.checkpoint()
                child_parts = (*parts, name)
                child_path = "/".join(child_parts)
                if is_directory:
                    if depth >= self._max_depth:
                        self.reasons.add("max_depth")
                    else:
                        yield from self._walk(child_parts, depth + 1)
                else:
                    if self.files >= self.request.max_files:
                        self.reasons.add("max_files")
                        return
                    self.files += 1
                    if (any(fnmatchcase(child_path, p) for p in self.request.include)
                            and not any(fnmatchcase(child_path, p) for p in self.request.exclude)):
                        self._candidates.add(child_path)
                        yield {"path": child_path, "identity": _identity(info),
                               "scope": self._root_identity, "bytes": info.st_size,
                               "revision": None, "content_inspected": False}
                if "max_files" in self.reasons or "max_entries" in self.reasons:
                    return
        except _SearchError as error:
            self.issue(path, error.code)
        except FileNotFoundError:
            self.issue(path, "source_changed")
        except OSError:
            self.issue(path, "source_unavailable")

    def read(self, path: str) -> dict | None:
        """Read one complete UTF-8 snapshot within the remaining aggregate byte budget."""
        self.checkpoint()
        if self.request.operation != "text_search":
            raise ProviderUnavailable("Source reads require text search.")
        parts = _path(path)
        if not parts or path not in self._candidates:
            raise ValueError("Select a file yielded by this request's discovery.")
        try:
            with self._open(parts, directory=False) as (fd, parent, _):
                before = os.fstat(fd)
                if before.st_size > self.request.max_bytes - self.bytes:
                    self.reasons.add("max_bytes")
                    return None
                raw = bytearray()
                while len(raw) < before.st_size:
                    self.checkpoint()
                    chunk = os.read(fd, min(65536, before.st_size - len(raw)))
                    self.bytes += len(chunk)
                    if not chunk:
                        break
                    raw.extend(chunk)
                self.checkpoint()
                after = os.fstat(fd)
                if _version(before) != _version(after) or len(raw) != before.st_size:
                    raise _SearchError("source_changed")
                if os.name != "nt":
                    named = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                    if _version(after) != _version(named):
                        raise _SearchError("source_changed")
            revision = "sha256:" + hashlib.sha256(raw).hexdigest()
            expected = self._pins.get(path)
            if expected is not None and expected != revision:
                raise _SearchError("stale_revision")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise _SearchError("binary_file") from None
            if "\x00" in text:
                raise _SearchError("binary_file")
            return {"source": {"path": path, "scope": self._root_identity,
                               "identity": _identity(after), "revision": revision,
                               "encoding": "utf-8", "bytes": len(raw), "characters": len(text)},
                    "text": text}
        except _SearchError as error:
            self.issue(path, error.code)
        except FileNotFoundError:
            self.issue(path, "source_changed")
        except OSError:
            self.issue(path, "source_unavailable")
        return None

    def outcome(self, results: list[dict]) -> dict:
        stale = any(issue["code"] in ("source_changed", "stale_revision", "stale_match")
                    for issue in self.issues)
        unavailable = any(issue["code"] in ("source_unavailable", "unsafe_path", "unsupported_file",
                                            "unsupported_path") for issue in self.issues)
        status = ("stale" if stale else "unavailable" if unavailable else
                  "truncated" if self.reasons else "complete")
        return {"kind": self.request.operation, "status": status,
                "results": results, "limits_reached": sorted(self.reasons),
                "issues": sorted(self.issues, key=lambda issue: (issue["path"], issue["code"])),
                "files_considered": self.files,
                "bytes_read": self.bytes, "entries_considered": self.entries}


def _context_window(sources: SearchSources, text: str, start: int, end: int,
                    allowance: int) -> tuple[dict, int] | None:
    """Admit a whole strict UTF-8 window before allocating its text slice."""
    used = 0
    for index in range(start, end):
        sources.checkpoint()
        used += len(text[index].encode("utf-8", errors="strict"))
        if used > allowance:
            return None
    sources.checkpoint()
    return {"start": start, "end": end, "text": text[start:end]}, used


class StandardSearchProvider:
    """Standard-library reference provider for literal text and path search."""

    def execute(self, sources: SearchSources, request: SearchRequest) -> dict:
        results = []
        seen = set()
        context_bytes = 0
        pending = request.after_match
        pattern = re.compile(re.escape(request.query), re.IGNORECASE) if request.ignore_case else None
        for candidate in sources.paths():
            sources.checkpoint()
            path = candidate["path"]
            seen.add(path)
            if request.operation == "file_discovery":
                if request.query in path:
                    if len(results) == request.max_results:
                        sources.reasons.add("max_results")
                        break
                    results.append(candidate)
                continue
            snapshot = sources.read(path)
            if snapshot is None:
                if "max_bytes" in sources.reasons:
                    break
                if pending and path == pending[0]:
                    if {"path": path, "code": "binary_file"} in sources.issues:
                        sources.issue(path, "stale_match")
                    break
                continue
            if pending and path != pending[0]:
                continue
            start = 0
            text = snapshot["text"]
            while True:
                sources.checkpoint()
                if pattern is None:
                    start = text.find(request.query, start)
                    if start == -1:
                        break
                    end = start + len(request.query)
                else:
                    found = pattern.search(text, start)
                    if found is None:
                        break
                    start, end = found.span()
                if pending:
                    if start > pending[2]:
                        break
                    if start == pending[2] and end == pending[3]:
                        pending = None
                    start = end
                    continue
                if len(results) == request.max_results:
                    sources.reasons.add("max_results")
                    break
                match = {"source": snapshot["source"], "start": start, "end": end,
                         "text": text[start:end]}
                if request.context_chars:
                    sources.checkpoint()
                    window = _context_window(
                        sources, text, max(0, start - request.context_chars),
                        min(len(text), end + request.context_chars),
                        request.max_context_bytes - context_bytes,
                    )
                    if window is None:
                        sources.reasons.add("max_context_bytes")
                    else:
                        match["context"], charged = window
                        context_bytes += charged
                results.append(match)
                start = end
            if pending:
                sources.issue(path, "stale_match")
                break
            if "max_results" in sources.reasons:
                break
        # An absent pinned source is stale only after an otherwise exhaustive scan.
        if (not sources.reasons - {"max_context_bytes"}
                and all(issue["code"] == "binary_file" for issue in sources.issues)):
            for path, _ in request.expected_revisions:
                if path not in seen:
                    sources.issue(path, "source_changed")
        return sources.outcome(results)


class ScopedSearch:
    """Caller-selected scope and hard ceilings; construction performs no search."""

    def __init__(self, allowed_root: str | Path, *, provider: SearchProvider | None = None,
                 cancellation: CancellationToken | None = None,
                 max_files: int = 10000, max_bytes: int = 16777216,
                 max_results: int = 1000, max_entries: int = 50000, max_depth: int = 32):
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken or None")
        self._cancellation = cancellation
        try:
            for value in (max_files, max_bytes, max_results, max_entries):
                _integer(value, 2**31 - 1)
            _integer(max_depth, 128)
            root = Path(allowed_root).resolve(strict=True)
            info = root.stat()
            _kind(info, True)
        except (OSError, ValueError, TypeError, RuntimeError, _SearchError):
            raise ValueError("Configure an existing directory and finite positive integer ceilings.") from None
        self._root = root
        self._identity = _identity(info)
        self._ceilings = (max_files, max_bytes, max_results)
        self._max_entries = max_entries
        self._max_depth = max_depth
        self._provider = StandardSearchProvider() if provider is None else provider

    def _execute(self, operation, query, path, include, exclude, max_files, max_bytes,
                 max_results, expected_revisions, context_chars=0, max_context_bytes=0,
                 ignore_case=False, after_match=None) -> dict:
        if self._cancellation is not None:
            self._cancellation.checkpoint()
        try:
            _text(query)
            if type(ignore_case) is not bool:
                raise ValueError("ignore_case must be a boolean.")
            _path(path)
            include, exclude = _patterns(include), _patterns(exclude)
            for value, ceiling in zip((max_files, max_bytes, max_results), self._ceilings):
                _integer(value, ceiling)
            if (any(type(value) is not int or value < 0
                    for value in (context_chars, max_context_bytes))
                    or (context_chars > 0 and max_context_bytes == 0)):
                raise ValueError("Context requires nonnegative integer limits and a positive byte allowance.")
            if type(expected_revisions) is not dict or len(expected_revisions) > max_files:
                raise ValueError("Pins must map selected paths to SHA-256 revisions.")
            for pinned_path, revision in expected_revisions.items():
                if (not _path(pinned_path) or type(revision) is not str
                        or re.fullmatch(r"sha256:[0-9a-f]{64}", revision) is None
                        or (path and not pinned_path.startswith(path + "/"))
                        or not any(fnmatchcase(pinned_path, p) for p in include)
                        or any(fnmatchcase(pinned_path, p) for p in exclude)):
                    raise ValueError("Pins must belong to the selected search paths.")
            anchor = _anchor(after_match, expected_revisions)
            request = SearchRequest(operation, query, path, include, exclude, max_files,
                                    max_bytes, max_results, tuple(sorted(expected_revisions.items())),
                                    context_chars, max_context_bytes, ignore_case, anchor)
        except (ValueError, TypeError):
            return {"error": {"code": "invalid_arguments",
                              "message": "Use valid relative paths, query, filters, revision pins and finite limits."}}
        sources = SearchSources(self._root, self._identity, request, self._max_entries, self._max_depth,
                                cancellation=self._cancellation)
        sources.checkpoint()
        try:
            result = self._provider.execute(sources, request)
        except ProviderUnavailable:
            return {"status": "unavailable", "error": {"code": "provider_unavailable",
                    "message": "Search provider unavailable; choose a provider or try a new explicit request."}}
        if (inspect.isawaitable(result) or inspect.isgenerator(result)
                or inspect.isasyncgen(result) or not isinstance(result, dict)):
            # Closing a fresh native coroutine avoids an unawaited warning.
            # Closing started work can execute provider finalizers instead.
            if (inspect.iscoroutine(result)
                    and inspect.getcoroutinestate(result) == inspect.CORO_CREATED):
                result.close()
            raise TypeError("Search provider must return a synchronous dictionary.")
        sources.checkpoint()
        return result

    def discover_files(self, query: str, max_files: int, max_bytes: int, max_results: int,
                       path: str = "", include=("*",), exclude=()) -> dict:
        """Find paths by literal substring; discovery never inspects content."""
        return self._execute("file_discovery", query, path, include, exclude,
                             max_files, max_bytes, max_results, {})

    def search_text(self, query: str, max_files: int, max_bytes: int, max_results: int,
                    path: str = "", include=("*",), exclude=(), expected_revisions=None, *,
                    context_chars: int = 0, max_context_bytes: int = 0,
                    ignore_case: bool = False, after_match: dict | None = None) -> dict:
        """Find non-overlapping literal matches in complete revision-pinned snapshots."""
        return self._execute("text_search", query, path, include, exclude, max_files,
                             max_bytes, max_results, {} if expected_revisions is None else expected_revisions,
                             context_chars, max_context_bytes, ignore_case, after_match)


def register_search_tools(registry: "ToolRegistry", *, allowed_root: str | Path,
                          provider: SearchProvider | None = None,
                          cancellation: CancellationToken | None = None, **ceilings) -> ScopedSearch:
    """Atomically register both tools without calling the provider or enumerating files."""
    search = ScopedSearch(allowed_root, provider=provider, cancellation=cancellation, **ceilings)
    properties = {"query": {"type": "string"}, "path": {"type": "string"},
                  "include": {"type": "array", "items": {"type": "string"}},
                  "exclude": {"type": "array", "items": {"type": "string"}},
                  "max_files": {"type": "integer"}, "max_bytes": {"type": "integer"},
                  "max_results": {"type": "integer"}}
    required = ["query", "max_files", "max_bytes", "max_results"]
    registry.register_many([
        ("discover_files", "Discover scoped paths; filenames do not establish content evidence.",
         {"type": "object", "properties": properties, "required": required,
          "additionalProperties": False}, search.discover_files),
        ("search_text", "Search scoped UTF-8 sources; return literal ranges and exact content revisions.",
         {"type": "object", "properties": {
             **properties, "expected_revisions": {"type": "object"},
             "after_match": {
                 "type": "object", "description": "Resume after this literal match; pin its path in expected_revisions.",
                 "properties": {"path": {"type": "string"}, "revision": {"type": "string"},
                                "start": {"type": "integer"}, "end": {"type": "integer"}},
                 "required": ["path", "revision", "start", "end"], "additionalProperties": False,
             },
             "ignore_case": {"type": "boolean", "description": "Use Python Unicode case-insensitive literal matching; default false."},
             "context_chars": {"type": "integer", "description": "Nonnegative radius in Unicode characters; default 0."},
             "max_context_bytes": {"type": "integer", "description": "Nonnegative aggregate strict UTF-8 context budget; default 0."},
         },
          "required": required, "additionalProperties": False}, search.search_text),
    ])
    return search
