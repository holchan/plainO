"""Compare one published file quote with a fresh, bounded file observation."""

from dataclasses import dataclass
from pathlib import Path

from .context import Passage, Source
from .context_request import read_submitted_passage
from .file_memory import FileSelection
from .file_tools import ScopedFiles, _identity


@dataclass(frozen=True, slots=True)
class FileQuoteComparison:
    """Separate observations of the same character range, not instructions."""

    submitted: Passage
    current: Passage

    @property
    def matches(self) -> bool:
        """Compare characters, independently of whole-file revision changes."""
        return self.submitted.text == self.current.text


def _approved_files(allowed_root: str | Path, max_source_bytes: int, max_selected_bytes: int) -> ScopedFiles:
    try:
        selected = Path(allowed_root)
        identity = _identity(selected.stat())
        approved = selected.resolve(strict=True)
        resolved_identity = _identity(approved.stat())
    except (OSError, RuntimeError, TypeError, ValueError):
        raise ValueError("an existing directory root is required") from None
    if resolved_identity != identity:
        raise ValueError("directory changed while resolving the approved file quote root")

    files = ScopedFiles(approved, max_source_bytes=max_source_bytes, max_read_bytes=max_selected_bytes)
    try:
        current = files._root.resolve(strict=True)
        current_identity = _identity(current.stat())
    except (OSError, RuntimeError, ValueError):
        raise ValueError("cannot verify the approved file quote root") from None
    if not (approved.as_uri() == files._root.as_uri() == current.as_uri()
            and identity == files._root_identity == current_identity):
        raise ValueError("directory changed while configuring the approved file quote")
    return files


def compare_submitted_file_quote(
    row: dict, *, session_id: str, turn_id: str, item_index: int,
    allowed_root: str | Path, path: str, revision: str, start: int, end: int,
    max_items: int = 1024, max_envelope_bytes: int = 1048576,
    max_selected_bytes: int = 65536, max_source_bytes: int = 1048576,
) -> FileQuoteComparison | dict[str, dict[str, str]]:
    """Check a caller-pinned historical quote against the same live offsets.

    Session and turn IDs are literal, case-sensitive strings. Invalid selectors
    or mismatched provenance raise ValueError before file inspection. ScopedFiles
    failures pass through without text or retries.
    """
    pin = FileSelection(path, revision)
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("a quote requires integer offsets 0 <= start < end")
    if not isinstance(session_id, str) or not isinstance(turn_id, str):
        raise ValueError("session_id and turn_id must be strings")
    submitted = read_submitted_passage(
        row, session_id=str.__str__(session_id), turn_id=str.__str__(turn_id), item_index=item_index,
        max_items=max_items, max_envelope_bytes=max_envelope_bytes,
        max_selected_bytes=max_selected_bytes,
    )
    files = _approved_files(allowed_root, max_source_bytes, max_selected_bytes)
    scope = files._root.as_uri()
    expected = Source(scope, pin.path, pin.revision, "tool")
    if submitted.source != expected or (submitted.start, submitted.end) != (start, end):
        raise ValueError("submitted passage does not match the approved file quote")

    inspected = files.inspect_file(pin.path)
    if "error" in inspected:
        return inspected
    acquired = files.read_file(pin.path, inspected["source"]["revision"], start, end, max_selected_bytes)
    if "error" in acquired:
        return acquired
    source = acquired["source"]
    current = Passage(
        Source(scope, source["path"], source["revision"], "tool"),
        acquired["start"], acquired["end"], acquired["text"],
    )
    return FileQuoteComparison(submitted, current)
