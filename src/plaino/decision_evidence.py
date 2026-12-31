"""Quote an archived user original around a recorded governing decision."""

from dataclasses import dataclass
from typing import Literal

from .context import Passage
from .evidence_store import EvidenceStore
from .governing_state import GoverningStore


@dataclass(frozen=True, slots=True)
class DecisionCitation:
    """Historical evidence, independent of the scope's current instructions."""

    scope: str
    revision: int
    key: str
    action: Literal["adopt", "revoke"]
    decision: Passage
    original: Passage


def quote_decision(
    rules: GoverningStore,
    archive: EvidenceStore,
    *,
    scope: str,
    revision: int,
    key: str,
    action: Literal["adopt", "revoke"],
    expected_sha256: str,
    max_selected_bytes: int,
    start_line: int | None = None,
    end_line: int | None = None,
    start: int | None = None,
    end: int | None = None,
) -> DecisionCitation:
    """Quote an action by inclusive lines or a half-open character range."""
    if type(revision) is not int or revision <= 0:
        raise ValueError("revision must be a positive integer")
    if type(max_selected_bytes) is not int or max_selected_bytes < 0:
        raise ValueError("max_selected_bytes must be a nonnegative integer")
    if not all(isinstance(value, str) for value in (scope, key, action, expected_sha256)):
        raise ValueError("scope, key, action and expected_sha256 must be strings")
    scope, key = str.__str__(scope), str.__str__(key)
    action, expected_sha256 = str.__str__(action), str.__str__(expected_sha256)
    if action not in ("adopt", "revoke"):
        raise ValueError("action must be 'adopt' or 'revoke'")

    authority = rules.load_revision(scope, revision)
    change = authority.history[-1]
    recorded_action = "revoke" if change.proposal is None else "adopt"
    if change.key != key or recorded_action != action:
        raise ValueError("requested key and action do not match the change at this revision")

    decision = change.decision
    if start is not None and end is not None and start_line is None and end_line is None:
        original = archive.select(
            decision.source, start=start, end=end,
            expected_sha256=expected_sha256, max_selected_bytes=max_selected_bytes,
        )
    elif start_line is not None and end_line is not None and start is None and end is None:
        original = archive.select_lines(
            decision.source, start_line=start_line, end_line=end_line,
            expected_sha256=expected_sha256, max_selected_bytes=max_selected_bytes,
        )
    else:
        raise ValueError("provide exactly one pair: start/end or start_line/end_line")
    if not original.start <= decision.start <= decision.end <= original.end:
        if start is None:
            raise ValueError("selected lines do not contain the recorded decision interval")
        raise ValueError("selected range does not contain the recorded decision interval")
    relative_start = decision.start - original.start
    relative_end = decision.end - original.start
    if original.text[relative_start:relative_end] != decision.text:
        raise ValueError("archived original disagrees with the recorded decision text")
    return DecisionCitation(
        authority.scope, change.revision, change.key, recorded_action, decision, original,
    )
