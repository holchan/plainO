"""Pure, explicit user decisions over revision-pinned instruction proposals."""

from dataclasses import dataclass
from typing import Literal

from plaino.context import Passage, Record, Source, select


def _unicode(value: str) -> None:
    # Check directly so encoding errors cannot retain caller text in a cause.
    if any("\ud800" <= character <= "\udfff" for character in value):
        raise ValueError("authority strings must contain only Unicode scalar values")


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _unicode(value)


def _revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("revision must be a nonnegative integer")


def _local_passage(scope: str, passage: Passage) -> None:
    if not isinstance(passage, Passage):
        raise TypeError("expected a Passage")
    _unicode(passage.text)
    for name in ("scope", "key", "revision", "role"):
        _name(f"source {name}", getattr(passage.source, name))
    if str.__str__(passage.source.scope) != str.__str__(scope):
        raise ValueError("passage scope must match authority scope")
    if not passage.text.strip():
        raise ValueError("instruction and decision passages must be nonempty")


def _user_decision(scope: str, decision: Passage) -> None:
    _local_passage(scope, decision)
    if str.__str__(decision.source.role) != "user":
        raise ValueError("decision must record an explicit user action")


@dataclass(frozen=True, slots=True)
class Proposal:
    """A candidate for one instruction key, pinned to an authority revision."""

    scope: str
    revision: int
    key: str
    passage: Passage

    def __post_init__(self) -> None:
        _name("scope", self.scope)
        _revision(self.revision)
        _name("key", self.key)
        _local_passage(self.scope, self.passage)


@dataclass(frozen=True, slots=True)
class Change:
    """An accepted adoption (proposal present) or revocation (proposal absent)."""

    revision: int
    key: str
    decision: Passage
    proposal: Proposal | None = None

    def __post_init__(self) -> None:
        _revision(self.revision)
        _name("key", self.key)
        if not isinstance(self.decision, Passage):
            raise TypeError("decision must be a Passage")
        _user_decision(self.decision.source.scope, self.decision)
        if self.proposal is not None:
            if not isinstance(self.proposal, Proposal):
                raise TypeError("proposal must be a Proposal or None")
            Proposal.__post_init__(self.proposal)
            if str.__str__(self.proposal.key) != str.__str__(self.key):
                raise ValueError("proposal key must match change key")
            if str.__str__(self.proposal.scope) != str.__str__(self.decision.source.scope):
                raise ValueError("proposal scope must match decision scope")
            if self.proposal.revision != self.revision - 1:
                raise ValueError("proposal revision must precede change revision")


@dataclass(frozen=True, slots=True)
class Transition:
    """One accepted decision and the affected key's proposals before and after it."""

    revision: int
    key: str
    previous: Proposal | None
    resulting: Proposal | None
    decision: Passage


@dataclass(frozen=True, slots=True)
class HistoryComparison:
    """Accepted decisions after the last shared revision, relative to a prior review."""

    common_revision: int
    relation: Literal["identical", "extended", "behind", "diverged"]
    reviewed_tail: tuple[Transition, ...]
    current_tail: tuple[Transition, ...]


@dataclass(frozen=True, slots=True)
class Authority:
    """One caller-owned scope's immutable decision history; no evidence archive."""

    scope: str
    history: tuple[Change, ...] = ()

    def __post_init__(self) -> None:
        _name("scope", self.scope)
        if not isinstance(self.history, tuple):
            raise TypeError("history must be a tuple of Change values")
        active: set[str] = set()
        for revision, change in enumerate(self.history, start=1):
            if not isinstance(change, Change):
                raise TypeError("history must contain Change values")
            # Recheck every retained value, including superseded instructions.
            Change.__post_init__(change)
            if change.revision != revision:
                raise ValueError("history revisions must be contiguous starting at 1")
            _user_decision(self.scope, change.decision)
            key = str.__str__(change.key)
            if change.proposal is None:
                if key not in active:
                    raise ValueError("cannot revoke an inactive instruction key")
                active.remove(key)
            else:
                active.add(key)

    @property
    def revision(self) -> int:
        return len(self.history)

    def changes_since(self, revision: int) -> tuple[Transition, ...]:
        """Return every accepted transition strictly after the given scope revision."""
        _revision(revision)
        if revision > self.revision:
            raise ValueError("revision exceeds the current authority revision")
        if revision == self.revision:
            return ()

        latest: dict[str, Proposal | None] = {}
        transitions = []
        for change in self.history:
            key = str.__str__(change.key)
            if change.revision > revision:
                transitions.append(Transition(
                    change.revision, key, latest.get(key), change.proposal, change.decision,
                ))
            latest[key] = change.proposal
        return tuple(transitions)

    def compare_history(self, reviewed: "Authority") -> HistoryComparison:
        """Compare accepted decisions, not just the instructions still active."""
        current = _literal_snapshot(self)
        reviewed = _literal_snapshot(reviewed)
        if current.scope != reviewed.scope:
            raise ValueError("authority scopes must match")

        common_revision = 0
        for change, prior in zip(current.history, reviewed.history):
            if change != prior:
                break
            common_revision += 1

        reviewed_tail = reviewed.changes_since(common_revision)
        current_tail = current.changes_since(common_revision)
        if reviewed_tail and current_tail:
            relation = "diverged"
        elif reviewed_tail:
            relation = "behind"
        elif current_tail:
            relation = "extended"
        else:
            relation = "identical"
        return HistoryComparison(common_revision, relation, reviewed_tail, current_tail)

    @property
    def current(self) -> tuple[Proposal, ...]:
        """Active proposals in first-adoption order; replacements keep position."""
        return self._active_at(self.revision)

    def _active_at(self, revision: int) -> tuple[Proposal, ...]:
        active: dict[str, Proposal] = {}
        for change in self.history[:revision]:
            key = str.__str__(change.key)
            if change.proposal is None:
                del active[key]
            else:
                active[key] = change.proposal
        return tuple(active.values())

    def verify_instruction_basis(self, revision: int, passages: tuple[Passage, ...]) -> None:
        """Check the exact ordered project instructions at a saved revision."""
        _revision(revision)
        if (revision > self.revision or type(passages) is not tuple
                or any(not isinstance(item, Passage) for item in passages)
                or tuple(map(_literal_passage, passages)) != tuple(
                    _literal_passage(proposal.passage) for proposal in self._active_at(revision))):
            raise ValueError("governing history mismatch")

    @property
    def instructions(self) -> tuple[Passage, ...]:
        """Current accepted passages, suitable for context.assemble instructions."""
        return tuple(proposal.passage for proposal in self.current)


def _authority(authority: Authority) -> None:
    if not isinstance(authority, Authority):
        raise TypeError("expected an Authority")


def _literal_source(source: Source) -> Source:
    if not isinstance(source, Source):
        raise TypeError("expected a Source")
    return Source(str.__str__(source.scope), str.__str__(source.key),
                  str.__str__(source.revision), str.__str__(source.role))


def _literal_passage(passage: Passage) -> Passage:
    if not isinstance(passage, Passage):
        raise TypeError("expected a passage with a source")
    return Passage(_literal_source(passage.source), passage.start, passage.end, str.__str__(passage.text))


def _literal_change(change: Change) -> Change:
    if not isinstance(change, Change):
        raise TypeError("expected a Change")
    proposal = change.proposal
    if proposal is not None:
        if not isinstance(proposal, Proposal):
            raise TypeError("expected a Proposal")
        proposal = Proposal(str.__str__(proposal.scope), proposal.revision, str.__str__(proposal.key),
                            _literal_passage(proposal.passage))
    return Change(change.revision, str.__str__(change.key), _literal_passage(change.decision), proposal)


def _literal_snapshot(snapshot: Authority) -> Authority:
    """Revalidate using literal strings, never caller-defined equality or hashing."""
    _authority(snapshot)
    try:
        history = snapshot.history
        if type(history) is not tuple:
            raise TypeError("expected a plain history tuple")
        changes = tuple(_literal_change(change) for change in history)
        return Authority(str.__str__(snapshot.scope), changes)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("invalid authority snapshot") from None


def propose(authority: Authority, key: str, passage: Passage) -> Proposal:
    """Capture a candidate without changing any current instruction or history."""
    _authority(authority)
    return Proposal(authority.scope, authority.revision, key, passage)


def adopt(
    authority: Authority,
    proposal: Proposal,
    *,
    decision: Passage,
    current_record: Record,
) -> Authority:
    """Record explicit user adoption, superseding the same key if active.

    The caller supplies the actual current source record at this boundary.
    Selection, role labels and source text alone never invoke this operation.
    """
    _authority(authority)
    if not isinstance(proposal, Proposal):
        raise TypeError("expected a Proposal")
    Proposal.__post_init__(proposal)
    if str.__str__(proposal.scope) != str.__str__(authority.scope):
        raise ValueError("proposal scope must match authority scope")
    if proposal.revision != authority.revision:
        raise ValueError("stale authority revision; make a new proposal")
    _user_decision(authority.scope, decision)
    if not isinstance(current_record, Record):
        raise TypeError("current_record must be a Record")
    reviewed = _literal_passage(proposal.passage)
    current = Record(_literal_source(current_record.source), str.__str__(current_record.text))
    if current.source != reviewed.source:
        raise ValueError("stale or mismatched source; select the current record")
    if select(current, start=reviewed.start, end=reviewed.end) != reviewed:
        raise ValueError("proposal passage does not match the current record")
    change = Change(authority.revision + 1, proposal.key, decision, proposal)
    return Authority(authority.scope, authority.history + (change,))


def revoke(
    authority: Authority,
    key: str,
    *,
    decision: Passage,
    expected_revision: int,
) -> Authority:
    """Record explicit user revocation without reviving superseded instructions."""
    _authority(authority)
    _revision(expected_revision)
    if expected_revision != authority.revision:
        raise ValueError("stale authority revision; inspect the current authority")
    _user_decision(authority.scope, decision)
    change = Change(authority.revision + 1, key, decision)
    return Authority(authority.scope, authority.history + (change,))
