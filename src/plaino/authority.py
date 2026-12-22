"""Pure, explicit user decisions over revision-pinned instruction proposals."""

from dataclasses import dataclass

from plaino.context import Passage, Record, select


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
    if passage.source.scope != scope:
        raise ValueError("passage scope must match authority scope")
    if not passage.text.strip():
        raise ValueError("instruction and decision passages must be nonempty")


def _user_decision(scope: str, decision: Passage) -> None:
    _local_passage(scope, decision)
    if decision.source.role != "user":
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
            if self.proposal.key != self.key:
                raise ValueError("proposal key must match change key")
            if self.proposal.scope != self.decision.source.scope:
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
            if change.proposal is None:
                if change.key not in active:
                    raise ValueError("cannot revoke an inactive instruction key")
                active.remove(change.key)
            else:
                active.add(change.key)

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
            if change.revision > revision:
                transitions.append(Transition(
                    change.revision, change.key, latest.get(change.key), change.proposal, change.decision,
                ))
            latest[change.key] = change.proposal
        return tuple(transitions)

    @property
    def current(self) -> tuple[Proposal, ...]:
        """Active proposals in first-adoption order; replacements keep position."""
        return self._active_at(self.revision)

    def _active_at(self, revision: int) -> tuple[Proposal, ...]:
        active: dict[str, Proposal] = {}
        for change in self.history[:revision]:
            if change.proposal is None:
                del active[change.key]
            else:
                active[change.key] = change.proposal
        return tuple(active.values())

    def verify_instruction_basis(self, revision: int, passages: tuple[Passage, ...]) -> None:
        """Check the exact ordered project instructions at a saved revision."""
        _revision(revision)
        if (revision > self.revision or type(passages) is not tuple
                or any(not isinstance(item, Passage) for item in passages)
                or passages != tuple(proposal.passage for proposal in self._active_at(revision))):
            raise ValueError("governing history mismatch")

    @property
    def instructions(self) -> tuple[Passage, ...]:
        """Current accepted passages, suitable for context.assemble instructions."""
        return tuple(proposal.passage for proposal in self.current)


def _authority(authority: Authority) -> None:
    if not isinstance(authority, Authority):
        raise TypeError("expected an Authority")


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
    if proposal.scope != authority.scope:
        raise ValueError("proposal scope must match authority scope")
    if proposal.revision != authority.revision:
        raise ValueError("stale authority revision; make a new proposal")
    _user_decision(authority.scope, decision)
    if not isinstance(current_record, Record):
        raise TypeError("current_record must be a Record")
    if current_record.source != proposal.passage.source:
        raise ValueError("stale or mismatched source; select the current record")
    if select(current_record, start=proposal.passage.start, end=proposal.passage.end) != proposal.passage:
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
