"""Optional pure permission decisions; authentication, storage and dispatch are external."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal


MAX_PREVIEW_ITEMS = 100
_EFFECTS = frozenset({"read", "write", "external"})
Reason = Literal[
    "granted", "no_grant", "proposal_only", "unknown_effect", "scope_mismatch",
    "not_yet_valid", "expired", "revoked", "already_used",
]


def _scalar_text(name: str, value: str) -> None:
    if any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError(f"{name} must contain only Unicode scalar values")


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    _scalar_text(name, value)


def _time(name: str, value: float) -> None:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite timestamp")


def _user(source: str) -> None:
    if source != "user":
        raise ValueError("only authenticated user input can grant or revoke permission")


@dataclass(frozen=True, slots=True)
class PermissionProposal:
    """Requested exact scope. A proposal never carries execution authority.

    Effects are 'read', 'write', 'external', or an unknown declaration (including
    None). The host derives the effect from its trusted tool definition, never
    from model-supplied arguments. Names are opaque, case-sensitive identifiers.
    All retained text must contain only Unicode scalar values.
    """

    conversation_id: str
    tool_name: str
    effect: str | None

    def __post_init__(self) -> None:
        _name("conversation_id", self.conversation_id)
        _name("tool_name", self.tool_name)
        if self.effect is not None:
            if not isinstance(self.effect, str):
                raise TypeError("effect must be a string or None")
            _scalar_text("effect", self.effect)


@dataclass(frozen=True, slots=True)
class PermissionGrant:
    """Caller-owned user authority and lifecycle snapshot, not a bearer token.

    Construct only from authenticated user input or trusted stored state. A
    source label and event ID document provenance; they do not authenticate it.
    """

    grant_id: str
    proposal: PermissionProposal
    source: str
    user_event_id: str
    granted_at: float
    expires_at: float
    one_use: bool = True
    consumed_at: float | None = None
    revoked_at: float | None = None

    def __post_init__(self) -> None:
        _name("grant_id", self.grant_id)
        _name("user_event_id", self.user_event_id)
        _user(self.source)
        if not isinstance(self.proposal, PermissionProposal):
            raise TypeError("proposal must be a PermissionProposal")
        if self.proposal.effect not in _EFFECTS:
            raise ValueError("cannot grant permission for an unknown effect")
        _time("granted_at", self.granted_at)
        _time("expires_at", self.expires_at)
        if self.expires_at <= self.granted_at:
            raise ValueError("expires_at must be later than granted_at")
        if type(self.one_use) is not bool:
            raise TypeError("one_use must be a bool")
        for field in ("consumed_at", "revoked_at"):
            timestamp = getattr(self, field)
            if timestamp is not None:
                _time(field, timestamp)
                if timestamp < self.granted_at:
                    raise ValueError(f"{field} cannot precede granted_at")
        if self.consumed_at is not None and not self.one_use:
            raise ValueError("only one-use grants can be consumed")
        if self.consumed_at is not None and self.consumed_at >= self.expires_at:
            raise ValueError("consumed_at must be earlier than expires_at")


@dataclass(frozen=True, slots=True)
class AuthorizationDecision:
    allowed: bool
    reason: Reason
    next_grant: PermissionGrant | None = None


def grant_permission(
    proposal: PermissionProposal,
    *,
    source: str,
    user_event_id: str,
    grant_id: str,
    now: float,
    expires_at: float,
    one_use: bool = True,
) -> PermissionGrant:
    """Create a grant from host-authenticated user input, without storing it."""
    return PermissionGrant(
        grant_id, proposal, source, user_event_id, now, expires_at, one_use,
    )


def revoke_permission(
    grant: PermissionGrant, *, source: str, now: float,
) -> PermissionGrant:
    """Return a revoked snapshot; repeated revocation preserves the first time."""
    if not isinstance(grant, PermissionGrant):
        raise TypeError("grant must be a PermissionGrant")
    _user(source)
    _time("now", now)
    if now < grant.granted_at:
        raise ValueError("revocation cannot precede granted_at")
    return grant if grant.revoked_at is not None else replace(grant, revoked_at=now)


def authorize(
    call: PermissionProposal,
    *,
    permission: PermissionProposal | PermissionGrant | None = None,
    now: float,
) -> AuthorizationDecision:
    """Evaluate one call against current authority; never dispatch or mutate.

    An allowed one-use decision returns a consumed next_grant. Before attempting
    the effect the host must atomically commit that transition against the current
    stored snapshot, also excluding concurrent revocation. Reusing an old snapshot
    defeats one-use enforcement. A decision is neither an attempt nor an outcome.
    """
    if not isinstance(call, PermissionProposal):
        raise TypeError("call must be a PermissionProposal")
    if permission is not None and not isinstance(permission, (PermissionProposal, PermissionGrant)):
        raise TypeError("permission must be a PermissionProposal, PermissionGrant or None")
    _time("now", now)
    grant = permission if isinstance(permission, PermissionGrant) else None

    reason: Reason
    if call.effect not in _EFFECTS:
        reason = "unknown_effect"
    elif permission is None:
        reason = "no_grant"
    elif grant is None:
        reason = "proposal_only"
    elif call != grant.proposal:
        reason = "scope_mismatch"
    elif grant.revoked_at is not None:
        reason = "revoked"
    elif grant.consumed_at is not None:
        reason = "already_used"
    elif now < grant.granted_at:
        reason = "not_yet_valid"
    elif now >= grant.expires_at:
        reason = "expired"
    else:
        if grant.one_use:
            grant = replace(grant, consumed_at=now)
        return AuthorizationDecision(True, "granted", grant)
    return AuthorizationDecision(False, reason, grant)


@dataclass(frozen=True, slots=True)
class PermissionMatch:
    """Only a unique prediction identifies a candidate for a later live claim."""

    status: Literal["unique", "no_match", "ambiguous"]
    grant_id: str | None = None
    revision: int | None = None


_GrantSnapshot = tuple[PermissionGrant, int]


def _preview_limit(name, items):
    if type(items) not in (list, tuple):
        raise TypeError(f"{name} must be a list or tuple")
    if len(items) > MAX_PREVIEW_ITEMS:
        raise ValueError(f"{name} exceed the preview limit of {MAX_PREVIEW_ITEMS}")


def _inventory(grants) -> dict[str, _GrantSnapshot]:
    _preview_limit("grants", grants)
    current = {}
    for pair in grants:
        if type(pair) is not tuple or len(pair) != 2:
            raise TypeError("each grant must be a (PermissionGrant, revision) tuple")
        grant, revision = pair
        if not isinstance(grant, PermissionGrant):
            raise TypeError("each snapshot must contain a PermissionGrant")
        if type(revision) is not int or revision <= 0:
            raise ValueError("grant revision must be a positive integer")
        if grant.grant_id in current:
            raise ValueError("duplicate grant_id in match snapshots")
        current[grant.grant_id] = pair
    return current


def _match(call, current, now) -> PermissionMatch:
    eligible = []
    for grant, revision in current.values():
        if authorize(call, permission=grant, now=now).allowed:
            eligible.append((grant.grant_id, revision))

    if not eligible:
        return PermissionMatch("no_match")
    if len(eligible) > 1:
        return PermissionMatch("ambiguous")
    return PermissionMatch("unique", *eligible[0])


def match_permission(
    call: PermissionProposal,
    grants: list[_GrantSnapshot] | tuple[_GrantSnapshot, ...],
    *,
    now: float,
) -> PermissionMatch:
    """Match one trusted operation without spending or ranking the supplied grants."""
    if not isinstance(call, PermissionProposal):
        raise TypeError("call must be a PermissionProposal")
    _time("now", now)
    return _match(call, _inventory(grants), now)


def preview_permission_matches(
    calls: list[PermissionProposal] | tuple[PermissionProposal, ...],
    grants: list[_GrantSnapshot] | tuple[_GrantSnapshot, ...],
    *,
    now: float,
) -> tuple[PermissionMatch, ...]:
    """Predict ordered matches against a complete inventory, without claiming.

    Both inputs are bounded by MAX_PREVIEW_ITEMS. Only a unique one-use
    match leaves the local pool. Revisions describe the input, not future claims.
    """
    _time("now", now)
    _preview_limit("calls", calls)
    current = _inventory(grants)
    matches = []
    for call in calls:
        if type(call) is not PermissionProposal:
            raise TypeError("each call must be a PermissionProposal")
        match = _match(call, current, now)
        matches.append(match)
        if match.grant_id is not None and current[match.grant_id][0].one_use:
            del current[match.grant_id]
    return tuple(matches)


@dataclass(frozen=True, slots=True)
class PermissionPreview:
    """Ordered predictions without authority to dispatch."""

    reasons: tuple[Reason, ...]

    @property
    def all_allowed(self) -> bool:
        return all(reason == "granted" for reason in self.reasons)


_PreviewCall = tuple[PermissionProposal, str]


def preview_permissions(
    calls: list[_PreviewCall] | tuple[_PreviewCall, ...],
    grants: list[PermissionGrant] | tuple[PermissionGrant, ...],
    *,
    now: float,
) -> PermissionPreview:
    """Simulate ordered calls at one time using only local grant transitions.

    Each input accepts up to MAX_PREVIEW_ITEMS entries. The host must still
    admit each call atomically against current authority before dispatch.
    """
    _time("now", now)
    _preview_limit("calls", calls)
    _preview_limit("grants", grants)

    current: dict[str, PermissionGrant] = {}
    for grant in grants:
        if not isinstance(grant, PermissionGrant):
            raise TypeError("grants must contain PermissionGrant snapshots")
        if grant.grant_id in current:
            raise ValueError("duplicate grant_id in preview")
        current[grant.grant_id] = grant

    reasons: list[Reason] = []
    for pair in calls:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("each call must be a (PermissionProposal, grant_id) tuple")
        call, grant_id = pair
        _name("grant_id", grant_id)
        decision = authorize(call, permission=current.get(grant_id), now=now)
        reasons.append(decision.reason)
        if decision.next_grant is not None:
            current[grant_id] = decision.next_grant
    return PermissionPreview(tuple(reasons))
