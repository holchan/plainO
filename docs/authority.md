# Governing instructions and evidence

`plaino.authority` records explicit user adoption and revocation as immutable
Python values. Selecting text, proposing an instruction, assembling evidence or
summarizing a conversation does not change the governing instructions. Raw
`Record` values remain in the caller's evidence archive; authority retains exact
`Passage` references, including original scope, source key, revision, role and
offsets. It does not rewrite an assistant suggestion as user-origin text.

## Example

The caller invokes adoption only after an explicit user action. Here the user
adopts a suggestion, then supersedes it with a correction:

```python
from plaino.authority import Authority, adopt, propose, revoke
from plaino.context import Record, Source, assemble, select

def passage(record):
    return select(record, start=0, end=len(record.text))

suggestion = Record(Source("catalogue", "suggestion", "1", "assistant"),
                    "Publish drafts.")
approval = Record(Source("catalogue", "approval", "1", "user"),
                  "Adopt the publishing suggestion.")
correction = Record(Source("catalogue", "correction", "1", "user"),
                    "Keep drafts private.")
removal = Record(Source("catalogue", "removal", "1", "user"),
                 "Remove the storage instruction.")
originals = (suggestion, approval, correction, removal)

empty = Authority("catalogue")
candidate = propose(empty, "storage", passage(suggestion))
assert empty.instructions == ()  # Previewing has no governing effect.
public = adopt(empty, candidate, decision=passage(approval), current_record=suggestion)
private = adopt(public, propose(public, "storage", passage(correction)),
                decision=passage(correction), current_record=correction)

context = assemble(private.scope, instructions=private.instructions,
                   selected=[passage(suggestion)], max_items=2, max_bytes=100)
assert [(item.kind, item.passage.text) for item in context] == [
    ("instruction", "Keep drafts private."), ("evidence", "Publish drafts."),
]
removed = revoke(private, "storage", decision=passage(removal), expected_revision=2)
assert removed.instructions == ()
assert len(removed.history) == 3
replacement, revocation = removed.changes_since(public.revision)
assert replacement.previous == candidate
assert replacement.resulting == revocation.previous
assert revocation.resulting is None
assert revocation.decision == passage(removal)
assert public.instructions[0].source.role == "assistant"
assert originals[0].text == "Publish drafts."
```

## API and revision rules

- `Authority(scope, history=())` owns one scope's accepted decision history.
  `revision` starts at zero and increases once per accepted change. `current`
  returns active `Proposal` values; `instructions` returns their passages for
  the existing `context.assemble` function. Both are derived tuples.
- `propose(authority, key, passage)` returns
  `Proposal(scope, revision, key, passage)` pinned to that authority revision.
  The key names an instruction slot, independent of the original source key.
  Slots use literal Unicode text, even when a Python host supplies a `str`
  subclass with custom equality or hashing. `python` and `Python` are distinct;
  no case folding or Unicode normalization merges slots. Proposal/change
  consistency, history validation, active instructions and transitions all use
  that exact spelling. With only `python` active, withdrawing `Python` rejects
  an inactive key without advancing the revision or writing store history. With
  both active, withdrawing `Python` keeps `python`, including after reopening
  the governing store or continuing a saved CLI conversation.
  The passage must be nonblank and local to the authority's scope. Any origin
  role can supply a candidate. A proposal changes neither history nor instructions.
- `adopt(authority, proposal, decision=..., current_record=...)` returns a new
  authority. The decision must be a nonblank, same-scope `Passage` with origin
  role exactly `user`. The proposal must match the scope and current authority
  revision. The supplied current `Record` must match the proposal's entire
  `Source` identity (scope, key, revision and role) and selected text at the
  original half-open character range. Both sides use literal Unicode text,
  regardless of a host string's equality rules. Characters outside the range
  are not compared. An adoption replaces the active instruction with the same
  key, retaining the old adoption in history. First-adoption order is preserved
  when replacing a key.
- `revoke(authority, key, decision=..., expected_revision=...)` returns a new
  authority after checking a same-scope user decision, exact authority revision
  and an active key. Revocation removes that instruction; it never revives an
  older instruction. Adopting a revoked key again places it last.
- `Change(revision, key, decision, proposal=None)` records an accepted change.
  A present proposal means adoption; `None` means revocation. The full tuple of
  changes retains user decision references and superseded proposals. Rebuilding
  `Authority(scope, history)` checks contiguous revisions, scope, proposal/key
  consistency and revocation of active keys. It does not reauthenticate history.

The authority, proposal, candidate passage and decision must name the same
project in literal Unicode text. The decision role must be exactly `user`.
Matching `str` subclasses work, but custom equality, case folding and Unicode
normalization cannot make `Catalogue` count as `catalogue` or `USER` as `user`.
Another project's material can still be selected as evidence.

If a decision has the wrong scope or role, `adopt` and `revoke` raise
`ValueError` without advancing the revision. `GoverningStore` keeps the draft
and prior changes intact, so saved chat can continue with the last valid rule.
Obtain a new user decision for the exact project. If the revision and source
are still current, resubmit it at the same expected revision. This does not
repair previously stored invalid history.

Authority revisions are nonnegative integers; source revisions remain opaque
strings. No lexical or numeric source revision ordering is inferred. For example,
`R1` cannot stand in for `r1` even if the selected text is identical. The store
keeps the draft and the last accepted rule; reopening chat does not adopt the
draft. An unrelated accepted change also makes outstanding proposals stale.
Reload the authority, select the passage from the current record, and make a
new proposal (with a new ID if storing it). Obtain a fresh user decision before
adopting it. Do not automatically reuse an old approval after rejection.

Invalid values or preconditions raise `TypeError` or `ValueError`; no new authority
is returned and previous values remain unchanged. Unknown or repeated revocations
fail. These operations perform no I/O, persistence, model call or external effect.
They do not record failed attempts; callers may retain those separately.

## Check the instructions behind a saved turn

Load one current snapshot and check the ordered tuple of project `Passage`
values retained with the earlier submission, excluding invocation-only text:

```python
authority = GoverningStore(path, read_only=True).load(scope)
authority.verify_instruction_basis(saved_revision, saved_passages)
next_instructions = authority.instructions
```

The check returns `None` if the active instructions at that history prefix
match exactly, including source scope, key, revision, role, original character
offsets and literal text. The same literal comparison applies to both saved
and accepted passages, even for `str` subclasses. Revision zero expects `()`.
An invalid or future revision or mismatched tuple raises `ValueError` without
quoting the input.
Verification neither adopts nor restores anything. Later corrections and
revocations apply to `next_instructions`.

This is a local continuity check, not file authentication or a comparison of
every decision. Two histories with the same ordered active passages at the
checked revision are indistinguishable, even if earlier decisions differ.

## Compare with a retained review

When the decisions themselves matter, keep the `Authority` you reviewed
independently of the project file. On return, compare before deciding whether
to send anything:

```python
current = GoverningStore(path, read_only=True).load(scope)
report = current.compare_history(reviewed)
if report.relation == "diverged":
    print("First different decision:", report.common_revision + 1)
```

The frozen `HistoryComparison` reports the longest matching prefix of accepted
changes as `common_revision` (zero if none). Relative to `reviewed`, `current`
is `identical` for equal histories, `extended` if it adds decisions to that
prefix without losing any reviewed decisions, `behind` if it is a strict
prefix of the review, or `diverged` if both sides have changes after the split.
`reviewed_tail` and `current_tail` are each snapshot's `changes_since` tuple
at the common revision, preserving original positions and before/after proposals.

Comparison includes instruction keys, revisions, adoption versus revocation,
and exact proposal and user decision passages (source identity, role, offsets
and literal text). All strings are compared case-sensitively by their exact
contents, even when a caller's string subclass defines custom equality.
Both histories must be plain tuples: a tuple subclass could hide a revocation
when iterated while still counting it in the snapshot's revision.
Different approvals for the same Python 3.13 rule diverge
even if both projects later adopt the same Python 3.14 correction. Malformed
snapshots or different literal scopes raise `TypeError` or `ValueError`.

This pure query does not authenticate files, verify whole original records or
storage IDs, merge branches, adopt rules, infer consent or authorize a send.
Reloading both sides from a replaced file, even with `load_revision`, cannot
recover the prior lineage. The CLI still checks only the saved instruction
basis; the host owns any additional review and the decision to continue.

## Explain changes since a saved turn

Save the project's authority revision with the turn. On return, reload the same
project using `authority = store.load(scope)` on your `GoverningStore` instance.
Call `authority.changes_since(saved_revision)` to see what changed.
The immutable tuple contains one frozen `Transition` for each accepted decision
after that revision, in increasing revision order. For example, if revision 1
adopted Python 3.13, a switch to Python 3.14, revocation and re-adoption produce
three entries at revisions 2, 3 and 4, even though the final rule matches revision 2.

Each entry gives the change `revision`, instruction `key`, `previous` and
`resulting` proposals for that key, and the exact user `decision` passage with
its original source and offsets. `previous` is `None` for a newly adopted or
re-adopted key. `resulting` is `None` for revocation. Proposals retain the
authority revision at which they were made and their original passage roles.

Pass `0` for all decisions or the snapshot's current revision for `()`.
Booleans, other non-integers, negative and future revisions raise `ValueError`.
The query reads only this snapshot's validated history. The caller must match
the saved turn to the same project and lineage. Use `authority.instructions`
for the next request so historical decisions stay out of governing context.

## Retained text boundary

Authority scope, proposal scope and key, change key, instruction and decision
text, and every retained `Source` field must contain only Unicode scalar values.
Constructors, proposal/adoption/revocation operations and history reconstruction
reject surrogate code units with the fixed, payload-free `ValueError` diagnostic
`authority strings must contain only Unicode scalar values`. No encoding error
containing caller text is chained. Rejection returns no new value and leaves the
previous revision, instructions and complete history unchanged. A valid action
can still use that original authority revision, subject to the usual freshness
and explicit user decision checks.

Validation preserves supplementary characters, combining sequences and literal
backslash-u text exactly; it does not normalize, replace or repair text. History
reconstruction checks superseded and revoked passages as well as current ones.
These checks make retained text portable to `context.assemble` and
`prepare_context_request`; their independent budgets and request rules still apply.

Only retained text is validated here. An otherwise valid selected passage can be
proposed and adopted even if its `current_record` contains surrogate code units
outside that selection. Adoption still checks the exact source identity, offsets
and selected text against that record. The full original remains caller-owned
and is never rewritten. An archive that stores full originals may impose a
stricter boundary of its own.

## Caller responsibilities and limits

The caller owns original evidence, source freshness, user authentication, and the
meaning of an explicit adoption action. A `user` role label is necessary for a
decision but cannot prove consent: a historical user quote is still evidence
until the caller explicitly invokes adoption. Tool output claiming user approval,
assistant brainstorms and generated summaries cannot themselves serve as user
decision passages. This module does not infer intent from text or detect malicious
instructions inside quotes. Deliberate user adoption can accept a passage of any
origin role; selection or summarization alone never does so.

Supply the actual current record at adoption, not an archived record merely to
make validation pass. No archive is consulted implicitly. Constructed `Passage`
and history values are caller assertions, not signed provenance. A summary has
its own source; there is no automatic summary-to-original provenance mapping.
Keep its supporting evidence separately and adopt its exact text only deliberately.

Revisions apply within one caller-owned authority lineage. Two independent
branches can have the same scope and revision. These pure values do not coordinate
concurrent writers, merge branches or provide a database compare-and-set. A shared
owner must atomically publish/check its current snapshot, retain original records
and accepted history, and recheck current authority before consequential work.
History is retained in full; updates validate it and allocate a new tuple, so
cost grows with accepted changes. No automatic history pruning is implemented.

Cross-scope evidence still uses `context.assemble(selected=...)`; it cannot be
adopted as a local instruction directly. A user can author a new local instruction
with a separate explicit decision and retain the foreign original as evidence.
Instruction keys do not implement semantic conflict resolution between different
keys. Context budgeting and provider role mapping remain the responsibility of
their existing boundaries; this API does not create a provider request or promise
that a model will obey the distinction.

Run the focused behavioral checks from the repository root with the configured
Python test environment:
`python -m pytest tests/test_authority.py tests/test_context.py tests/test_context_request.py tests/test_governing_state.py -q -o pythonpath=src`.
