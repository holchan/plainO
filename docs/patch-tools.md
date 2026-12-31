# Revision-checked structured edits

`plaino.patch_tools.LocalPatchProvider` previews or explicitly applies a bounded
change to one existing UTF-8 file. It works directly or through `ToolRegistry`.
The caller owns authorization, the allowed root, operation IDs, evidence retention
and decisions about continuation. Registration and preview never authorize apply.
No model call, fuzzy matching or multi-file transaction is involved.

## Direct use

Run this example in a scratch directory containing `notes.txt` with the exact
bytes `red\r\ngreen\nred`:

```python
from plaino.patch_tools import LocalPatchProvider

provider = LocalPatchProvider(".")
source = provider.inspect_edit_file("notes.txt")["source"]
request = {
    "operation_id": "change-1",
    "path": "notes.txt",
    "identity": source["identity"],
    "revision": source["revision"],
    "edits": [{"start": 0, "end": 3, "expected": "red", "replacement": "blue"}],
}
preview = provider.preview_edit(**request)
assert preview["status"] == "preview"
assert preview["text"] == "blue\r\ngreen\nred"
# Caller checks current authority before this explicit consequence.
result = provider.apply_edit(**request)
assert result["status"] == "applied"
assert result["observed_source"]["revision"] == result["new_revision"]
assert provider.readback_edit("change-1")["observed_state"] == "expected"
```

Inspection returns root-relative path, filesystem identity (`device:inode`),
SHA-256 revision of the complete original bytes, encoding, byte count and Python
Unicode character count. Identity detects replacement even when bytes match;
the hash detects changed bytes within the same file identity. Neither value is
permission. Identity is local filesystem evidence, not a permanent document ID.

Every edit requires half-open character offsets `start`, `end`, literal
`expected` text and literal `replacement` text. All offsets refer to the original
source, including its CR, LF and BOM characters. Unicode code points are counted,
not UTF-8 bytes or displayed graphemes. Every expected range must match exactly.
Repeated text is selected only by offsets; there is no search-based replacement.
Edits are sorted by original offset for reporting and application. Overlaps and
shared start offsets (including duplicate insertions) are rejected. Adjacent
ranges and insertion at a previous range's end are permitted. An empty list is
rejected. Insertions, deletions and explicit no-op replacements are supported.

The provider strictly decodes/re-encodes UTF-8 without newline translation or
Unicode normalization. A UTF-8 BOM is retained unless an edit explicitly changes
it. Other encodings and non-scalar replacement text fail visibly. Default limits
are 1 MiB source, 1 MiB complete result, 128 edits and 1024 retained attempts;
the constructor accepts positive integer overrides. Limits reject work rather
than truncating it. Preview returns the complete proposed text, old/new byte
revisions, source `identity`, ordered `edits`, and empty `applied_edits`; it writes
nothing and does not reserve the source or consume the operation ID.

Preview and apply count aggregate replacement bytes with strict UTF-8 encoding
in fixed 4096-character chunks, using less than 64 KiB of encoding scratch
independently of replacement length. An oversized replacement aggregate returns
`source_too_large` before copying request containers, looking up the target,
creating a stage or writer lock, or retaining an attempt. After shape and
expected-length checks, the complete current edit is encoding-validated before
replacement overflow is reported: a surrogate anywhere in its replacement (even
after an oversized valid prefix) or its expected text returns payload-free
`invalid_encoding`. A complete overflowing edit rejects
without examining later edits. No text is normalized, truncated or retried.

This bounds replacement-encoding scratch at request admission, not total process
memory or validation time. Caller-owned strings, upstream JSON parsing/registry
validation, expected-text encoding, admitted request copies, source snapshots,
complete result construction and retained attempt evidence are outside this
scratch guarantee. Complete results still undergo their byte-limit check after
source and range validation; source/revision preconditions are unchanged.

## Publication and concurrency

Apply validates request shape and scope, obtains a cooperating writer lock,
checks file identity, source revision and **all** expected ranges, then stages the
complete replacement in the target directory. The staged file is flushed with
`fsync` and closed. A fresh source snapshot must still match both its original
bytes and filesystem version before `os.replace` publishes the complete file.
Apply then reads the published pathname and verifies both the staged identity and
complete expected bytes. Only that successful observation returns `applied`, with
old/new revisions, ordered `edits`, actual `applied_edits` and `observed_source`.

The local atomic boundary is one same-directory `os.replace`: supported local
filesystems expose the old or complete new file at that pathname. No in-place
partial content is published. The provider preserves ordinary permission bits;
replacement changes file identity and does not promise preservation of ACLs,
ownership, extended attributes, alternate streams, hard-link relationships or
timestamps. No cross-file transaction, database transaction, network-filesystem
atomicity, directory-fsync durability or power-loss recovery is claimed.

On Windows, apply rejects targets with the read-only attribute as
`read_only_target` before creating a staging file or attempting replacement.
Inspection and preview remain available. The provider never clears the original
file's read-only attribute and never retries publication. If the caller chooses
to change that attribute, inspect current state and authorize a new operation ID.

Paths use ordinary root-relative forward-slash names. Absolute paths, traversal,
Windows device/stream aliases, links, reparse points and `.plaino-patch*` components
are rejected. The configured root resolves once and is pinned by filesystem
identity. Windows directory handles deny rename while an operation uses them;
POSIX operations use retained directory descriptors and no-follow opens. These
are local file boundaries, not a sandbox for hostile native code. On POSIX,
uncontrolled directory renames can relocate a pinned directory object; a retained
descriptor still refers to that object.

Apply creates `.plaino-patch.lock` in the configured root using atomic directory
creation. This serializes cooperating providers using the **same canonical root**
across instances and processes, across preparation, revalidation, replacement and
readback. Contention returns `busy` without waiting or stealing the lock. Nested
or different roots do not share this lock. Inspection and preview acquire no
writer lock and can report changed-source errors while another writer acts.
Normal exits remove the lock and owned staging files. A process crash can leave
either behind. Before manually removing an abandoned lock or stage, establish
that its writer is no longer running and reconcile the target from retained
evidence. The provider performs no automatic stale-lock recovery.

Uncontrolled writers need not honor this lock. Changes observed during staging
or final revalidation return `source_changed` without publishing. The final
source read handle must close before Windows replacement. There is a remaining
gap between the last check and replacement on every platform: an uncontrolled
writer's edit can be overwritten there. Later changes can also obscure our
publication before readback. **This is not a filesystem-wide compare-and-set.**
Use a shared authority/locking protocol if overwriting an uncontrolled concurrent
writer is unacceptable; revision checks alone cannot establish that guarantee.

## Failures and readback

Results have an explicit `status`; errors have fixed `code` and `message` fields
without raw OS exception paths. Rejected preconditions (`stale_identity`,
`stale_revision`, `invalid_range`, `overlapping_edits`, scope or encoding errors)
leave target bytes unchanged. A stage write/flush error returns `file_unavailable`
before publication, with empty `applied_edits`. No implicit retry occurs.

## Cooperative cancellation

Pass an optional keyword-only `cancellation=CancellationToken(...)` from
`plaino.cancellation` to `LocalPatchProvider`. Other non-`None` values raise
`TypeError` before resolving or stat-ing the allowed root. Construction validates
and resolves the root but never checks the token or executes an edit;
`register_patch_tools` also never checks the token. Omitting it preserves ordinary
behavior. The caller owns the token's lifetime and stop/ambiguity observations;
the provider never resets, closes or marks it stopped.

Inspection, preview and new apply work check before opening source handles,
creating a writer lock or consuming an operation ID. Checks also run between
64 KiB source reads, edit admission/preparation units, 4096-character replacement
encoding chunks and 64 KiB stage writes; after stage fsync and final source
revalidation; and immediately before entering replacement. These are cooperative
checkpoints: blocking OS calls and individual in-memory units are not interrupted.

An observed pre-replacement request attempts to release owned handles, stage and
writer lock, then raises `CancellationRequested` carrying the token's original `reason`
and `turn_id`. If apply already retained its ID, its attempt remains `rejected`
with error code `cancelled`, empty `applied_edits` and `requires_readback: false`.
It never becomes replayable. A request observed before admission consumes no ID.
After examining retained evidence, use a fresh uncancelled provider to inspect
current bytes and explicitly authorize a new operation; do not reset the old
token or erase the earlier attempt.

If source/stage/directory handle closing, stage removal or writer-lock removal
fails while unwinding cancellation, the original `CancellationRequested` still
propagates and the retained result stays `rejected`/`cancelled`. Payload-free
exception notes and the retained result's
optional `cleanup_errors` list identify which cleanup failed and its exception
type; raw OS messages and paths are omitted. A failed close leaves handle release
unconfirmed and is not retried because the descriptor could have been reused.
A denied removal can leave a stage or lock behind. Establish that the writer has
exited, inspect the target and retained evidence, then remove the leftover resource
before explicitly continuing.
Cleanup failure does not imply that replacement began. Once replacement has
begun, cleanup errors retain the existing `unknown` publication behavior.

There is a race between the last checkpoint and replacement. This is **not an OS
cancellation fence**. Once replacement is entered, the provider finishes its
bounded verification and cleanup without further token checks. A later request
cannot erase observed success: exact readback still returns `applied`. A lost
acknowledgement or failed verification still returns `unknown` with
`applied_edits: null` and `requires_readback: true`, even while cancellation is
requested. Cancellation alone proves neither publication nor nonexecution.

Consumed-ID/conflict diagnostics and unresolved-attempt fences remain available
after cancellation. `readback_edit` and `compare_edit` deliberately ignore the
token so recovery can observe current files without replay. Comparison leaves
the fence intact; successful readback clears it while preserving the original
attempt. New apply work still observes the requested token after recovery.

## Ambiguous publication

Once replacement is entered, an exception, lost acknowledgement, failed readback
or mismatched readback returns `unknown`, `publication_unknown`,
`applied_edits: null` and `requires_readback: true`. Planned revisions and `edits`
remain evidence, not proof of application. An observed conflicting revision is
included if available. Cleanup failure after possible publication is also
reported conservatively as unknown.

Operation IDs are distinct from registry call IDs. An admitted apply attempt
consumes its operation ID for the provider instance's lifetime, including failed
attempts after admission. Request-admission rejections do not consume the ID.
Replay is rejected as `operation_consumed`; different inputs under the same ID
return `operation_conflict`. An unresolved unknown attempt fences **all** further
apply operations in that provider with `readback_required`, including attempts
using a new ID. Other instances cannot see this in-memory fence.

Call `readback_edit(operation_id)` before deciding how to continue. It reads current
bytes without replaying edits and returns `observed_state`:

| State | Observation |
| --- | --- |
| `expected` | Current byte revision equals the planned new revision. |
| `original` | Current byte revision and identity equal the original source. |
| `other` | Current identity/revision differs from those observations. |

A successful readback clears the provider's continuation fence, retains the
original attempt unchanged in `attempt`, and returns current source metadata.
It does not prove which writer caused matching bytes, that an original result
never briefly occurred, or that the file remains unchanged afterward. A failed
readback keeps the fence. After inspecting that evidence and current authority,
the caller can prepare a new explicitly authorized operation using current
identity, revision and expected text. The consumed ID never becomes replayable.

Attempt records and fences are in memory only, bounded without eviction. At
capacity, new work returns `operation_limit`. A new process/provider cannot
read back a prior instance's operation (`operation_unknown`) and must not be used
to bypass reconciliation. Callers needing restart recovery must persist the exact
request, complete preview and attempted/outcome evidence before dispatch, then
compare current files and reconcile before potentially duplicating an effect.
No durable idempotency ledger or exactly-once guarantee is supplied.

## Compare a retained plan after restart

Call `fresh_provider.compare_edit(request, preview)` deliberately after reopening
caller-retained JSON evidence. This local public API is separate from the four
registered tools and does not require an in-memory attempt. `readback_edit` on a
fresh provider still returns `operation_unknown` before and after comparison.
Retained inputs are assertions, not authenticated provider history: even a
consistent request and preview do not prove that preview or apply ever occurred.

`request` must contain exactly `operation_id`, `path`, `identity`, `revision` and
`edits`, with the same schema as `apply_edit`. `preview` must be the complete
`preview_edit` result: `status: "preview"`, matching `operation_id`, `path` and
source `identity`, `old_revision`, `new_revision`, ordered `edits`, literal `text`,
`applied_edits: []` and `requires_readback: false`. Previews retained before the
source-identity field was introduced are unsupported and return `invalid_plan`;
the caller must reconcile those older records manually, without fabricating pins.

Before opening directories or files, comparison applies the provider's finite
path, operation, identity, revision, edit-count and UTF-8 admission limits. File
identities are at most 128 characters. It checks preview/request bindings, the
planned SHA-256 against the complete literal result text, and the original
SHA-256 by undoing the literal replacements in memory at their original offsets.
Ranges and overlap rules still apply. Original and planned bytes must fit their
respective configured limits. No normalization or newline conversion occurs.
Malformed/inconsistent evidence returns `rejected` with fixed `invalid_plan` or
the existing admission diagnostic; no caller payload appears in diagnostics.

After admission, comparison reuses the pinned-root, ordinary-path and bounded
UTF-8 snapshot checks. Current reads are limited to the larger of the source and
result byte limits. Success returns this detached JSON-valued schema:

```text
{
  "status": "comparison",
  "operation_id": "<retained operation>", "path": "<root-relative path>",
  "original_identity": "<retained device:inode>",
  "old_revision": "sha256:<original bytes hash>",
  "new_revision": "sha256:<planned bytes hash>",
  "observed_state": "expected | original | other",
  "source": {"path": "...", "identity": "<current device:inode>",
             "revision": "sha256:<current bytes hash>", "encoding": "utf-8",
             "bytes": 0, "characters": 0}
}
```

`expected` means current bytes match the planned revision, regardless of identity.
Otherwise `original` requires **both** the original identity and revision;
replacement with identical original bytes is `other`. All other revisions are
`other`. For a no-op plan, original and planned hashes coincide: `expected` takes
precedence even if identity also matches. It makes no claim that an edit occurred.
Matching planned bytes never proves this operation caused them.

Missing files, unsafe paths/reparse points, changed roots, invalid source UTF-8,
oversized current files and read races return `unknown`, the `operation_id` and
a fixed `error` diagnostic, without a classification. Admission errors and
observation failures never truncate or retry. Returned evidence and caller
inputs are independent of provider state.

Comparison acquires no writer lock, stages or writes nothing, and leaves even
an abandoned writer lock intact. It does not adopt a plan, consume an operation
ID or grant, restore an attempt, change original unknown evidence, or clear an
existing provider continuation fence. Pass the observation to the current
recovery owner for an explicit decision against current authority. In particular,
it never records durable settlement or releases a durable unknown-effect fence.
The caller owns retention and serialization; observations can become stale.

## Explicit registration and replacement

```python
import json
from copy import deepcopy
from plaino.patch_tools import LocalPatchProvider, patch_turn_observer, register_patch_tools
from plaino.session import ToolObservations, TurnRunner
from plaino.streaming_store import DurableStreamingTurnRunner
from plaino.tools import ToolRegistry

registry = ToolRegistry()
provider = LocalPatchProvider(".")
register_patch_tools(registry, provider)
definitions = registry.specifications()  # no file read or write
# Continue the direct example: the file now starts with "blue".
source = provider.inspect_edit_file("notes.txt")["source"]
request = {
    "operation_id": "change-2", "path": "notes.txt",
    "identity": source["identity"], "revision": source["revision"],
    "edits": [{"start": 0, "end": 4, "expected": "blue", "replacement": "amber"}],
}
preview_output = registry.dispatch({
    "call_id": "preview-call", "name": "preview_edit",
    "arguments": json.dumps(request),
})
assert json.loads(preview_output["output"])["text"] == "amber\r\ngreen\nred"


def edit_runner(client, store, patches, approved, still_allowed, *, stream=False):
    pinned = deepcopy(approved)

    class ApprovedPatch:
        inspect_edit_file = patches.inspect_edit_file
        preview_edit = patches.preview_edit
        readback_edit = patches.readback_edit

        def apply_edit(self, **candidate):
            if candidate == pinned and still_allowed():
                current = patches.inspect_edit_file(pinned["path"]).get("source", {})
                if all(current.get(key) == pinned[key] for key in ("path", "identity", "revision")):
                    return patches.apply_edit(**candidate)
            return {"status": "rejected", "operation_id": candidate["operation_id"],
                    "error": {"code": "not_authorized"}, "applied_edits": [],
                    "requires_readback": False}

    observations = ToolObservations()
    tools = ToolRegistry(observe=patch_turn_observer(observations))
    register_patch_tools(tools, ApprovedPatch())
    runner = DurableStreamingTurnRunner if stream else TurnRunner
    return runner(client, store=store, tools=tools, tool_observations=observations)
```

`register_patch_tools(registry, provider)` publishes `inspect_edit_file`,
`preview_edit`, `apply_edit` and `readback_edit` together through the real
`register_many` boundary. A name collision leaves existing definitions intact.
It invokes no provider method. The synchronous `PatchProvider` protocol defines
those same method signatures and JSON-valued results; a replacement backend can
be registered without changing operation names or parameter schemas. Replacement
providers own enforcement of their declared storage/publication guarantees;
registration does not confer local filesystem guarantees on them. Registry
validation checks structured arguments before dispatch, while the provider checks
semantic preconditions. The caller decides which calls to dispatch and which
results become model context; source text and tool results are evidence, not
governing instructions. There is no implicit authorization policy in this module.

## Settlement in a turn

Pass `edit_runner` a client, an open `TurnStore` with a serialized session,
a provider, the **separately approved** request and a current authority check.
Only `runner.run(...)` starts a turn. The example permits reads but checks the
whole request, authority and file preconditions before apply. Local apply also
checks ranges and revalidates the source at publication. Preview is not approval.
Construction, registration and the observer neither access files nor
claim grants. The host owns any one-use admission and must retain the request
and preview independently for restart comparison.

Use the **same** `ToolObservations` for the registry adapter and the runner.
Raw `dispatch` still returns `function_call_output`: `completed` alone means the
registry serialized the handler result. `patch_turn_observer` only classifies
started, completed `apply_edit` calls. Attempts, registry failures (including
pre-handler denials), reads, previews and other tools pass through unchanged.

For either runner, a replacement provider must return a JSON object with the
requested `operation_id` and Boolean `requires_readback: false`. The output's
`call_id` must match the registry call, not the operation ID. If supplied,
`path`, original `identity`, `old_revision` and `edits` must match the request.
Revisions are nonempty opaque strings, not necessarily local hashes.

- `applied` requires the matching `old_revision`, a `new_revision`, no error,
  and exactly the requested nonempty `applied_edits` with valid original ranges.
  Compare edits by original offset, including literal text and integer offsets.
  `observed_source`, if supplied, must report the new revision. Its optional
  path must match, identity must be nonblank text (it can change), and encoding
  must be UTF-8. Any `observed_revision` must agree. An unchanged revision must
  allow byte-identical content: deleting `a` across a gap and reinserting `a`
  can preserve `aa`, but reinserting `b` cannot. The gap must repeat the
  unmatched text while offsets differ. Optional integer `characters` and `bytes`
  must accommodate replacements, these forced gaps and one to four UTF-8 bytes
  per remaining character. Consistency is not independent readback.
- `rejected` is a provider assertion of **no publication**: report a nonempty
  `error.code`, empty `applied_edits` and no publication observation. A stale
  input can be rejected before planning, so it need not echo a plan. A bare
  error without operation correlation does not establish settlement.

An unknown, pending readback (even on rejection), contradictory or malformed
receipt produces one `failed` started terminal with the original completed
`registry_observation` and exact result, including provider extensions. This
is not a claim that the edit failed. The runner records a linked
`dispatch_observation`, leaves the edit unknown and stops before continuation
or publication. Reopening with a fresh provider does not release the session.
Inspect `store.recover(session_id)` and compare the retained plan with current
bytes. Neither `compare_edit` nor provider readback settles the journal. Require
an explicit caller reconciliation against current authority before new work;
never replay the patch merely because no answer was published.

## Reviewed edits under world grants

`patch_world_tool(provider, *, binding, request, preview)` selects only
`apply_edit` as one write `WorldTool`, with the registered patch schema. It
captures detached JSON values for the exact reviewed request and successful
preview. The request includes a relative path, independently inspected native
identity, original revision, operation ID and literal edits. The preview must
agree on those fields and include its projected revision. Provider revisions
can be opaque; a preview is an assertion, not independent proof of publication.
Construction neither opens the target nor calls the provider or creates a grant.
Use a trusted binding revision identifying the provider, root and configuration;
change it when that selection changes.

Start from an **unapplied** request and its reviewed preview, not the already
applied result of the direct example. Follow the composition in
[World tools](world-tools.md), selecting this definition as the sole tool.
The host supplies an existing session, separate `TurnStore` and `GrantStore`,
a client and shared `ToolObservations`. Derive the exact proposal with
`world.proposal("apply_edit", request)`. Only authenticated, explicit user
approval authorizes creating a one-use `PermissionGrant`, for example with ID
`edit-once`. Select its current revision through `GrantSelection`; share the
world adapter, observations and turn store with `DurableStreamingTurnRunner`.
Run the explicit prompt inside `world.bind_stream(runner)` with a bounded
`max_tool_rounds`. No second registry or continuation loop is needed.

Preview, autosave and inspection do not approve the edit. Different arguments,
including expected text or operation ID, produce
the payload-free `unreviewed_patch` refusal before provider access. Each world
preflight previews the captured request again without publishing: before claim
and after durable admission. Any change to the preview (including provider
extensions) produces `stale_patch_preview`. A stale source before claim leaves
the grant unused; a change after claim can spend it without entering apply.
`apply_edit` still owns the final native identity/revision/range checks.

Use the definition's settlement predicate through `WorldTools`, not a second
`patch_turn_observer`. Correlated definite native refusals settle as refusals.
An applied result must pass the existing patch settlement checks and match
the reviewed projected revision. If the preview includes `text` (even `""`),
each supplied `observed_source.characters` or `observed_source.bytes` must
match the entire captured result, including untouched text and line endings.
For example, `blue\r\n\u00e9` has 7 Python characters and 8 strict UTF-8 bytes.
Both counts are optional and checked independently. Without preview text,
only the general size checks above apply. Settlement does not reread the file.

A spent grant proves admission only. Unknown, contradictory, mismatched or
readback-required receipts retain the original
unknown attempt and completed registry diagnostic, without continuation or
answer publication. Fresh providers and matching `compare_edit` observations
cannot settle that journal or authorize replay. Inspect recovery and explicitly
reconcile against current authority before proceeding.

## Verification

From the checkout with its configured Python environment:

```powershell
python -B -m pytest tests/test_patch_tools.py tests/test_patch_settlement.py -q -o pythonpath=src
```

The settlement tests run an isolated installed wheel against scripted loopback
HTTP and SSE replies. They lose an acknowledgement after a real replacement,
reopen SQLite and count requests across both runners. No live model is used.
`test_installed_granted_reviewed_patch_turn` exercises a real bounded search hit,
separate native inspection, the selected definition and `WorldTools.bind_stream`
with one explicit grant. It checks successful publication, both sides of claim,
final native refusal, lost acknowledgement and contradictory projected output.
It retains the closed lost-acknowledgement journals in
`.state/atdd-edit-lost.sqlite` and `.state/atdd-edit-grants.sqlite` (not in Git).
The reviewed-size cases change only the returned size metadata after a real
replacement, check CLI recovery and blocked retries, and compare with a matching
receipt that permits one answer request. Their closed turn and grant journals
are retained under `.state/atdd-patch-size-*` (not in Git).

The suite uses literal byte fixtures and real file publication/readback. It covers
revision and identity conflicts, ambiguous ranges, root boundaries, UTF-8 and
mixed newlines, exact replacement-byte allowances, aggregate admission overflow,
late-surrogate diagnostics and fresh-process allocation regressions for oversized
supplementary and ASCII replacements. It also covers stage failures,
cooperative cancellation during reads, preparation and staging, cancellation
after real stage fsync and final revalidation, cleanup and consumed IDs, and
real replacement followed by cancellation with or without a lost acknowledgement.
Real-file close-error injections cover source, stage and nested directory cleanup,
retained cancellation diagnostics, and unknown outcomes after replacement.
Other cases cover preparation/publication races, lost publication acknowledgement, readback
failures, process-shared lock contention and the
uncontrolled final-check gap. A real Windows read-only fixture checks repeated
rejection, unchanged bytes and permissions, and absence of leaked staging files;
that platform-specific test is skipped on other operating systems.
Real `ToolRegistry` tests cover explicit dispatch,
no-effect registration and a second scripted provider. That fixture establishes
protocol substitution, not real-model editing competence or another backend's
filesystem guarantees.

Restart comparison tests reopen retained JSON in a fresh interpreter after one
lost acknowledgement, independently check Unicode/newline byte hashes, reject
filesystem writes through an audit hook, and confirm the existing durable
unknown-effect record remains unresolved. Separate real files cover original,
replaced identity, third revision, independently matching planned bytes and
no-op classification. Admission, missing/oversized/invalid UTF-8 files, stale
roots and directory-link safety are also exercised.
