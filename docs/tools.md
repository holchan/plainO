# Explicit tool dispatch

`plaino.tools.ToolRegistry` advertises synchronous Python handlers as Responses
function tools. Registration, obtaining specifications, and constructing or
previewing a proposed call do not execute a handler. Only an explicit
`dispatch(call)` can execute it. The caller decides whether a proposal is
authorized and whether to publish the returned output into a model turn.

```python
import json
from plaino.tools import ToolRegistry

observations = []
effects = []
registry = ToolRegistry(observe=observations.append)

def increment(amount):
    effects.append(amount)
    return {"total": sum(effects)}

registry.register("increment", "Increment the counter", {
    "type": "object",
    "properties": {"amount": {"type": "integer"}},
    "required": ["amount"],
    "additionalProperties": False,
}, increment)

tools = registry.specifications()  # supply as Responses request tools
proposal = {"call_id": "call-1", "name": "increment", "arguments": '{"amount":2}'}
assert effects == []
output = registry.dispatch(proposal)  # explicit execution decision
assert output == {
    "type": "function_call_output", "call_id": "call-1", "output": '{"total":2}',
}
assert json.loads(output["output"]) == {"total": 2}
assert effects == [2]
assert [event["phase"] for event in observations] == ["attempted", "completed"]
```

## Keep the same tools through follow-ups

Passing a `ToolRegistry` directly keeps dispatch live: a handler registered after
the first request can run even though the model never saw its definition. To
keep one serialized turn's advertised and executable tools together, pass
`registry.snapshot()` as `tools` to `TurnRunner` or `DurableStreamingTurnRunner`.
Use the same `ToolObservations` bridge as the parent. To enforce current
permission before handler entry, **wrap the snapshot**, not the live parent.
`snapshot()` accepts a base `ToolRegistry` only. It raises `TypeError` for
subclasses or replaced `dispatch` or `specifications` methods rather than
copying custom state or silently dropping host policy. The original registry's
public methods still work.

To offer just metadata for one turn, register file and search operations once,
then use `registry.snapshot(names=("inspect_file",))`. Pass that snapshot (or
your authorization wrapper around it) to either runner. Each follow-up keeps
the same definitions and handlers, even if the host changes its selection for
the next turn. A proposed `read_file` gets `unknown_tool` without entering the
handler. Its call ID is consumed across the parent and sibling snapshots.

Omit `names` or pass `None` for the whole catalogue in registration order.
Otherwise supply a tuple of distinct registered plain strings in the order to
advertise; `()` selects nothing. Selection matches literal names, not aliases
defined by string subclasses. An invalid selection, including a name registered
as a string subclass, raises `ValueError` without dispatch or observation.
Selection is not permission: check current session, operation and path
and claim any required grant before handler entry. `ToolView` is a separate
presentation and normalization API, not an executable binding.

Here the host allows only the status read for A7 and can withdraw access
between calls. Call `run_lookup` once with a configured client and a store
containing an `orders` session to send the request.

```python
from plaino.session import ToolObservations, TurnRunner
from plaino.tools import ToolRegistry

allowed_orders = {"A7"}

def read_status(order):
    if order not in allowed_orders:
        raise PermissionError("Status read not authorized")
    return "shipped"

order_schema = {
    "type": "object", "properties": {"order": {"type": "string", "enum": ["A7"]}},
    "required": ["order"], "additionalProperties": False,
}
observations = ToolObservations()
registry = ToolRegistry(observe=observations)
registry.register("lookup", "Read status", order_schema, read_status)

class StatusAccess:
    def __init__(self, bound):
        self.bound = bound

    def specifications(self):
        return self.bound.specifications()

    def dispatch(self, call):
        if "A7" in allowed_orders:
            return self.bound.dispatch(call)
        proposal = {key: call[key] for key in ("call_id", "name", "arguments")}
        denial = {
            "type": "function_call_output", "call_id": call["call_id"],
            "output": '{"error":{"code":"permission_denied","message":"Access withdrawn"}}',
        }
        observations({"phase": "attempted", "call": proposal})
        observations({"phase": "failed", "call": proposal, "result": denial, "handler_started": False})
        return denial

def run_lookup(client, store):
    access = StatusAccess(registry.snapshot())
    runner = TurnRunner(client, tools=access, store=store, tool_observations=observations)
    return runner.run("orders", "Where is A7?", instructions="Report status only.")

assert [tool["name"] for tool in registry.snapshot().specifications()] == ["lookup"]
assert observations.events() == []
```

`bound = registry.snapshot()` executes nothing. It captures the entire published catalogue
at once, even if empty. `bound.specifications()` returns detached definitions;
`bound.dispatch(call)` uses only the captured handlers. If the parent registers
`address` during the lookup, a follow-up reaching the snapshot gets `unknown_tool` with
`handler_started: false`. The attempt consumes its ID across the parent and all
snapshots. A host denial before delegation does not reach the registry or claim
an ID there. Take a fresh snapshot and use a new ID for a later authorized read.

Snapshots share handlers, validation, argument limits and the observer. Serialize
turns using that bridge. A snapshot neither grants permission nor freezes handler
state. Check authority at execution and reconcile uncertain effects before retry;
a fresh binding does not resolve a lost acknowledgement.

## Definitions and arguments

`register(name, description, parameters, handler)` returns `None`. Names contain
1–64 ASCII letters, digits, underscores or hyphens. Descriptions are nonempty
strings containing only Unicode scalar values. Duplicate names raise `ValueError`
without replacing the original.
Handlers must be synchronous callables with an inspectable Python signature;
they receive decoded arguments as keyword arguments. Signature binding occurs
before invoking the handler. No positional calling convention or asynchronous
execution is provided.

Registration rejects coroutine, async-generator and generator functions with
`TypeError("handler must be a synchronous callable")`. The same check applies to
callable instances whose type defines a deferred `__call__`, bound methods and
`functools.partial` forms recognized by standard-library inspection. These checks
inspect definitions without invoking a handler or creating or advancing its
deferred execution. A rejected definition is never advertised; a batch containing
one publishes none of its new definitions. Synchronous functions (including one
named `__call__`), bound methods, callable instances and builtins with supported
inspectable signatures remain usable.

For a `functools.partial` subclass that overrides `__call__` (including an
inherited override), registration inspects that effective method instead of the
wrapped function for both deferred-definition rejection and argument binding.
Binding uses the bound override's signature, even when `inspect.signature(instance)`
would expose the wrapped function's parameters. An inspectable built-in override
such as `__call__ = pow` is inspected directly, without binding an instance to it.
Stored arguments and keywords on
the overridden instance are not applied to this signature: the override decides
whether to forward them. A synchronous override can therefore materialize a generator
into a supported JSON value, while a deferred override is rejected even when its
wrapped function is synchronous. Partials using the standard `__call__` are
inspected through their wrapped callable.

If an outer partial actually retains the overridden instance as its callable,
its positional and keyword bindings are applied to the effective override
signature. An outer bound keyword can be omitted at dispatch or replaced by a
supplied keyword. Python can flatten partials during construction; binding follows
the callable retained in the constructed object. Inspection does not invoke or
mutate caller partials, and dispatch always invokes the original registered handler.

An argument accepted by the wrapped function but incompatible with the effective
override returns correlated `invalid_arguments`, with attempted then failed
observations and `handler_started: false`. The call ID remains consumed. This is
only an argument-binding guarantee: a `TypeError` actually raised inside an entered
handler remains `handler_error` with `handler_started: true`; any effects already
performed remain factual and may require reconciliation.

`register_many(definitions)` accepts an iterable of
`(name, description, parameters, handler)` tuples and returns `None`. It validates
and snapshots the entire batch before publication. Invalid definitions, an error
while consuming the iterable, or duplicate names within the batch or registry
leave existing definitions and handlers unchanged. An empty batch does nothing.
For example:

```python
from plaino.tools import ToolRegistry

registry = ToolRegistry()
registry.register_many([
    ("double", "Double a value", {"type": "object"}, lambda value: value * 2),
    ("negate", "Negate a value", {"type": "object"}, lambda value: -value),
])
assert [tool["name"] for tool in registry.specifications()] == ["double", "negate"]
```

Batch publication and collision checking share the registry lock with single
registration, specifications and dispatch lookup. Concurrent overlapping
registrations have one winner; a losing batch raises `ValueError` and installs
nothing. Specifications reflect the complete batch before or after publication,
never an intermediate subset. Successful batches append definitions in input
order. Validation and iterable consumption occur outside the lock; registration
never invokes handlers. `register(...)` uses the same boundary for one definition.

Parameters must be a finite JSON object schema with root `type: "object"`.
All schema strings and keys, including nested descriptions and enum contents,
must contain only Unicode scalar values. Lone high or low surrogates raise
`ValueError` before any definition in the batch is published. These Unicode
diagnostics use fixed messages without including supplied schema or identity text.
Supported schema keywords are deliberately limited:

| Keyword | Supported behavior |
| --- | --- |
| `type` | Required single type: `object`, `array`, `string`, `integer`, `number`, `boolean`, `null` |
| `description` | Optional string |
| `enum` | Nonempty array of values satisfying the rest of the schema; structural JSON equality, with booleans distinct from numbers |
| `properties` | Object mapping nonempty names to recursively supported schemas |
| `required` | Distinct declared property names; omitted means none |
| `additionalProperties` | Boolean; omitted means `true` |
| `items` | Required schema for every element of an array |

Object keywords apply only to objects and `items` only to arrays. Unsupported
keywords, references, unions, and invalid definitions raise `ValueError` at
registration. This is a supported subset, not a general JSON Schema validator.
It does not coerce types, insert defaults, or apply undeclared constraints.
`integer` accepts a JSON integer representation, not a float such as `2.0`.
Required names must be declared even when additional properties are allowed.

`specifications()` returns a list in registration order, each containing `type:
"function"`, `name`, `description`, `parameters`, and `strict: false`. The explicit
non-strict flag preserves optional parameters; local validation still runs before
execution. These are flat Responses definitions. The method returns independent
copies; changing an input schema or returned specification cannot change the
registered tool. No provider request or live protocol compatibility check occurs.

`dispatch(call)` requires a dictionary with a nonempty string `call_id`, a valid
registered `name`, and `arguments` containing a JSON string that decodes to an
object matching the schema and handler signature. Duplicate object keys,
non-finite numbers, malformed JSON and unsupported arguments fail before the
handler. Decoded strings and keys are checked recursively for non-scalar Unicode,
including arrays and undeclared additional properties. JSON escapes for a lone
surrogate are rejected; an escaped valid surrogate pair decodes to its supplementary
character and is accepted. Combining characters, literal backslash-u text and empty
strings retain their meanings; validation does not normalize or rewrite arguments.
Extra provider metadata such as `id`, `type` and `status` is ignored;
only the three protocol fields enter observations or execution. The caller must
assemble complete streamed calls before dispatching them.

## Optional argument text admission

`ToolRegistry(max_argument_bytes=None, observe=callback)` accepts a keyword-only
UTF-8 byte allowance for the original `arguments` string. The default `None`
preserves existing dispatch behavior, including large inputs at the structural
depth/node boundaries. An explicit allowance must be a nonnegative Python integer
(not `bool`); invalid configuration raises the fixed, payload-free
`ValueError("max_argument_bytes must be a nonnegative integer or None")` at
construction, before registration or dispatch. Zero is valid configuration, but
no valid JSON object fits it.

For example, an opt-in registry can admit exactly the two bytes of `{}`:

```python
import json
from plaino.tools import ToolRegistry

registry = ToolRegistry(max_argument_bytes=2)
registry.register("inspect", "Inspect arguments", {"type": "object"}, lambda: "ready")
assert registry.dispatch({
    "call_id": "exact", "name": "inspect", "arguments": "{}",
})["output"] == '"ready"'
oversized = registry.dispatch({
    "call_id": "spaced", "name": "inspect", "arguments": " {}",
})
assert json.loads(oversized["output"])["error"]["code"] == "invalid_arguments"
```

Admission checks strict UTF-8 byte widths before JSON decoding. It charges all
supplied whitespace, keys, punctuation and escape spelling without normalization.
An actual supplementary character takes four bytes, while its JSON spelling
`\ud83d\ude42` takes twelve ASCII bytes; both decode to the same scalar. Combining
characters retain their separate byte costs. Exact fit proceeds to the existing
strict JSON, schema, signature and structural checks. One byte over, or invalid
raw surrogate text reaching admission, returns the existing correlated
`invalid_arguments` output without entering the handler.

Validation precedence is unchanged: uncorrelatable calls raise before observation;
consumed IDs return `duplicate_call` without another observation; a new ID is
consumed before its attempted observation. Observer failure still stops dispatch.
Invalid and unknown tool names take precedence over arguments, and arguments must
be a string before byte admission runs. A rejected string produces attempted then
failed observations with `handler_started: false`. Detached observations retain
the exact original argument text. The ID stays consumed, and a deliberate new
call requires a fresh ID. A pre-handler rejection alone creates no unknown-effect
reconciliation requirement for a composing `TurnRunner`.

Counting uses constant scratch space, below 64 KiB, without an encoded copy or
string slices. An obvious character-count overflow can reject immediately;
otherwise counting stops at the first byte overrun or invalid scalar. This is a
decoder-admission option, not a bound on caller-owned strings, captured original
evidence, observer work, schema/result sizes, handler execution, total process
memory or registry lifetime. It does not change post-handler result validation or
the structural allowance below. Callers still own observation retention and
durable effect recovery.

## Structural JSON admission

Parameter schemas, decoded dispatch arguments and handler results each have the
same admission allowance: maximum depth **64** and maximum **200000 visited
nodes**, checked before serialization. Each complete value gets one counter.
The root has depth zero and counts as one node, including an empty container or
scalar. Every dictionary key, dictionary value and list element counts as a node
at its parent's depth plus one. Keys are charged separately from values; empty
containers and scalar leaves count and are subject to the depth limit too.
For example, `{"payload": [null, ...]}` with 199997 nulls has exactly 200000
nodes: root, key, list and its elements. One more null is rejected.

Admission visits depth first, in dictionary insertion order (key before value)
and list order. It stops at the first excessive depth, excessive node count or
container already on the active ancestor path. Depth is checked before charging
the node; the node allowance is checked before examining its contents. Structural
failures use fixed, payload-free `ValueError` categories: `JSON value exceeds
maximum depth`, `JSON value exceeds maximum node count`, and `JSON value contains
a cycle`. Registration prefixes these with `invalid parameters: `. Existing
strict JSON types, string keys, scalar Unicode and finite-number rules still
apply. Admission does not mutate caller values.

An ancestor revisit is a cycle and is rejected. Sharing outside the active path
is legal: two references to the same subtree produce two complete JSON
occurrences, each charged with all its descendants. There is no deduplication or
discarding of repeated evidence. A chain of 17 shared binary lists, each holding
two references to the preceding value, expands to 262143 nodes even though the
caller owns only 17 list containers; it exceeds the allowance.

A structural parameter failure anywhere in `register_many` publishes none of
that batch and preserves existing definitions and handlers. Excess decoded
arguments return correlated `invalid_arguments`, with attempted then failed
observations and `handler_started: false`. An excessive or cyclic handler result
returns `invalid_result` after one invocation, with attempted then failed
observations and `handler_started: true`. Effects already performed remain; no
retry or rollback occurs. Both dispatch failures consume the valid call ID;
reuse returns `duplicate_call` without another observation or handler entry.
Diagnostic messages omit payloads; original argument text and correlation IDs
remain factual evidence in the caller-owned observations.

This is a structural traversal allowance, not a general execution, memory or
request-size bound. It does not bound caller-owned strings or allocations,
argument text or JSON decoder costs (decoding precedes structural admission), schema
comparison work, batch iterator execution, handler execution or registry
lifetime. Callers own those limits, including string sizes and the accumulation
of registered definitions, observations and consumed call IDs. The separate
opt-in `max_argument_bytes` allowance above bounds text admitted to the decoder.

## Results and observations

Successful results serialize the handler's JSON value directly into `output`;
there is no success wrapper. Supported result values are `None`, booleans,
integers, finite floats, strings, lists, and dictionaries with string keys,
recursively. All result strings and keys must contain only Unicode scalar values.
Tuples, sets, cycles, custom objects, non-finite numbers and lone surrogates produce
an `invalid_result` failure. JSON strings continue to use ASCII escapes, preserving
Unicode values without requiring a particular output encoding.

Definition inspection cannot predict arbitrary synchronous wrappers. A synchronous
handler may perform an effect and then return a coroutine, async generator,
generator or another unsupported value. Dispatch reports `invalid_result` after
handler entry, with attempted then failed observations and `handler_started: true`.
It does not run the returned deferred value; a returned native coroutine is closed
without being awaited. Existing effects remain, the call ID is consumed, and the
registry performs no retry or rollback. Reconcile those effects before authorizing
a new call.

Failures with a valid call ID return the same correlated output record containing
`{"error":{"code":"...","message":"..."}}`. Codes are `invalid_call`,
`unknown_tool`, `invalid_arguments`, `handler_error`, `invalid_result`, and
`duplicate_call`. Handler errors also include `exception_type`; arbitrary
exception messages and tracebacks are excluded from output and observations.
Treat the error object as an application convention: a handler could itself
return an object of that shape. The terminal observation's phase distinguishes
successful handler data from a dispatcher failure.

Non-dictionary calls raise `TypeError`; missing, blank, non-string or non-scalar
call IDs raise `ValueError` before identity reservation or observation because a
usable correlated result cannot be constructed. A new
nonempty ID is introduced by its first explicit dispatch; this registry does not
maintain a separate list of model proposals or authenticate provider-issued IDs.
Unknown tool names return `unknown_tool` and do not execute anything.

The optional constructor argument `observe=callback` receives detached dictionary
snapshots synchronously:

- `{"phase":"attempted","call":{...}}` records the explicit dispatch request,
  before argument validation or handler entry. It does not assert an effect.
- `{"phase":"completed","call":{...},"result":{...},"handler_started":true}`
  means the handler returned a serializable result.
- `{"phase":"failed","call":{...},"result":{...},"handler_started":bool}`
  retains validation or execution failure. When `handler_started` is true, effects
  may already have occurred, even though no usable result was obtained.

Rejected argument Unicode returns `invalid_arguments`, with attempted then failed
observations and `handler_started: false`. The original arguments string remains
in both snapshots. A handler returning non-scalar Unicode instead produces
`invalid_result`, with attempted then failed observations and `handler_started:
true`. Its effects remain; the registry performs no rollback or retry. Both
failures consume the valid call ID, so reuse returns `duplicate_call`.

The caller owns observation retention, access control and publication. An
in-memory list, as above, is transient. A callback may instead save each snapshot
at a caller-owned durable boundary. Mutating a snapshot does not change execution
or a returned result. Tool arguments and results are retained as supplied, so
handlers and callers must keep secret material out of those payloads.

Callback exceptions raise `ObservationError` chained from the original exception.
Its `observation` attribute retains the detached observation that failed delivery.
An attempted callback failure stops execution before handler entry. A terminal
callback failure occurs after the handler; its observation retains the actual
result, which the caller can reconcile and publish explicitly. No callback retry
or replacement result is generated. Observers must complete synchronously.

## Identity and recovery limits

Every first dispatch with a valid ID consumes that ID before callbacks or handler
entry, including invalid requests and observer failures. Reusing it returns
`duplicate_call`, without another handler invocation or observation. This rejection
does not overwrite the original observations or assert that the original failed.
Changing arguments or registering a previously unknown tool does not enable reuse.
A deliberate repeat requires a new ID and a new caller decision.

ID reservation is protected within one registry, including concurrent or reentrant
dispatch. Handlers and callbacks run outside the registry lock; callers must make
their own handlers and observation stores safe for overlapping distinct calls.
There is no ordering guarantee across distinct concurrent calls.

The registry keeps definitions and consumed IDs only in memory, for its lifetime.
There is no reset, replay, saved-result lookup, eviction, timeout, process recovery,
effect rollback, remote reconciliation or exactly-once guarantee. Recreating a
registry starts a new ID scope. Memory usage grows with consumed IDs; callers own
registry lifetime, request size limits and durable recovery across lifetimes.
`BaseException` interruptions propagate and may leave only an attempted observation.
After interruption, process loss, a handler error, or failed terminal observation
delivery, reconcile effects using caller-owned evidence before authorizing another
call. A completed dispatch is a local handler/result fact; it does not claim remote
effect settlement or publication into a conversation.
