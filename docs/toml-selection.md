# Read one TOML string

An ordinary Python host can select `project.requires-python` without disclosing
the rest of its manifest to a model. This optional API does not change CLI chat.
It requires Python 3.11+ and the standard-library `tomllib` parser.

```python
from plaino.file_tools import ScopedFiles
from plaino.toml_selection import read_toml_string, toml_string_tool, TomlStringLimits

limits = TomlStringLimits(max_source_bytes=65536, max_path_depth=32, max_result_bytes=4096)
files = ScopedFiles("workspace", max_source_bytes=65536, max_read_bytes=65536)
revision = files.inspect_file("pyproject.toml")["source"]["revision"]
arguments = dict(path="pyproject.toml", revision=revision,
                 key_path=["project", "requires-python"], max_bytes=64)
selection = read_toml_string(files, **arguments, limits=limits)
tool = toml_string_tool(files, binding="workspace-manifests:64k/32/4k-v1", limits=limits)
```

The injected reader implements public `inspect_file` and `read_file` operations
compatible with `ScopedFiles`. The host owns its live root, native source/read
budgets and lifetime. Align both reader budgets with the selector source limit:
the complete UTF-8 document must be read locally, not just a search match.
Construction reads nothing and grants no authority. Change the explicit binding
when changing the provider, root, configuration or limits.

The result contains only `kind="toml_string_selection"`, `source` (original
root-relative path, full SHA-256 revision, encoding, byte and character counts),
`key_path`, the exact decoded `value`, and `selected_bytes` in UTF-8. It is a
derived selection, not an original text range or governing instruction. No raw
offsets are claimed: TOML escaping and multiline syntax change decoded positions.
Key segments are nonempty literal strings, in order; `["project.requires-python"]`
selects one quoted dotted key, unlike `["project", "requires-python"]`.
The nonempty key path is depth-bounded; keys are collectively source-byte-bounded.
`max_bytes` is a nonnegative integer no greater than `max_result_bytes`; zero
admits only an empty string. No truncation or type coercion occurs.

`read_toml_string` validates the list shape and depth, then captures and validates
its segments before calling `inspect_file` or `read_file`. If the host moves its
selection during either call, lookup and returned `key_path` still describe the
original field. A later read uses its own
selection and checks the current file against its pin. No file contents are cached.

Local review sends nothing and grants no permission. Keep the requested arguments
separate from the live selection. Before approving, compare the returned path,
revision and key with that request and review the decoded value.

For an authorized streamed turn, create one exact proposal with
`world.proposal(tool.name, arguments)` and one explicit `GrantStore` approval via
`grant_permission(..., one_use=True)`. Select that grant revision through
`GrantSelection`; supply the tool to `WorldTools`. Use the same observations and
store in `DurableStreamingTurnRunner`, and run within `world.bind_stream(runner)`.
The durable runner alone owns continuation and publication. Grants bind the path,
whole-source revision, complete key path, byte allowance and provider binding.
Neither the grant nor the tool definition contains source text. Journals and
continuation requests receive only the selected string and its provenance.

Preflight inspects the current revision before grant consumption/admission, then
rechecks after admission; execution independently inspects and reads the pinned
complete source through the scoped API. A change before admission settles as
`source_changed` without consuming the grant. A later race also refuses, but an
already admitted grant stays consumed. Inspect and explicitly approve a new pin;
never silently substitute replacement content or replay a consumed grant.

Diagnostics contain static codes/messages, not TOML snippets, paths or parser
exceptions. Invalid/duplicate TOML anywhere is `invalid_toml`; missing keys are
`not_found`, non-string leaves or intermediate arrays are `not_string`. Size,
depth, path and encoding failures are explicit. ScopedFiles retains native path
and revision enforcement. Compatible injected readers must preserve that contract.

Run `python -B -W error -m pytest -q -s -p no:cacheprovider tests/test_toml_selection.py`.
The installed-wheel scenarios run outside the checkout with real files, SQLite
grants and two loopback Responses POSTs. Replies are scripted protocol evidence,
not proof of live-model instruction following or remote exactly-once execution.
