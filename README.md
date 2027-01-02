# plainO

plainO is a standalone Python library for conversations and the explicit operations around them. You can use a direct chat without building a graph, workflow, or multiagent system. Its APIs also compose scoped context, Responses API turns and streaming, tool dispatch, durable effects and recovery when an application needs those boundaries.

## First use offline

Requires Python 3.11 or newer. From the repository root in PowerShell, run the scoped-context example using the source tree:

```powershell
$env:PYTHONPATH = 'src'
python examples/context.py
```

This local example selects an exact passage from original evidence, keeps it distinct from current instructions, and assembles bounded context. It makes no provider request and reads no files. The package has no runtime dependencies. For an installed package, install the project with a Python build environment that already has the pinned `hatchling==1.32.4` build backend; the example itself requires no network access.

## Direct chat

The ordinary terminal entry point sends one prompt or reads prompts line by line:

```powershell
$env:PYTHONPATH = 'src'
python -m plaino.cli --help
python -m plaino.cli --model YOUR_MODEL --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY "Explain a Python context manager."
```

Chat requires a model name, a provider API base URL (the prefix before `/responses`), and a credential in the environment variable named by `--api-key-env`. By default the CLI reads `OPENAI_API_KEY`. Set the variable through your shell or credential manager; do not put the credential in a command or source file. The command that sends a prompt contacts the configured provider. `--help` and saved-state inspection do not. Omit the positional prompt for interactive line-by-line chat; finish input with EOF.

The CLI does not execute tools. It offers stateless chat, optional in-memory streaming previews (`--stream`), and optional SQLite-backed conversation, durable-streaming and governed-context modes. See the [CLI guide](docs/cli.md) for state and recovery commands, limits and failure behavior. The [durable chat example](examples/durable_chat.py) shows a public Python composition that previews by default and requires `--send` to submit a request.

### Choose CLI reentry before the first turn

A Python host may explicitly bind an existing empty session before it prepares
or sends its first governed request:

```python
from plaino.cli_binding import bind_cli_session
from plaino.store import TurnStore

with TurnStore("chat.db") as store:
    store.create_session("notes")
binding = bind_cli_session("chat.db", "notes", governing_path="rules.db",
                           project_scope="catalogue")
```

The journal, exact session and governing store must already exist; missing targets
are never created. The frozen result records the resolved absolute governing path,
literal session ID and project scope, matching lookup after restart.
Binding sends nothing and does not load
or adopt authority: the host must load and prepare current authority itself.
It cannot retrofit an unbound turn. The same locator can be bound again, but a
changed file or project is rejected. Serialize binding and execution for the
same session; this operation is not a session lease.
UTF-16 journals reject U+FFFE/U+FFFF in the session, resolved path or scope
before lookup or insertion, because SQLite cannot preserve those bindings.

### Find a saved conversation's project

A Python host that knows only the journal and exact session ID can inspect the
CLI's original project association without opening the rules file or sending work:

```python
from plaino.cli_binding import read_cli_binding

binding = read_cli_binding("chat.db", "notes", max_metadata_bytes=4096)
if binding is not None:
    print(binding.governing_path, binding.project_scope)
```

The frozen result contains `session_id`, `governing_path` and `project_scope`
exactly as recorded. Lookup uses the literal, case-sensitive contents of the
session ID. For example, `CI` selects only `CI`, even if a host's `str` subclass
displays it as `ci` or a SQLite adapter lowercases all strings. The lookup
leaves the host's adapters unchanged.

The read uses one read-only journal snapshot, even before a
first proposal or during an unresolved reply. It needs no credentials, history
decoding or project access. A known unbound session returns `None` (also for a
legacy journal without the binding table); an absent session raises `KeyError`.
Malformed or ambiguous metadata, unreadable state and overflow raise payload-free
`ValueError`. The byte budget charges the three exact UTF-8 strings; an exact fit
is accepted. Missing state is never created and no schema is repaired.

The locator is data, not permission. Only after inspecting it and authorizing a
deliberate handoff, a host can pass its values as separate CLI arguments:

```python
import subprocess
import sys

if binding is not None:
    subprocess.run([
        sys.executable, "-m", "plaino.cli", "--state", "chat.db",
        "--session-id", binding.session_id, "--durable-stream",
        "--governing-state", binding.governing_path,
        "--project-scope", binding.project_scope,
        "--model", "YOUR_MODEL", "--base-url", "https://api.openai.com/v1",
        "--api-key-env", "OPENAI_API_KEY", "Now?",
    ], check=True)
```

Configure the model, provider and credential environment before that explicit send.
The CLI reloads current rules and published history; a different rules file is
rejected even with identical project history. Lookup does not settle attempted
effects: unresolved outcomes still fence reentry until explicit reconciliation.

## Optional library capabilities

Each capability can be used on its own or composed by an application. Tool-enabled compositions are public Python APIs and do not change the no-tools CLI path.

- [Scoped context](docs/context.md) selects original passages and assembles them separately from current instructions and messages.
- [Durable streaming turns](docs/streaming-store.md) retain bounded stream evidence, attempts and publication state; [effect recovery](docs/recovery.md) describes inspection and reconciliation after an ambiguous outcome.
- [Governing state](docs/governing-state.md) stores current project decisions separately from original proposals and evidence.
- [Explicit tool dispatch](docs/tools.md), [file tools](docs/file-tools.md), and [authorized world tools](docs/world-tools.md) let a host inspect proposals and decide when to dispatch. The world-tools guide includes standalone compositions with provider fixtures and a configured Responses client.
- [Architecture](docs/architecture.md) summarizes ownership and limits. Other capability guides are available in the `docs` directory, including the [Responses API](docs/responses.md), [streaming](docs/streaming.md), [tool views](docs/tool-views.md) and [conversation context](docs/conversation-context.md).

The CLI does not enable tool execution or grants. Provider fixtures and deterministic tests establish protocol, persistence and recovery behavior at the tested boundaries; they do not establish real-model instruction following, remote quiescence or whole-product qualification.

## Verify and build

With the project's pinned test and build tools available, these checks are offline:

```powershell
$env:PYTHONPATH = 'src'
python -m pytest tests/test_context.py tests/test_package.py -q
python -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir dist .
```

The package tests check source and wheel contents and install a wheel into a separate environment. See [developer architecture](docs/architecture.md) and [project instructions](AGENTS.md) for implementation boundaries and additional checks.

## License

Copyright (C) 2026 Holchan Souza Gomes.

plainO is dual-licensed under **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)** (see [`LICENSE`](LICENSE)) and a **commercial license** for proprietary or closed-source use/SaaS deployment (see [`COMMERCIAL-LICENSE.md`](COMMERCIAL-LICENSE.md), contact `holchan@ufmg.br`). External contributions require agreeing to [`CLA.md`](CLA.md).
