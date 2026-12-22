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
