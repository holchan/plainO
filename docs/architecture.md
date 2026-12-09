# plainO product boundaries

plainO is a standalone atomic conversational harness. The product contract covers
scoped context that keeps original evidence distinct from current instructions,
Responses API model turns with streaming telemetry, explicit tool dispatch,
transactional proposals and attempted effects, published outcomes and recovery,
and direct ordinary chat. These APIs are neutral and self-contained. No agent
society, graph runtime, sibling package, or external mutable checkout is required.

The direct chat path must work without assembling a workflow. Additional
capabilities may be composed when useful, while each atomic API remains usable on
its own. A model turn has one continuation owner. A tool call is dispatched
explicitly and correlated with its result. A proposed effect, an attempted effect,
and a published outcome are separate facts; an ambiguous attempt is reconciled
before a potentially duplicate consequence. Original observations, current
instructions, drafts and derived views retain distinct ownership.

The current Python package implements pure scoped-context and event-formatting
operations. Responses API transport, streaming turns, tool dispatch, durable
effects/recovery and chat presentation are not implemented yet. This document
states the accepted product direction and does not claim those behaviors exist.
