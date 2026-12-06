# plainO boundaries

Status: initial source-grounded boundary; detailed interfaces and hypotheses are under active design and prototype review.

plainO is a conversational harness expressed through ordinary plainA nodes/compositions. It consumes supported plainA operations for instructions/context, model/tool progression, data/files, resources, presentation and recovery. It must not duplicate the plainA runtime or depend on a sibling mutable source checkout by accident.

The user selected two source repositories. Cross-repository compatibility must be explicit and tested against the intended provider/consumer revisions. No circular imports or private checkout-path dependency. Source layout, schema details, Python/native host division and selected dependency tooling are not frozen by this bootstrap.

The ordinary user receives a ready-to-use presentation; advanced users can inspect/change real nested compositions. File/version/environment/Git/library/UI capabilities remain available through normal nodes. Small dependable native/OS/transaction leaves identify their real implementation boundaries.

An initial working slice must demonstrate actual behavior, meaningful tests and a maintained usage example. This document is not a claim that a canvas or harness already exists.
