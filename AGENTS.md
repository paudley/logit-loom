<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

# Repository guidance for agents

## Guiding principles

When requests conflict, these decide:

- **GREENFIELD:** we always correct the mistakes of the past. Others' mistakes
  are our lessons, not our limits.
- **SOTA:** always choose the state of the art over the bones of the past.
- **OPTIMAL:** choose the Pareto frontier of the quality, speed, efficiency and
  other axes.
- **MAXIMAL:** support the broadest functionality possible after the other
  choices are made.

These principles decide between conflicting requests. They do not replace this
repository's standing rules or a direct instruction from the owner.

## Purpose

Logit Loom is a public Rust toolkit for low-level token-stream mechanics. It
provides serializable contracts, ordered logit transforms, token observers,
bounded generation controls, checkpoint accounting, and a llama.cpp adapter.

Keep the project functionality-oriented. Code and documentation may describe
what a mechanism does, what boundary it runs at, and how it is validated. Do
not claim that a transform, sampler, prompt strategy, or steering method
improves cognition, model quality, safety, truthfulness, or any other semantic
outcome without a separately reviewed body of evidence. This repository does
not contain that research layer.

The toolkit must remain permissive about model behavior. Mechanisms are
caller-selected tools, not a policy system and not a framework for restricting
what a model may think, generate, or explore.

## Workspace layout

- `crates/core/`: backend-neutral, serializable plans and receipts.
- `crates/loom/`: safe Rust transform and observation runtime.
- `crates/llamacpp/`: llama.cpp integration through `llama-cpp-4`.
- `crates/runtime/`: explicit higher-level local workflow over the three lower
  crates.
- `docs/`: architecture, capabilities, compatibility, and release policy.
- `scripts/`: deterministic repository checks.
- `.github/`: continuous integration and contribution templates.

Downstream applications and research systems are consumers. Do not copy their
private prompts, ontologies, models, paths, fixtures, or architectural names
into this public repository. Add integration logic downstream unless it is a
generally useful, documented token-stream primitive.

## Architectural invariants

Preserve these unless a design change is explicitly reviewed:

1. Token pieces are arbitrary bytes. Never assume one token is valid UTF-8.
2. Observers see tokens only after native causal admission.
3. End-of-generation tokens are terminal selections, not causal admissions.
4. Transform stages execute in declared order. Candidate logit changes commit
   only after every stage succeeds.
5. Callback errors and unwinding are contained in Rust before any native
   boundary can observe them.
6. A `Session` has one owner and is deliberately neither `Send` nor `Sync`.
7. Steering is explicitly scoped. Cleanup failure poisons the session instead
   of silently continuing with unknown native state.
8. Checkpoints are bound to the caller-authorized model generation and a
   conservative backend build identity. Native state bytes are opaque, not a
   portable file format.
9. Plans and receipts describe mechanics and lineage. They are not evidence of
   semantic correctness or efficacy.
10. Public inputs are validated before allocation or native calls. A bound
    stays only when it is physical or a property of the format (an index
    width, an arithmetic overflow, a size the encoding fixes) and is then named
    as that where it is enforced; a number somebody picked is not a bound.
    Where memory is the real limit, allocation is fallible and the refusal is
    typed and named. The image prompt and negative prompt, and the image,
    reference, `LoRA`, tensor, checkpoint, resident-program, and Krea
    activation sizes and counts in the `diffusion` and `diffusion-sdcpp`
    crates and the matching native patches, and the executor, whole-generation,
    and step-observer counts and lengths, follow this rule. The Krea graph
    capacity is a named physical bound of the upstream graph. These chosen
    limits remain and are not yet removed: the projected-component limits
    (`MAX_PROJECTED_COMPONENT_*`) and the core text-generation constants.
    Allocation is fallible only where the `CHANGELOG` lists it: some copies of
    memory the caller or the native side already holds remain infallible.

The foundational crates forbid unsafe Rust. Keep native unsafety inside the
upstream binding unless there is no safe alternative; any proposed local
unsafe boundary requires a written safety contract, focused tests, and review.

## Development commands

`rust-toolchain.toml` selects the nightly compiler for development and for every
gate. `Cargo.toml` declares the minimum supported version of the published
crates, which a separate CI job checks.

```sh
git config core.hooksPath .githooks
make precommit
make check
make test
make check-core
make doc
make package-list
```

The commit hook runs `make precommit`: the document checks, the format and
dependency-source checks, and Clippy on library and binary targets. `make check`
adds Clippy on every target and the model catalog check. `make test` runs every
test and documentation test. `make portable` is the part of `make check` that
needs no workstation tool, and hosted CI runs it. `make precommit`, `make check`
and `make portable` need `cargo-deny`; `make precommit` also needs `prose-check`
and `text-check`. `make test` needs neither.

`make check-core` avoids compiling llama.cpp. `make check` and `make test`
compile the default adapter but perform no model inference. Never download a model in a test or
CI job.

Live model tests must be opt-in, use a caller-supplied local artifact, record
the backend feature and device placement, and never fall back to CPU inference
in this development environment. Shared accelerator use is normal; do not
require exclusive access. Compilation and host orchestration are not model
inference.

## Rust style and API design

- Run `cargo fmt`; the workspace denies missing public documentation.
- Keep `make clippy` and `make clippy-all` clean. Suppress a lint with
  `#[expect(..., reason = "...")]` on the smallest item, never with `#[allow]`.
- Keep a function under 80 lines and a source file under 5,000 lines.
- Prefer typed errors and checked conversions over panics or lossy casts.
- Keep public contracts small, serializable, and backend-neutral when possible.
- Put native types only in adapter crates.
- Use explicit caller-authorized identities for artifacts and exact execution
  contracts; do not silently infer identity from mutable paths.
- State ordering, inclusivity, causal timing, and failure behavior in docs.
- Avoid convenience APIs that hide state mutation or native fallback.
- Do not expose raw pointers from the public API.

When changing a serialized shape or digest domain, treat it as a compatibility
change. Add a new domain/version rather than reinterpreting existing identities.

## Testing expectations

Every behavioral change needs a focused test at the lowest viable layer.
Important cases include:

- invalid and extreme bounds;
- deterministic ordering and tie-breaking;
- arbitrary non-UTF-8 token bytes;
- callback errors and panics;
- no partial logit write-back on failure;
- cooperative stops at exact documented boundaries;
- causal position and receipt consistency;
- steering application/cleanup and poisoned-session behavior;
- checkpoint identity mismatch;
- adapter compilation against the pinned binding.

Do not infer efficacy from these tests. They establish contract behavior only.
Model-backed acceptance fixtures belong in opt-in tests and must report their
artifact identities without committing model weights or outputs.

## Documentation and release hygiene

Public claims must match implemented, validated functionality. Keep
`README.md`, crate READMEs, `docs/capabilities.md`, and
`docs/compatibility.md` synchronized with code.

Before a release:

- confirm crate names and versions;
- review `CHANGELOG.md`;
- run `scripts/release-check.sh` from a clean checkout;
- inspect every `cargo package --list` result;
- verify package license metadata is `MIT OR Apache-2.0`;
- audit for internal paths, private artifacts, credentials, model files, and
  research or efficacy claims;
- publish foundational crates before dependent crates.

Do not publish, tag, push, or create a release unless the maintainer explicitly
asks for that external action.

## Licensing and contributions

Repository source is offered under `MIT OR Apache-2.0`; a separate proprietary
license is available from the copyright holder. Preserve the existing license
files and SPDX headers. Contributions are submitted under the inbound terms in
`LICENSING.md` and `CONTRIBUTING.md`; substantial contributions may require the
project CLA.

Do not add code with incompatible licensing, vendored model assets, generated
model output corpora, or copied native sources without an explicit dependency
and license review.

## Change discipline

Keep edits scoped and preserve unrelated work in a dirty checkout. Prefer
imperative commit subjects, for example `Add sparse transform receipts`. A
review handoff should state the mechanical behavior changed, compatibility
impact, validation performed, and any native feature required.
