<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

# Changelog

All notable changes to Logit Loom are documented here. The project follows
[Semantic Versioning](https://semver.org/). Before `1.0.0`, minor releases may
include breaking API changes.

## [Unreleased]

## [0.4.0] - 2027-01-01

### Added

- Each crate with serialized contracts holds a test of their recorded JSON
  bytes. A change of these bytes changes the digests that hash them.
- Public error types implement `StructuredError` from `thin-rust-error`, which
  reports a stable code and typed fields without a rendered message.

### Changed

- Hashes, hexadecimal text and errors come from the thin-rust crates. Contract
  digests, error messages, source chains and `From` conversions stay the same.
- The backend and speculation identities include the adapter version, so they
  change with this release. Regenerate checkpoints and plans that carry an older
  identity.
- Public types of the `logit-loom`, `logit-loom-llamacpp`,
  `logit-loom-runtime` and `logit-loom-tokenizer` crates implement `Debug`.
  The output omits prompts, callbacks and cache keys.
- Functions whose result has no other effect are marked `#[must_use]`. A caller
  that ignores such a result gets a compiler warning.
- The repository selects the nightly compiler for its gates and checks the
  minimum supported Rust version in a job of its own.
- The lockfile holds the newest compatible dependency versions. `tokenizers`
  stays at `0.23.2`, because its later release has no source offsets.

## [0.3.0] - 2026-12-28

Update the workspace dependencies, including the llama.cpp bindings. Keep
`tokenizers` at `0.23.2` to preserve exact source byte offsets.

The llama.cpp adapter pins both binding crates at `0.13.0` and llama.cpp at
build `b13588`. Runtime and speculative implementation identities include
the registry checksums for both binding crates. Custom builds supply their
paired source digest through Cargo. Regenerate checkpoints and plans that
carry an older identity.

### Added

- The stable-diffusion.cpp loader releases the page cache of each weight
  tensor's file range after upload (`page-release-v24`). The release is
  advisory and the effect on a load's memory peak is measured per deployment.
  The companion ABI is unchanged.
- The shared `Conv2d` layer and the one-frame path of the Wan `CausalConv3d` run
  a convolution directly where the backend refuses a step of its matrix form
  (`direct-conv-v25`), for example because the patch matrix exceeds the
  device's largest buffer. That step previously moved to the CPU and to host
  memory. Values of such a layer can differ. The companion ABI is unchanged.
- `scripts/prepare-sdcpp.sh` starts at most as many compiles as the CPUs its
  process may use. The count was unlimited.
- `QwenRankedBpe` accepts the Qwen4 tokenizer document (no normalizer,
  `ignore_merges`) beside the Qwen2 and Qwen3.5 documents. A pre-token that is
  itself a vocabulary entry is emitted whole, as the `tokenizers` BPE model
  does. `QwenDocumentKind` and `QwenRankedBpe::document_kind` report the
  accepted option set; any other combination of normalizer, regex and
  `ignore_merges` still fails closed. Qwen4 identities use the new
  `qwen-tokenizer-unicode-contract-v2` and `qwen-ranked-bpe-implementation-v2`
  domains; Qwen2 and Qwen3.5 identities are unchanged. The `qualify_qwen`
  example reports the document kind and, for Qwen4, whether the content
  segments of the published chat reference token IDs are reproduced.
  Qwen4 ordinary-text tokenization recognizes no added token at all, including
  the non-special fill-in-the-middle and repository tokens; the example fails
  when the reference segments differ.
- `Error::Allocation { what, bytes }` in the stable-diffusion.cpp adapter: the
  typed refusal returned when the host allocator cannot satisfy a request
  (classified as rejected).
- `scripts/prepare-sdcpp.sh --git-ceiling` accepts a source directory inside a
  Git work tree (for example a git-ignored directory of the calling project)
  by stopping Git's repository discovery at the source directory's parent for
  `git apply` and CMake. The script now also fails when the configure step
  does not record an unknown revision, with or without the option, so an
  enclosing repository cannot leak into the build.

### Removed

- The chosen limits on image, tensor, checkpoint and resident-program sizes
  are removed in the stable-diffusion.cpp companion patches and in the Rust
  contracts that mirrored them, so the native companion must be rebuilt. A
  bound stays only when it is physical or a property of the format, and is
  then named as that in the code and the refusal; a number somebody picked
  goes, and memory is the real limit, with fallible allocation and a named
  refusal. Per number:
  - Chosen, removed: image width and height above 4096 (every native check and
    the Rust checks); `MAX_IMAGE_BUFFERS` (64), `MAX_IMAGE_LORAS` (32),
    `MAX_IMAGE_OPERATORS` (64), `MAX_IMAGE_OBSERVATIONS` (64) and the matching
    receipt bounds; `MAX_REFERENCE_IMAGES` (16) and `MAX_REQUEST_LORAS` (32)
    and the native reference (16) and `LoRA` (32) counts;
    `MAX_TENSOR_ELEMENTS` (16 Mi elements) and the native element limits on
    imported tensors, VAE encode results, VAE decode input, step state, and
    resume state; the native arena limits of 128 values and 2 GiB and the
    1 GiB limit on one imported byte value; the 64 KiB limit on a text value;
    the 4096-byte `LoRA` path limits (native and `MAX_PATH_BYTES`); the native
    limits of 4096 `LoRA` schedule points, 16 snapshots, a guidance scale of
    64 and `LoRA` scales and multipliers of plus or minus 64; the 64
    model-block operators and the plus or minus 16 residual scale;
    `MAX_DIFFUSION_STEPS` (4096) as a chosen count (the native 4097-sigma
    limit); `MAX_COMPONENTS` (32), `MAX_INTERVENTION_STAGES` (32),
    `MAX_DEVICE_LABEL_BYTES` (256), the 64-byte component name length, the
    16.0 bounds on a channel-bias delta and a residual scale,
    `MAX_SELECTOR_LABEL_BYTES` (128),
    `MAX_OPERATOR_CONTROL_BYTES` (4096), `MAX_BACKEND_LABEL_BYTES` (128),
    `MAX_IMAGE_COMPOSITE_STAGES` (32), `MAX_IMAGE_GRAPH_SCRATCH_BYTES`
    (512 MiB), `MAX_CHECKPOINT_RECEIPT_BYTES` (64 KiB),
    `MAX_CHECKPOINT_STATE_BYTES`, `MAX_CHECKPOINT_ENVELOPE_BYTES`, the
    256 conditioning tensors, 1 GiB of conditioning bytes and 256-byte
    conditioning label of a generation, and the device-report and identity
    string limits of the loader. All of these constants are no longer exported
    (a breaking change for code that names them) and the validation error text
    changed.
  - Format property, kept and named: image width and height at most
    `i32::MAX` (the companion takes them as `int`; `MAX_IMAGE_DIMENSION` keeps
    its name and now has that value); sigma count at most `i32::MAX`
    (`MAX_DIFFUSION_STEPS` keeps its name and now has that value, `i32::MAX - 1`
    steps); reference count at most `i32::MAX` and `LoRA` count at most
    `u32::MAX`; the product `width * height * channels` of every image
    extent at most `i32::MAX` (upstream computes pixel and byte counts as
    `int`; `image_extent_fits_native_int` and `IMAGE_EXTENT_PRODUCT_REFUSAL` are
    new public items, and the native refusal is logged by name); at most
    `u32::MAX - 1` resident values (the slot width); tensor
    rank at most eight (`MAX_TENSOR_DIMENSIONS`, `MAX_VAE_TENSOR_RANK`: the
    fixed shape array of the value descriptor); a resident PNG whose upper
    bound exceeds `i32::MAX` is refused (the bundled encoder uses `int`
    lengths); generated schedules and `linear_euler` have at most `u16::MAX`
    steps (their step width); the checkpoint envelope receipt length is a
    `u32`; every byte and pixel count is checked for 64-bit and `size_t`
    overflow.
  - Allocation: the checkpoint envelope, the device report, the primary and
    composite RGB8 buffers, the native image and VAE tensor copies, the step
    state copy and the model-block transition buffers are now allocated
    fallibly and an allocator refusal is returned as
    `Error::Allocation`. In the companion, the request-local `LoRA` and
    reference arrays, the VAE decode input, the decoded output image and the
    step-state copy are allocated inside a handler that logs
    `Logit Loom allocation refused: ...` and returns the existing native-error
    status; the imported value copies and the arena reservation already fail
    inside the existing handlers, which log the exception by function. The C
    ABI header and every status code are unchanged.
  - Not changed in this change: reservations sized by a schedule or value the
    caller already holds (for example the per-step vectors and the checkpoint
    state copies) remain infallible. The model-block overlap check is
    quadratic in operators and linear in steps and has no cap; it terminates
    because step lists are finite. The Krea activation, executor, and
    step-observer limits are removed by the entry below; the
    projected-component limits (`MAX_PROJECTED_COMPONENT_*`) and the
    text-generation limits in the core crate remain.

- The chosen limits on resident image programs are removed:
  `MAX_IMAGE_PROGRAM_STAGES`, `MAX_IMAGE_PROGRAM_VALUES`,
  `MAX_IMAGE_PROGRAM_INPUTS`, `MAX_IMAGE_PROGRAM_OUTPUTS`,
  `MAX_IMAGE_PROGRAM_VALUE_BYTES` and `MAX_IMAGE_PROGRAM_ARENA_BYTES` are no
  longer exported (a breaking change for code that names them), and the
  program, value, receipt-route, and resident PNG bound checks against them
  are gone, so their validation error text changed. What remains is physical:
  zero sizes and malformed values are refused, value and route counts beyond
  the u16 identifier width (and stage counts beyond the u16 completed-stage
  count) are refused naming that width, and byte totals that overflow 64 bits
  are refused. The input buffers copied from a caller's bytes and the resident
  handle copy are now allocated fallibly, and an allocator refusal is
  returned as the new `Error::Allocation` instead of aborting; a few other
  copies of memory the caller or the native side already holds remain
  infallible. Until the native companion is
  rebuilt, it keeps its own checks and a native refusal is what a caller sees
  for sizes it rejects.

- The chosen limits of the Krea activation feature, the executor crate, and
  the step observers are removed, in the native `krea-activation-v6` patch
  and its embedded copy, in the Rust contracts that mirrored them, and in the
  executor and observer code. The native companion must be rebuilt. The same
  rule applies per number. Per number:
  - Chosen, removed (native): 16 Mi elements in one resident input; 256 rows
    in a vector bank (the orthonormality check is quadratic in the rows and
    has no cap; it terminates because the bank is finite); 256 token ranges
    in one selection; 128 captures and 256 operations in one request; 64 MiB
    of host bytes and of device bytes in the request aggregate and in each
    capture; 16 Mi elements in each capture; 1,000,000 applications; and the
    plus or minus 64 bound on a scaled-vector strength (finite is kept, and
    so is the `0..1` fraction of the other operators, which is their
    definition rather than a size). The declared host and device budgets
    stay as the caller's own numbers and are enforced.
  - Format property, kept and named: the resident input slot is a `uint32_t`
    (the 128-input limit became a refusal beyond `UINT32_MAX`, logged by
    name); the sigma count is an `int` (the 4097-sigma check became
    `INT_MAX`); a transition-mask size that overflows `size_t` is now refused
    with a logged name, because the removed caps had been masking that
    unchecked multiplication.
  - Allocation: a resident input that device memory cannot hold is refused
    with `Logit Loom allocation refused: Krea resident input, N bytes` and the
    existing invalid-argument status, leaving nothing resident. The Rust side
    allocates the native topology sites, the capture and application result
    arrays, and the decoded input values fallibly and returns
    `Error::Allocation`.
  - Graph capacity, a new named physical bound: the upstream Krea graph holds
    a fixed `KREA2_GRAPH_SIZE` (65536) nodes and leaves and ggml aborts the
    process when it is exceeded. Removing the caps exposed that, so the entry
    refuses a request whose own tensors (counted from the ggml calls the
    patch makes, with overflow-checked arithmetic) cannot fit, and every site
    visit refuses to build more tensors than the graph has room for, each with
    a logged `Krea graph capacity: ...` message. The Rust adapter computes the
    same count from the plan and refuses before any native call
    (`Krea graph capacity: ...`). Not verified: the counts are
    read from the patch and ggml sources and were not measured against a
    running model; they are upper bounds that also count tensors that never
    reach the graph, so a request can be refused that would have fitted; the
    model's own tensor count is measured as the graph is built, not
    estimated; and the separate `MAX_GRAPH_SIZE` tensor pool of the compute
    context is larger than the graph capacity and is not checked on its own.
  - Chosen, removed (Rust): `MAX_KREA_ACTIVATION_SITES`,
    `MAX_KREA_TOKEN_RANGES`, `MAX_KREA_ACTIVATION_CAPTURES`,
    `MAX_KREA_ACTIVATION_INPUTS`, `MAX_KREA_ACTIVATION_OPERATIONS`,
    `MAX_KREA_VECTOR_RANK`, `MAX_KREA_ACTIVATION_ELEMENTS`,
    `MAX_KREA_ACTIVATION_VALUE_BYTES` and `MAX_KREA_ACTIVATION_APPLICATIONS`,
    and the 128-byte limit on an absent-mechanics profile label. These
    constants are no longer exported (a breaking change for code that names
    them) and the validation error text changed. The `u16` indices (site,
    capture, input, operation, vector rank) stay as the named format bound:
    a longer collection cannot be strictly increasing. The element limit on a
    finite event callback is replaced by the physical rule that a slice must
    fit `isize::MAX` bytes.
  - Behavior change, and where each refusal now happens. Before, plan
    validation derived a row count for an `All` selection from the 16 Mi
    element limit and refused every `All` capture whose declared element or
    device-byte bound was below that derived count or above the limit, and
    refused a range end above `16 Mi / width`. Now, at plan time (before any
    native call) a plan is refused, by a named error, for: a range selection
    whose declared element or device-byte bound is below its exact row count,
    element and byte counts that overflow 64 bits, a token count that
    overflows the `u32` token index, a collection that is not strictly
    increasing in `u16` indices, aggregate retained bytes above the declared
    plan budgets, and a plan whose graph tensor estimate exceeds the upstream
    graph capacity (`Krea graph capacity: ...`, the same count as the native
    entry; an `All` selection counts as a fixed number of tensors whatever its
    row count). The native entry also refuses a graph estimate over the
    capacity, with the named log `Krea graph capacity: ...`, and a range
    selection above its capture's `maximum_elements`, which returns the
    invalid-argument status without a log. What can only be decided when the request runs, because the
    live row counts exist only then:
    - A range end beyond the live token domain: the graph builder cannot
      select it and the request fails with the native-error status. The
      companion's error log names the capture or operation and the site
      ("could not select its requested token range") but not the live length.
    - A donor input whose row count differs from an `All` selection: the Rust
      check is skipped because the count is unknown, and the transform fails
      the request with the native-error status. The log names the operation
      and site ("transform construction failed") but not the row mismatch.
    - The per-capture `maximum_elements`, `maximum_host_bytes` and
      `maximum_device_bytes` of an `All` capture are not read by the native
      side at run time. They are checked in the Rust plan only against the
      plan aggregates (their sum must not exceed the plan's host and device
      budgets). What enforces the real sizes at run time is the plan's
      aggregate `maximum_host_bytes` (checked per event before each copy) and
      `maximum_device_bytes` (checked per site against resident inputs plus
      snapshots); an `All` capture can therefore exceed its own per-capture
      bounds without a refusal as long as the aggregates hold.
    - The model's own tensors leaving room in the graph (see above). The
      per-visit check counts only tensors created up to each visited site;
      tensors the model creates after the last visited site are not covered.
    Resident inputs the removed limits used to refuse (more than 128 inputs,
    rank above 256, more than 16 Mi elements, budgets above 64 MiB) are now
    refused only when device memory cannot hold them: the import fails with
    `Logit Loom allocation refused: Krea resident input, N bytes` and the
    invalid-argument status, leaving nothing resident; a count beyond
    `UINT32_MAX` inputs is refused by its own named log.
  - Executor and observers, chosen, removed: `MAX_EXECUTION_BUFFERS` (64,
    unused), `MAX_MEDIA_TYPE_BYTES` (128; non-empty and NUL-free remain, the
    latter because a C string cannot carry a NUL), `MAX_WHOLE_GENERATION_INPUT_BYTES`
    and `MAX_WHOLE_GENERATION_OUTPUT_BYTES` (16 Mi; the request input must
    still match its declared length and the output must fit the caller's
    nonzero bound), `MAX_WHOLE_GENERATION_EVIDENCE` (16) and
    `MAX_WHOLE_GENERATION_EVIDENCE_BYTES` (1 Mi), and the 32-observer limit
    of a step-observer set (at least one remains required). The public
    constants are no longer exported (a breaking change for code that names
    them) and the error text changed.
  - Not changed: `MAX_PROJECTED_COMPONENT_*` (host-side file transform whose
    removal needs fallible allocation and a typed error in a crate that has
    none; a separate change) and the core text-generation limits.

- `MAX_PROMPT_BYTES` and the 4 MiB byte limit on the image prompt and the
  negative prompt are removed. A prompt is refused only when it is empty
  (positive prompt) or contains NUL. How long a prompt may be is the text
  encoder's and the caller's admission to decide, not a chosen byte count.
  The public constant is removed (a breaking change for code that names it),
  the validation error text changed, and the native image-v2 patch no longer
  checks the prompt length, so the native companion must be rebuilt.

### Changed

- The minimum supported Rust version is 1.101.0.
- The stable-diffusion.cpp companion is rebuilt on upstream
  `2988060a4338a5dcd94721c964a8e87003c1ac8b` (ggml `d25b121c`) instead of
  `ea4e566c` (ggml `eced84c8`). Every patch is ported; the companion ABI
  header is unchanged. Three patches are new: `upstream-parity-v23`,
  `sealed-sources-v23` and `igpu-capacity-v23` (a backport of the
  unmerged upstream commit `cdc66779`). The adapter now requires the new upstream commit, and the Krea
  activation implementation digest changes with the ported v6 patch bytes.
  Both upstream trees are vendored as plain-file exports under
  `native/stable-diffusion.cpp/upstream/`; `scripts/prepare-sdcpp.sh` no
  longer clones, checks out, or initializes a submodule, and refuses a
  vendored tree whose SHA-256 identity differs.

### Added

- `DistributionProbe::with_logprobs(top_n)` (logit-loom-llamacpp): the same
  leading native stage also records, per accepted token, the emitted token's
  log-probability from the raw (untouched) logits by max-shifted
  log-sum-exp in `f64`, and the `top_n` most probable raw alternatives, most
  probable first with ties by lower token id. `top_n` is limited only by the
  vocabulary; `0` records the emitted token only. `TokenLogprobs` and
  `TopLogprob` carry token ids and log-probabilities, never text. One record
  is made per `accept`, in order; a row that is not a full identity-ordered
  view, or that holds NaN or `+inf`, yields an unmeasured placeholder, and a
  `-inf` logit yields a `-inf` log-probability. `logprobs` snapshots,
  `drain_logprobs` takes, and `clear_logprobs` discards the undrained
  records so long generations do not grow without bound; a panicking
  callback makes them return `None`. Selection stays bit-identical. No unsafe
  code is added and no serialized shape changes.

- `DistributionProbe` (logit-loom-llamacpp): a read-only native
  `llama_sampler` that leads a chain the caller samples natively. It copies
  the untouched candidate row in `apply` and measures it against the chosen
  token in `accept`, never writing the candidates, so selection is
  bit-identical. Rows it cannot measure (sorted or partial views) are
  counted, not guessed. This is the adapter's only unsafe code, confined to
  the private `native_stage` module; the crate root now denies rather than
  forbids unsafe code, and `SAFETY.md` states the contract.
- `DistributionSummary` and `DistributionReport`: a running record of
  measured tokens, closing into mean, trailing-window and lowest
  rolling-window entropy, the sustained-collapse onset, steered tokens, and
  mean surprisal.
- `ReasoningBudget`, a `LogitTransform` that bounds a reasoning block: after
  `budget` admitted tokens inside it without the closing tag, every candidate
  but the next token of a forced-close sequence is masked until that
  sequence is complete. It ports llama.cpp's `common/reasoning-budget.cpp`
  state machine (idle, counting, forcing, done, re-arming on a new block), so
  `accept` alone mirrors the native sampler exactly for accounting. It starts
  inside the block when told the prompt opened it. `ReasoningBudgetReport`
  reads the forced-close count after the transform has moved into a
  pipeline. The one divergence is that the native sampler's wait for UTF-8
  completion is not modelled. `ReasoningStart` (`Outside`, `Inside`,
  `Closing`) says where each call starts and restarts on reset. `Closing`
  forces the close from the first token, for a caller that ends a thought
  early, such as a loop correction. `in_block` and `force_close` (the port
  of `common_reasoning_budget_force`) serve an accept-only mirror. A close
  the caller forces is the caller's to record and is not counted in the
  report.
- `TokenDistribution::measure`, the raw next-token distribution one sampled
  token came from: Shannon entropy, the sampled and top log-probabilities,
  the top token, and the top-1 logit margin, all in nats, in two passes over
  the vocabulary (eight-lane `wide` accumulation). Masked `-inf` logits carry
  no mass; NaN, `+inf`, and fully masked rows are refused.
- `Observer::wants_distribution` / `Observer::on_distribution` and
  `ObserverSet::{wants_distribution, observe_distribution}`: an observer may
  opt in to receive each admitted token's `TokenDistribution` immediately
  before its `on_token`. Both methods have defaults, so existing observers are
  unchanged. `Session::generate` and `Session::generate_v2` measure only while
  some observer asks, on the row before any transform stage; selection is
  unaffected.

- `logit_loom_llamacpp::binding_compatibility_label()`, the compile-time
  native build label that `Runtime::identity` hashes, exposed as a free
  function so a downstream can derive its own implementation identity from
  the exact linked binding, llama.cpp revision, adapter version, target, and
  backend features before a `Runtime` exists.
- `SessionOptions::kv_cache_type` (`KvCacheType::{F16, Q8_0, Q4_0}`, applied
  to both keys and values) and `SessionOptions::flash_attention`
  (`FlashAttention::{Auto, Enabled, Disabled}`). Validation refuses a
  quantized cache with flash attention disabled, the constraint llama.cpp
  enforces at context creation.
- `ContextCompatibility`, the public identity every llama.cpp checkpoint is
  bound to: the runtime identity, the session options, the `ContextKind`
  (`Ordinary` or `Mtp`), and the reserved recurrent-state slots, with a
  `digest()` a downstream can compute for a context it allocates itself.
  `KvCacheType::{is_quantized, native}` and `FlashAttention::native` are
  public so such a downstream applies the identical native settings.
- `generation_bench` example: prefill and decode throughput plus captured
  state size for one model at one `SessionOptions` geometry, one JSON line
  per repeat carrying the `ContextCompatibility` digest, so a sweep can
  compare geometries by the identity a checkpoint would actually bind to.
  `--native-logs on` keeps the native llama.cpp log for load diagnosis.
- `mtp_probe` example reports wall time and tokens per second alongside the
  draft acceptance counts.

### Changed

- `llama-cpp-4` pinned to 0.7.0 (llama.cpp `22397c31a0`, build b10881, up
  from `0adcc3bb5` b10502). The binding's `dflash2` feature is gone because
  DFlash2 merged upstream; `LlamaSampler::try_sample` and `try_accept` now
  report `ShimError` instead of a static string. Saved context state written
  under 0.6.1 does not load under 0.7.0 (upstream session format bump).

- The llama.cpp checkpoint compatibility identity moved from
  `llamacpp-session-compatibility-v3` to `-v4` because it now binds the
  key/value cache type and the flash-attention policy. Checkpoints captured
  by earlier releases are incompatible and restore fails typed, as before.
- `SessionOptions` gained fields; struct literals must spread
  `..SessionOptions::default()` to keep the previous exact f16, auto
  flash-attention behaviour.
- `KreaDiscreteFlowScheduleV1`, a bounded, versioned implementation of the
  Krea 2 discrete-flow Euler inference grid with exact floating-point boundary
  identity and published Turbo defaults.
- `krea2_reference_probe` example: a standalone daemon-free probe that runs
  one exact Krea 2 request without and with a reference image and reports
  saturation plus 8/16-pixel grid-edge mosaic statistics for the
  reference-binding corruption signature.

### Fixed

- Krea 2 reference-image requests now fail with a typed native error when the
  loaded Qwen3-VL text encoder has no vision weights
  (`logit-loom-krea-reference-guard-v16.patch`). Krea 2 reference
  conditioning implements the community edit-LoRA protocol, which encodes
  every reference both into the Qwen3-VL multimodal context and as
  timestep-zero DiT tokens; a text-only encoder silently dropped the
  multimodal half and the base model cannot consume appended reference
  tokens, so every reference-bound generation deterministically degraded
  into a per-latent-cell mosaic instead of failing.

## [0.2.1] - 2026-08-03

### Fixed

- Packaged the exact Krea activation patch inside
  `logit-loom-diffusion-sdcpp` so the published crate compiles independently
  of the repository layout. Release validation now requires the packaged copy
  to match the canonical native patch byte-for-byte and to appear in the crate
  archive; the existing implementation identity is unchanged.

## [0.2.0] - 2026-08-03

### Added

- `logit-loom-runtime`, an explicit higher-level local llama.cpp façade for
  model loading, exact text replacement/append, bounded one-shot and stateful
  generation, checkpoints, and typed steering scopes.
- Bounded pipeline and observer builders with versioned automatic identities
  for first-party rank bias, token bias, and cooperative cancellation.
- Runtime examples for model-free mechanics, local generation, and
  compatibility-checked checkpoint branching.
- Eight end-to-end mechanical experiment runbooks with compiled text and image
  examples, structured JSON reports, success criteria, variations, and failure
  diagnosis for checkpoints, transforms, exact bytes, stopping, cancellation,
  scoped `LoRA`, direct-RGB state, and latent state.
- A bounded optional-model catalog and repository-local acquisition tooling for
  exact, caller-fetched Qwen3 0.6B Q8_0, MiniT2I-B/16, and Krea 2 Turbo
  artifacts, with pinned revisions, weight hashes, no-network dry runs, local
  verification, and explicit gated-license acknowledgement.
- A bounded path-free acquisition report recording exact verified artifacts
  for Qwen, MiniT2I, and Krea across repository fetches and caller-managed
  stores.
- Exact Qwen profile loading with pre/post native artifact verification and a
  deterministic checkpoint replay example.
- `logit-loom-diffusion`, with backend-neutral tensor, schedule, plan,
  checkpoint, transactional intervention, observer, and receipt contracts.
- `logit-loom-executor`, with transport-neutral worker-local lifecycle,
  exact borrowed-buffer, cancellation, cleanup-receipt, and classified-failure
  contracts.
- Serializable whole-image execution plans and receipts for exact
  text-to-image, image-to-image, inpaint, outpaint, VAE, LoRA, installed
  operator, observation, placement, and buffer mechanics.
- `logit-loom-diffusion-sdcpp`, a safe adapter over companion ABI version 2 for
  an exact pinned stable-diffusion.cpp revision, with explicit accelerator
  placement and focused unsafe-boundary tests.
- Stable-diffusion.cpp image ABI version 3 and safe adapter contract version 9,
  with direct caller-owned RGB output, bounded source/mask/reference inputs,
  negative conditioning, fixed request-local LoRA stacks with verified tensor
  participation and cleanup, direct Krea VAE encode/decode, lifecycle epochs,
  and reuse-aware error classification.
- Exact native Euler continuation from authenticated post-step diffusion
  checkpoints. The companion initializes the latent from the captured finite
  state and begins at the recorded next transition, so completed denoise steps
  are not replayed.
- Checkpoint-aware whole-image execution that distinguishes terminal
  cancellation from scheduler suspension, publishes no output while
  suspended, resumes directly at the authenticated next Euler transition, and
  binds all generation and observation segments into one terminal receipt.
- Checkpoint-aware resident image-program execution with distinct suspension
  probes, bounded authenticated live-value capture, confirmed arena teardown,
  exact in-stage scheduler restoration, completed-prefix retention, and
  output-free resume across multi-stage native and deterministic graphs.
- Version-two whole-image plans and stable-diffusion.cpp lowering for
  authenticated checkpoint envelopes, installed scheduler-state operators,
  observations, exact post-step cancellation, bounded deterministic RGB8
  compositing, explicit output routes, and cleanup disposition.
- A default-built `ImageProgramPlanV1` family for bounded resident staged image
  graphs, with typed single-assignment values, multi-native and VAE chaining,
  deterministic joins, checkpoint conversion, liveness-derived arena limits,
  completed-stage receipts, cleanup uncertainty, and deployment measurements
  outside deterministic identity.
- Model-block application ABI version 5 and safe adapter contract version 7,
  with native Krea graph-branch accounting, exact selected-transition bitmaps,
  loaded-topology evidence, request-local cleanup confirmation, and a separate
  digest-bound `ModelBlockApplicationReceiptV1`.
- Krea activation ABI version 6 and safe adapter contract version 8, with
  runtime-derived sites, exact token/CFG/boundary selection, resident sealed
  donor and vector inputs, same-run device-snapshot donors, ordered transplant
  and projection operations, exact callback/resource/placement evidence,
  same-session reuse, and idempotent cleanup poisoning.
- A deterministic create-new projected SafeTensors component transform with
  exact source, topology, orthonormal basis, formula, implementation, output,
  and per-tensor before/after lineage; source and unselected bytes are
  preserved.
- A reproducible native companion patch/build script, model-free ABI probe,
  complete MiniT2I and Krea checkpoint experiments, and an output-free
  model-acceptance report schema.
- Native per-step denoiser-plus-Euler timing returned as non-deterministic
  deployment measurements outside receipts and content identities.
- Retained, output-free Vulkan acceptance reports for exact Qwen checkpoint
  replay and MiniT2I and Krea unchanged/intervened checkpoint branches,
  including Krea deployment timing and qualified memory observations.
- First-class Qwen, MiniT2I, and Krea catalog status, with repository checks
  requiring passed profiles to retain a matching passed acceptance report.
- A phased first-class model integration plan with separate text, compact
  image, advanced image, and release gates.
- An unpublished partial `logit-loom-tokenizer` workspace crate containing
  versioned identities; a safe Gigatoken-derived ranked-BPE kernel with pinned
  packed-SIMD mechanics; reusable direct/count sinks; a bounded caller-sized
  pool; exact-oracle qualification receipts; cancellation; batch/scatter;
  token-aware chunking; and collision-checked cache primitives.
- A higher-level interface guide covering ownership, ordering, identities,
  exact bytes, concurrency boundaries, checkpoints, steering, and low-level
  escape hatches.
- Backend-neutral, versioned text topology, activation capture, vector-bank,
  ordered activation-program, provisional telemetry, target-authoritative
  speculation, checkpoint-envelope, and aggregate V2 mechanics contracts.
- A deterministic content-free activation accumulator for bounded group means,
  paired differences, and optional unit normalization without prompt or
  semantic labeling.
- Exact llama.cpp topology/profile validation, bounded activation capture,
  transactional scaled-add and projection-removal operators, and one-sequence
  target-authoritative MTP and EAGLE-3 generation with explicit target/draft
  activation policies, pre-allocation native-pair compatibility checks, and
  admitted/rejected proposal receipts.
- A caller-supplied-model MTP example that writes arbitrary generated token
  bytes without assuming UTF-8.
- Reusable process-local MTP/EAGLE-3 checkpoints with exact target, draft,
  implementation, opaque sampler, activation, stop-prefix, causal, boundary,
  and parent lineage plus fail-before-allocation branch restore.
- Ordered aggregate text steering that applies multiple `LoRA`s and an
  optional control vector as one scope, rolls back partial application,
  removes resources in reverse order, and poisons cleanup uncertainty.
- `execute_text_mechanics`, a whole-operation llama.cpp lowerer for
  `TextMechanicsPlanV2` that preflights every topology, callback, activation,
  steering, and checkpoint identity; composes ordinary or target-authoritative
  speculative execution; supports controlled-prefill cancellation; and emits
  exact terminal and cleanup evidence.
- Aggregate ordinary checkpoints that retain an opaque native sampler and
  cross-operation stop prefix while binding causal state to the complete
  mechanics which built it, plus speculative continuation that reapplies and
  clears exact target steering before quiescent successor capture.

### Changed

- Updated direct `sha2`, `libloading`, and `wide` dependencies to their current
  compatible major releases, refreshed compatible transitive crates, retained
  exact lowercase SHA-256 identities, and advanced the ranked-BPE
  implementation identity to bind `wide` 1.6.0.
- Newly loaded stable-diffusion.cpp sessions now begin at nonzero runtime epoch
  `1`, so first-operation Krea activation receipts have a valid stale-handle
  identity before any explicit session clear.
- Resident native stages now accept bounded tight RGB8/RGBA8 reference images
  at their own serialized dimensions while source images and masks remain
  canvas-bound. Lowering preserves the exact reference bytes and geometry; no
  serialized shape, native ABI, or digest domain changed.
- The text adapter now pins registry-published public `llama-cpp-4` 0.5.0 at
  source revision `f1c5dd05906a11aee5c2eaf1265851bf29752d67`, carrying llama.cpp
  `221f0f6356efe2260023208365705ec5d5a7c8f5` (`b10235`); source builds no
  longer require an adjacent checkout or Git dependency.
- The binding successor is part of upstream `eugenehp/llama-cpp-rs`; its 0.5.0 registry publication satisfies the adapter packaging gate.
- The successor binding validates speculative context shape and lifecycle,
  bounds copied prompt/state data, admits the `gpt-oss` EAGLE-3 v3 terminal
  extraction site, and converts missing EAGLE extraction output and C++
  exceptions into failures before they can cross the Rust FFI boundary. It
  also provides allocation-reusing tokenization/raw-piece sinks and a
  count-only query for bounded coordinator utility work.
- Native checkpoint compatibility now binds the exact safe-binding source and
  literal llama.cpp revisions through new binding and session digest domains.
- Release validation now rejects path and Git `llama-cpp-4` successors so the
  adapter cannot be mistaken for a crates.io-ready package.
- The RustSec gate records one narrow informational exception for the
  unmaintained `paste` dependency inherited through pinned `tokenizers`
  0.23.1; vulnerabilities and every other warning remain denied.
- Prepared the publishable workspace crates and exact internal dependencies
  for the coordinated `0.2.0` release; the partial tokenizer crate remains
  explicitly unpublished.
- The stable-diffusion.cpp adapter now requires the image-v2 symbol set; a
  companion carrying only the earlier step-v1 surface is rejected at load.
- Stable-diffusion.cpp generation receipts now bind the exact session epoch
  used by the operation; serialized experiment receipt identities advance to
  `sdcpp-generation-receipt-v2`.
- Checkpoint restore now reconstructs the next-token logit boundary after
  loading llama.cpp causal-memory bytes; failed final-position removal or
  re-decode poisons the session instead of sampling stale logits.
- The stable-diffusion.cpp companion suppresses its fallback stdout progress
  renderer so image examples preserve a single valid structured-report stream.
- Diffusion component identifiers accept the catalog's bounded lowercase
  dotted slugs, including `wan-2.1-vae`.
- Model tooling and release checks invoke the unpublished workspace xtask
  package explicitly and no longer depend on a caller-local Cargo alias.
- Root, crate, capability, architecture, compatibility, getting-started, and
  release documentation now describe the expanded text, model-catalog, and
  diffusion workspace.

## [0.1.1] - 2026-07-23

### Added

- Tag-gated, OIDC-authenticated publishing for the coordinated crates.io
  workspace release.

### Changed

- Release validation now binds the release tag, shared workspace version, dated
  changelog entry, clean repository checks, and exact-lockfile RustSec audit
  before any crate is published.

## [0.1.0] - 2026-07-23

### Added

- `logit-loom-core` backend-neutral plans, identities, and mechanical receipts.
- `logit-loom` ordered transactional transforms, exact-byte observers,
  cooperative cancellation, and first-party bias transforms.
- Backend-selected candidate-view execution for custom native adapters, with
  sparse-bound checks and transactional write-back.
- Validated token-ID deserialization and explicit DRY/Mirostat sampler bounds.
- `logit-loom-llamacpp` prefill, bounded generation, native sampler
  composition, checkpoints, `LoRA`, and control-vector scopes.
- Conservative session poisoning after an unobserved steering-cleanup failure
  or partial native checkpoint restore.
- Public architecture, compatibility, contribution, security, and release
  documentation.
- Scheduled and dependency-change RustSec advisory auditing in hosted CI.
- Compile-tested crate-level guides plus runnable plan, transform, and
  exact-byte observer examples.
- Focused accounting, lifecycle, first-party transform, and native-option
  boundary tests.
- Validating `StateSnapshot` reconstruction and ownership APIs for
  application-defined checkpoint persistence.
- A shared-family project logo, editable social card, rendered sharing image,
  and public brand guidance.
- Up-front README rationale and mechanically scoped use cases.

### Changed

- `GenerationPlanV2` adds bounded eager/lazy grammar activation with exact
  ordered pattern/token triggers while preserving every v1 generation shape
  and digest unchanged.
- Structured projection now binds caller-owned compiler, validator, grammar,
  and exact-byte feedback identities; the llama.cpp controller restores one
  exact boundary after cancellation or rejection and exposes only
  caller-explicit bounded retries.
- Transform invocations now require consecutive zero-based steps, and
  backend-selected candidate views reject duplicate token identifiers.
- Observer delivery now requires a preceding poll, enforces the requested
  token bound, and treats a cooperative stop as terminal for the call.
- Transform token admission now requires an unmatched successful invocation;
  controlled-prefill polling and stopping enforce the same lifecycle cadence.
- In-progress prefill accounting is represented explicitly, with the prefill
  receipt digest domain advanced to `prefill-receipt-v2`; it cannot be supplied
  as a terminal monitor finish.
- Grammar strings, first-party token-bias inputs, and generation collections
  now have explicit public bounds.
- Prefill progress requires a nonzero request, and Mirostat v2 requires the
  unused v1-only window field to remain zero.
- Generation-plan bias token IDs must be unique, and the native adapter rejects
  bias IDs outside the loaded model vocabulary.
- Native tokenization inputs are bounded and reject NUL bytes before entering
  the binding.
- Caller-supplied token IDs are checked against the loaded vocabulary before
  detokenization, prefill, decode, or checkpoint restore.
- Receipt position checks reject arithmetic overflow instead of accepting
  saturated accounting.
- Pipeline and checkpoint receipts validate structural identities and
  accounting before producing a digest.
- `Session::clear` now returns `Result` so a poisoned session cannot mutate
  native causal state through an infallible escape hatch.
- Checkpoint restore verifies the recorded opaque state byte count.
- Checkpoint receipts use `checkpoint-receipt-v2`; their backend identity now
  binds exact session allocation options, and restore rejects positions beyond
  the destination context before calling native code.
- Partial native checkpoint restore now poisons the session; poisoned mutation
  reports `Error::Poisoned` and `Session::poison_reason` exposes the retained
  cause.
- Model and `LoRA` files now use distinct artifact digest domains.
- Crate manifests no longer declare unused direct or development dependencies.
- Public error and native placement enums are non-exhaustive so compatible
  releases can add variants without breaking downstream matches.
- Native repetition and DRY samplers are seeded from causal history without
  advancing the output grammar through prompt tokens.
- Model and `LoRA` loading reject files whose content identity changes across
  the native load operation.

[Unreleased]: https://github.com/paudley/logit-loom/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/paudley/logit-loom/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/paudley/logit-loom/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/paudley/logit-loom/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/paudley/logit-loom/releases/tag/v0.1.0
