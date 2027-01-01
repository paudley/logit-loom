// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-owner causal sessions, generation, and checkpoints.

use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::context::params::{LlamaContextParams, LlamaContextType};
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use llama_cpp_4::token::data::LlamaTokenData;
use llama_cpp_4::token::data_array::LlamaTokenDataArray;
use logit_loom::{
    ActivationPhaseV1, ActivationTelemetryDispositionV1, CheckpointReceipt, ControlFlow, Digest,
    GenerationFinish, GenerationPlan, GenerationPlanV2, GenerationReceipt, ObservedToken,
    ObserverSet, Pipeline, PrefillFinish, PrefillMonitor, PrefillProgress, PrefillReceipt,
    SteeringKind, TokenDistribution, TokenId,
};

use crate::{
    ActivationCaptureOutput, ActivationConfiguration, ActivationProgramOutput, Error, Model,
    Runtime,
    activation::ActivationController,
    error::native,
    sampler::{build_sampler, build_sampler_v2},
};

const STATE_BYTES_DOMAIN: &str = "llamacpp-state-bytes-v1";
const TOKEN_HISTORY_DOMAIN: &str = "llamacpp-state-token-history-v1";

/// Storage type of the attention key/value cache.
///
/// Applied to both keys and values. Anything other than [`KvCacheType::F16`]
/// is lossy: saved state is smaller and the produced logits differ from the
/// exact cache, so it is part of the session's compatibility identity and a
/// checkpoint never restores across a different cache type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheType {
    /// Exact half-precision cache, llama.cpp's default.
    #[default]
    F16,
    /// 8-bit block quantization with a 32-element block.
    Q8_0,
    /// 4-bit block quantization with a 32-element block.
    Q4_0,
}

impl KvCacheType {
    /// Whether the cache is lossy relative to the exact `f16` cache.
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F16)
    }

    /// The llama.cpp element type, for a downstream that allocates a native
    /// context of its own and must apply the same setting.
    #[must_use]
    pub const fn native(self) -> llama_cpp_4::quantize::GgmlType {
        match self {
            Self::F16 => llama_cpp_4::quantize::GgmlType::F16,
            Self::Q8_0 => llama_cpp_4::quantize::GgmlType::Q8_0,
            Self::Q4_0 => llama_cpp_4::quantize::GgmlType::Q4_0,
        }
    }
}

/// Flash-attention policy for the context.
///
/// llama.cpp requires flash attention for a quantized value cache, so it
/// promotes [`FlashAttention::Auto`] to enabled for such a session, and
/// [`FlashAttention::Disabled`] is rejected at validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlashAttention {
    /// llama.cpp resolves the kernel from the model and the active backend.
    #[default]
    Auto,
    /// Flash attention is required.
    Enabled,
    /// Flash attention is refused.
    Disabled,
}

impl FlashAttention {
    /// The llama.cpp flash-attention setting, for a downstream that
    /// allocates a native context of its own and must apply the same policy.
    #[must_use]
    pub const fn native(self) -> llama_cpp_4::context::params::LlamaFlashAttnType {
        match self {
            Self::Auto => llama_cpp_4::context::params::LlamaFlashAttnType::Auto,
            Self::Enabled => llama_cpp_4::context::params::LlamaFlashAttnType::Enabled,
            Self::Disabled => llama_cpp_4::context::params::LlamaFlashAttnType::Disabled,
        }
    }
}

/// Context-allocation options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionOptions {
    /// Maximum causal context size.
    pub context_size: NonZeroU32,
    /// Maximum logical tokens per decode batch.
    pub batch_size: u32,
    /// Maximum physical tokens per decode micro-batch.
    pub micro_batch_size: u32,
    /// Host orchestration threads used by llama.cpp.
    pub threads: i32,
    /// Storage type of the attention key/value cache.
    pub kv_cache_type: KvCacheType,
    /// Flash-attention policy.
    pub flash_attention: FlashAttention,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            context_size: const { NonZeroU32::new(4_096).unwrap() },
            batch_size: 512,
            micro_batch_size: 512,
            threads: 4,
            kv_cache_type: KvCacheType::F16,
            flash_attention: FlashAttention::Auto,
        }
    }
}

impl SessionOptions {
    fn validate(self) -> Result<(), Error> {
        let maximum_native_context = u32::try_from(i32::MAX).unwrap_or(u32::MAX);
        if self.batch_size == 0
            || self.micro_batch_size == 0
            || self.micro_batch_size > self.batch_size
            || self.batch_size > self.context_size.get()
            || self.context_size.get() > maximum_native_context
            || self.threads <= 0
        {
            return Err(Error::Invalid(
                "session requires 0 < micro_batch <= batch <= context and positive threads"
                    .to_owned(),
            ));
        }
        if self.kv_cache_type.is_quantized() && self.flash_attention == FlashAttention::Disabled {
            return Err(Error::Invalid(
                "a quantized key/value cache requires flash attention".to_owned(),
            ));
        }
        Ok(())
    }
}

/// The kind of native context a session allocates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContextKind {
    /// An ordinary causal context.
    #[default]
    Ordinary,
    /// A context carrying the model's multi-token-prediction draft graph.
    Mtp,
}

impl ContextKind {
    const fn native(self) -> LlamaContextType {
        match self {
            Self::Ordinary => LlamaContextType::Default,
            Self::Mtp => LlamaContextType::Mtp,
        }
    }
}

/// Everything a saved native state is bound to besides the model and tokens.
///
/// Two contexts with equal compatibility can exchange saved state; a
/// checkpoint's `backend` digest is [`ContextCompatibility::digest`]. Every
/// field is what was requested at allocation, so a policy llama.cpp resolves
/// at load (an `Auto` flash-attention kernel, a promoted quantized-cache
/// setting) is still bound by the request that produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextCompatibility {
    /// The linked binding identity, [`Runtime::identity`].
    pub runtime: Digest,
    /// The allocation options.
    pub options: SessionOptions,
    /// The native context kind.
    pub context: ContextKind,
    /// Recurrent-state snapshot slots (`n_rs_seq`) the context reserved.
    pub recurrent_state_slots: u32,
}

const CONTEXT_COMPATIBILITY_DOMAIN: &str = "llamacpp-session-compatibility-v4";

impl ContextCompatibility {
    /// Returns the domain-separated digest of this compatibility.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let options = self.options;
        let mut bytes = Vec::with_capacity(self.runtime.as_str().len() + 26);
        bytes.extend_from_slice(self.runtime.as_str().as_bytes());
        bytes.extend_from_slice(&options.context_size.get().to_le_bytes());
        bytes.extend_from_slice(&options.batch_size.to_le_bytes());
        bytes.extend_from_slice(&options.micro_batch_size.to_le_bytes());
        bytes.extend_from_slice(&options.threads.to_le_bytes());
        bytes.push(match options.kv_cache_type {
            KvCacheType::F16 => 0,
            KvCacheType::Q8_0 => 1,
            KvCacheType::Q4_0 => 2,
        });
        bytes.push(match options.flash_attention {
            FlashAttention::Auto => 0,
            FlashAttention::Enabled => 1,
            FlashAttention::Disabled => 2,
        });
        let context = match self.context {
            ContextKind::Ordinary => 0_u32,
            ContextKind::Mtp => 1_u32,
        };
        bytes.extend_from_slice(&context.to_le_bytes());
        bytes.extend_from_slice(&self.recurrent_state_slots.to_le_bytes());
        Digest::of_bytes(CONTEXT_COMPATIBILITY_DOMAIN, &bytes)
    }
}

/// Result of one plain or controlled prefill call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillOutput {
    /// Tokens admitted by this call.
    pub admitted_tokens: u64,
    /// Final causal position.
    pub position: u64,
    /// Controlled-prefill accounting when an observer was supplied.
    pub receipt: Option<PrefillReceipt>,
}

/// Successful bounded generation output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationOutput {
    /// Exact, potentially non-UTF-8 generated bytes.
    pub bytes: Vec<u8>,
    /// Causally admitted generated token IDs.
    pub tokens: Vec<TokenId>,
    /// Complete mechanical receipt.
    pub receipt: GenerationReceipt,
}

pub(crate) struct StatefulGenerationOutput {
    pub(crate) output: GenerationOutput,
    pub(crate) sampler: LlamaSampler,
    pub(crate) stop_tail: Vec<u8>,
}

impl GenerationOutput {
    /// Returns generated bytes as UTF-8 when the complete output is valid.
    ///
    /// # Errors
    ///
    /// Returns the standard UTF-8 error for arbitrary model bytes.
    pub fn text(&self) -> Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(&self.bytes)
    }
}

/// Opaque llama.cpp causal state with compatibility-bound identity metadata.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    bytes: Vec<u8>,
    tokens: Vec<TokenId>,
    receipt: CheckpointReceipt,
}

impl StateSnapshot {
    /// Reconstructs a checkpoint from caller-owned storage.
    ///
    /// This validates internal byte count, state identity, token lineage, and
    /// position. [`Session::restore_state`] separately verifies the model,
    /// backend build, and session allocation identities before passing bytes to
    /// llama.cpp.
    ///
    /// # Errors
    ///
    /// Returns an error for empty state bytes or inconsistent metadata.
    pub fn from_parts(
        bytes: Vec<u8>,
        tokens: Vec<TokenId>,
        receipt: CheckpointReceipt,
    ) -> Result<Self, Error> {
        let snapshot = Self {
            bytes,
            tokens,
            receipt,
        };
        snapshot.validate_contents()?;
        Ok(snapshot)
    }

    /// Returns opaque native state bytes covered by the checkpoint receipt.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the exact causal tokens represented by the state.
    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Returns serializable, compatibility-bound checkpoint metadata.
    #[must_use]
    pub const fn receipt(&self) -> &CheckpointReceipt {
        &self.receipt
    }

    /// Returns all caller-owned parts for application-defined persistence.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<TokenId>, CheckpointReceipt) {
        (self.bytes, self.tokens, self.receipt)
    }

    pub(crate) fn validate_contents(&self) -> Result<(), Error> {
        if self.bytes.is_empty() {
            return Err(Error::Incompatible(
                "checkpoint state bytes must not be empty".to_owned(),
            ));
        }
        let state_bytes = u64::try_from(self.bytes.len()).map_err(|_out_of_range| {
            Error::Incompatible("checkpoint state size exceeds u64".to_owned())
        })?;
        let token_count = u64::try_from(self.tokens.len()).map_err(|_out_of_range| {
            Error::Incompatible("checkpoint token count exceeds u64".to_owned())
        })?;
        if self.receipt.state != Digest::of_bytes(STATE_BYTES_DOMAIN, &self.bytes)
            || self.receipt.state_bytes != state_bytes
            || self.receipt.token_history
                != Digest::of_serializable(TOKEN_HISTORY_DOMAIN, &self.tokens)?
            || self.receipt.position != token_count
        {
            return Err(Error::Incompatible(
                "checkpoint metadata does not match state bytes or token lineage".to_owned(),
            ));
        }
        self.receipt.digest()?;
        Ok(())
    }
}

/// Single-owner llama.cpp context with explicit causal lineage.
///
/// `Session` is deliberately neither `Send` nor `Sync`. Create it inside the
/// thread that will own all mutation.
pub struct Session<'model> {
    pub(crate) context: LlamaContext<'model>,
    pub(crate) model: &'model Model,
    pub(crate) options: SessionOptions,
    pub(crate) backend: Digest,
    pub(crate) token_history: Vec<TokenId>,
    pub(crate) position: u64,
    pub(crate) active_steering: Vec<SteeringKind>,
    pub(crate) activation: Option<ActivationController>,
    pub(crate) poison_reason: Option<String>,
    thread_affinity: PhantomData<Rc<()>>,
}

impl std::fmt::Debug for Session<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Session")
            .field("options", &self.options)
            .field("position", &self.position)
            .field("tokens", &self.token_history.len())
            .field("active_steering", &self.active_steering)
            .field("has_activation", &self.activation.is_some())
            .field("healthy", &self.poison_reason.is_none())
            .finish_non_exhaustive()
    }
}

impl<'model> Session<'model> {
    pub(crate) fn new(
        model: &'model Model,
        runtime: &Runtime,
        options: SessionOptions,
    ) -> Result<Self, Error> {
        Self::new_inner(model, runtime, options, ContextKind::Ordinary, 0, None)
    }

    pub(crate) fn new_with_activation(
        model: &'model Model,
        runtime: &Runtime,
        options: SessionOptions,
        activation: ActivationConfiguration,
    ) -> Result<Self, Error> {
        Self::new_inner(
            model,
            runtime,
            options,
            ContextKind::Ordinary,
            0,
            Some(activation),
        )
    }

    pub(crate) fn new_ordinary_text_mechanics(
        model: &'model Model,
        runtime: &Runtime,
        options: SessionOptions,
        checkpoint_capable: bool,
        activation: Option<ActivationConfiguration>,
    ) -> Result<Self, Error> {
        let recurrent_or_hybrid = model.native.is_recurrent() || model.native.is_hybrid();
        let recurrent_state_slots =
            ordinary_checkpoint_recurrent_state_slots(checkpoint_capable, recurrent_or_hybrid);
        Self::new_inner(
            model,
            runtime,
            options,
            ContextKind::Ordinary,
            recurrent_state_slots,
            activation,
        )
    }

    pub(crate) fn new_speculative(
        model: &'model Model,
        runtime: &Runtime,
        options: SessionOptions,
        context: ContextKind,
        recurrent_state_slots: u32,
        activation: Option<ActivationConfiguration>,
    ) -> Result<Self, Error> {
        Self::new_inner(
            model,
            runtime,
            options,
            context,
            recurrent_state_slots,
            activation,
        )
    }

    fn new_inner(
        model: &'model Model,
        runtime: &Runtime,
        options: SessionOptions,
        context_kind: ContextKind,
        recurrent_state_slots: u32,
        activation: Option<ActivationConfiguration>,
    ) -> Result<Self, Error> {
        options.validate()?;
        let (activation, transactions) = activation
            .map(|configuration| configuration.lower(options.batch_size))
            .transpose()?
            .map_or((None, None), |(controller, transactions)| {
                (Some(controller), Some(transactions))
            });
        let mut params = LlamaContextParams::default()
            .with_n_ctx(Some(options.context_size))
            .with_n_batch(options.batch_size)
            .with_n_ubatch(options.micro_batch_size)
            .with_n_threads(options.threads)
            .with_n_threads_batch(options.threads)
            .with_cache_type_k(options.kv_cache_type.native())
            .with_cache_type_v(options.kv_cache_type.native())
            .with_flash_attn_type(options.flash_attention.native())
            .with_ctx_type(context_kind.native())
            .with_n_rs_seq(recurrent_state_slots)
            .with_offload_kqv(true);
        if let Some(transactions) = transactions {
            params = params.with_tensor_transactions(transactions);
        }
        let context = model
            .native
            .new_context(&runtime.native, params)
            .map_err(native)?;
        let recurrent_state_slots = context.n_rs_seq();
        Ok(Self {
            context,
            model,
            options,
            backend: ContextCompatibility {
                runtime: runtime.identity().clone(),
                options,
                context: context_kind,
                recurrent_state_slots,
            }
            .digest(),
            token_history: Vec::new(),
            position: 0,
            active_steering: Vec::new(),
            activation,
            poison_reason: None,
            thread_affinity: PhantomData,
        })
    }

    /// Returns the context-allocation options.
    #[must_use]
    pub const fn options(&self) -> SessionOptions {
        self.options
    }

    /// Returns the current causal position.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// Returns exact admitted token history.
    #[must_use]
    pub fn token_history(&self) -> &[TokenId] {
        &self.token_history
    }

    /// Returns whether no operation has left native state uncertain.
    #[must_use]
    pub const fn is_healthy(&self) -> bool {
        self.poison_reason.is_none()
    }

    /// Returns the retained reason native state became uncertain, if any.
    #[must_use]
    pub fn poison_reason(&self) -> Option<&str> {
        self.poison_reason.as_deref()
    }

    /// Returns the ordered session-scoped steering resources currently active.
    #[must_use]
    pub fn active_steering(&self) -> &[SteeringKind] {
        &self.active_steering
    }

    /// Returns whether this session owns a transactional activation runtime.
    #[must_use]
    pub const fn has_activation_runtime(&self) -> bool {
        self.activation.is_some()
    }

    /// Drains captured activation records and aggregate per-plan receipts.
    ///
    /// # Errors
    ///
    /// Returns an error when no activation runtime is installed or callback
    /// evidence is unavailable.
    pub fn take_activation_captures(&mut self) -> Result<ActivationCaptureOutput, Error> {
        self.ensure_healthy()?;
        self.activation
            .as_mut()
            .ok_or_else(|| Error::Invalid("session has no activation runtime".to_owned()))?
            .take_capture_output()
    }

    /// Drains successful activation write-back records and aggregate program
    /// accounting.
    ///
    /// # Errors
    ///
    /// Returns an error when no activation runtime is installed or callback
    /// evidence is unavailable.
    pub fn take_activation_program_output(&mut self) -> Result<ActivationProgramOutput, Error> {
        self.ensure_healthy()?;
        self.activation
            .as_ref()
            .ok_or_else(|| Error::Invalid("session has no activation runtime".to_owned()))?
            .take_program_output()
    }

    /// Clears native causal memory and local lineage.
    ///
    /// # Errors
    ///
    /// Returns the retained reason when the session is poisoned.
    pub fn clear(&mut self) -> Result<(), Error> {
        self.ensure_healthy()?;
        if let Some(activation) = self.activation.as_mut() {
            activation.reset()?;
        }
        self.context.clear_kv_cache();
        self.token_history.clear();
        self.position = 0;
        Ok(())
    }

    /// Admits exact tokens in bounded native batches.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty or overflowing request or native decode
    /// failure. Complete chunks admitted before a native failure remain causal.
    pub fn prefill(
        &mut self,
        tokens: &[TokenId],
        clear_first: bool,
    ) -> Result<PrefillOutput, Error> {
        self.prefill_with_monitor(tokens, clear_first, None)
    }

    /// Admits exact tokens with polling and observation at complete chunks.
    ///
    /// Cooperative stop retains every previously completed chunk. Callback
    /// failure likewise leaves already admitted native work visible so callers
    /// can inspect or checkpoint the exact prefix.
    ///
    /// # Errors
    ///
    /// Returns a validation, observer, or native decode error.
    pub fn prefill_observed(
        &mut self,
        tokens: &[TokenId],
        clear_first: bool,
        monitor: &mut PrefillMonitor,
    ) -> Result<PrefillOutput, Error> {
        self.prefill_with_monitor(tokens, clear_first, Some(monitor))
    }

    fn prefill_start(
        &self,
        tokens: &[TokenId],
        clear_first: bool,
    ) -> Result<PrefillProgress, Error> {
        let initial_position = if clear_first { 0 } else { self.position };
        let requested_tokens = u64::try_from(tokens.len())
            .map_err(|_out_of_range| Error::Invalid("prefill token count overflowed".to_owned()))?;
        let final_position = initial_position
            .checked_add(requested_tokens)
            .ok_or_else(|| Error::Invalid("prefill position overflowed".to_owned()))?;
        if final_position > u64::from(self.options.context_size.get()) {
            return Err(Error::Invalid(format!(
                "prefill would exceed context size {}",
                self.options.context_size
            )));
        }
        Ok(PrefillProgress {
            initial_position,
            requested_tokens,
            admitted_tokens: 0,
            admitted_chunks: 0,
            position: initial_position,
        })
    }

    fn prefill_with_monitor(
        &mut self,
        tokens: &[TokenId],
        clear_first: bool,
        mut monitor: Option<&mut PrefillMonitor>,
    ) -> Result<PrefillOutput, Error> {
        self.ensure_healthy()?;
        if tokens.is_empty() {
            return Err(Error::Invalid(
                "prefill tokens must not be empty".to_owned(),
            ));
        }
        self.model.validate_tokens(tokens)?;
        let mut progress = self.prefill_start(tokens, clear_first)?;
        if let Some(active) = monitor.as_deref_mut() {
            active.begin(progress)?;
        }
        if clear_first {
            self.clear()?;
        }

        let chunk_limit = usize::try_from(self.options.batch_size)
            .map_err(|_out_of_range| Error::Invalid("batch size exceeds usize".to_owned()))?;
        let isolate_last = self
            .activation
            .as_ref()
            .is_some_and(ActivationController::has_last_prefill_capture);
        let prefix_end = if isolate_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let mut offset = 0_usize;
        while offset < tokens.len() {
            let end = if offset < prefix_end {
                offset.saturating_add(chunk_limit).min(prefix_end)
            } else {
                tokens.len()
            };
            let chunk = &tokens[offset..end];
            if let Some(active) = monitor.as_deref_mut()
                && active.poll(progress)? == ControlFlow::Stop
            {
                let receipt = active.finish(PrefillFinish::Stopped)?;
                return Ok(PrefillOutput {
                    admitted_tokens: progress.admitted_tokens,
                    position: self.position,
                    receipt: Some(receipt),
                });
            }
            self.decode_tokens(
                chunk,
                ActivationPhaseV1::Prefill,
                isolate_last && end == tokens.len(),
                ActivationTelemetryDispositionV1::Admitted,
            )?;
            admit_chunk(&mut progress, chunk.len())?;
            progress.position = self.position;
            if let Some(active) = monitor.as_deref_mut()
                && active.observe_chunk(progress)? == ControlFlow::Stop
                && progress.admitted_tokens < progress.requested_tokens
            {
                let receipt = active.finish(PrefillFinish::Stopped)?;
                return Ok(PrefillOutput {
                    admitted_tokens: progress.admitted_tokens,
                    position: self.position,
                    receipt: Some(receipt),
                });
            }
            offset = end;
        }
        let receipt = monitor
            .map(|active| active.finish(PrefillFinish::Complete))
            .transpose()?;
        Ok(PrefillOutput {
            admitted_tokens: progress.admitted_tokens,
            position: self.position,
            receipt,
        })
    }

    /// Generates through optional Logit Loom transforms and observers.
    ///
    /// Transform stages see raw candidate logits before native grammar, bias,
    /// filtering, temperature, and terminal sampling. The selected token is
    /// decoded before `accept` and observer callbacks, so those callbacks see
    /// only causal admissions. An end-of-generation token is not decoded.
    ///
    /// When an observer [asks](logit_loom::Observer::wants_distribution), each
    /// admitted token is preceded by the [`TokenDistribution`] of the raw row
    /// it was sampled from, measured before any transform stage.
    ///
    /// # Errors
    ///
    /// Returns a plan, pipeline, observer, detokenization, sampling, capacity,
    /// or decode error. Native state retains every token successfully decoded
    /// before the error.
    pub fn generate(
        &mut self,
        plan: &GenerationPlan,
        pipeline: Option<&mut Pipeline>,
        observers: Option<&mut ObserverSet>,
    ) -> Result<GenerationOutput, Error> {
        plan.validate()?;
        self.ensure_generation_ready()?;
        let plan_identity = plan.digest()?;
        let sampler = build_sampler(&self.model.native, plan, &self.token_history)?;
        self.generate_inner(
            plan,
            plan_identity,
            sampler,
            Vec::new(),
            pipeline,
            observers,
        )
        .map(|output| output.output)
    }

    /// Generates with an explicit eager or lazy version-two grammar.
    ///
    /// This preserves every v1 sampler, bias, stop, transform, observer, and
    /// causal-accounting rule. The only additional mechanic is the separately
    /// versioned grammar activation contract.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::generate`], plus invalid or
    /// model-incompatible lazy-grammar triggers.
    pub fn generate_v2(
        &mut self,
        plan: &GenerationPlanV2,
        pipeline: Option<&mut Pipeline>,
        observers: Option<&mut ObserverSet>,
    ) -> Result<GenerationOutput, Error> {
        plan.validate()?;
        self.ensure_generation_ready()?;
        let plan_identity = plan.digest()?;
        let sampler = build_sampler_v2(&self.model.native, plan, &self.token_history)?;
        self.generate_inner(
            &plan.generation,
            plan_identity,
            sampler,
            Vec::new(),
            pipeline,
            observers,
        )
        .map(|output| output.output)
    }

    pub(crate) fn generate_stateful(
        &mut self,
        plan: &GenerationPlan,
        continuation: Option<(LlamaSampler, Vec<u8>)>,
        pipeline: Option<&mut Pipeline>,
        observers: Option<&mut ObserverSet>,
    ) -> Result<StatefulGenerationOutput, Error> {
        plan.validate()?;
        self.ensure_generation_ready()?;
        let plan_identity = plan.digest()?;
        let (sampler, stop_tail) = match continuation {
            Some((sampler, stop_tail)) => {
                validate_stop_tail(plan, &stop_tail)?;
                (sampler, stop_tail)
            }
            None => (
                build_sampler(&self.model.native, plan, &self.token_history)?,
                Vec::new(),
            ),
        };
        self.generate_inner(plan, plan_identity, sampler, stop_tail, pipeline, observers)
    }

    fn ensure_generation_ready(&self) -> Result<(), Error> {
        self.ensure_healthy()?;
        if self.token_history.is_empty() {
            return Err(Error::Invalid(
                "generation requires at least one prefilled token".to_owned(),
            ));
        }
        Ok(())
    }

    fn ensure_context_capacity(&self) -> Result<(), Error> {
        if self.position >= u64::from(self.options.context_size.get()) {
            return Err(Error::Invalid(
                "generation reached the configured context bound".to_owned(),
            ));
        }
        Ok(())
    }

    fn admit_token(
        &mut self,
        token: TokenId,
        sampler: &mut LlamaSampler,
        pipeline: Option<&mut Pipeline>,
    ) -> Result<(), Error> {
        self.decode_tokens(
            std::slice::from_ref(&token),
            ActivationPhaseV1::Generation,
            false,
            ActivationTelemetryDispositionV1::Admitted,
        )?;
        sampler.accept(LlamaToken::new(token.get()));
        if let Some(active) = pipeline {
            active.accept(token)?;
        }
        Ok(())
    }

    fn generate_inner(
        &mut self,
        plan: &GenerationPlan,
        plan_identity: Digest,
        mut sampler: LlamaSampler,
        mut stop_window: Vec<u8>,
        mut pipeline: Option<&mut Pipeline>,
        mut observers: Option<&mut ObserverSet>,
    ) -> Result<StatefulGenerationOutput, Error> {
        let initial_position = self.position;
        if let Some(active) = pipeline.as_deref_mut() {
            active.begin(&self.token_history)?;
        }
        if let Some(active) = observers.as_deref_mut() {
            active.begin(initial_position, plan.max_tokens)?;
        }
        let measure = observers
            .as_deref()
            .is_some_and(ObserverSet::wants_distribution);
        let mut output_tokens = Vec::new();
        let mut output_bytes = Vec::new();
        let mut finish = GenerationFinish::TokenLimit;

        for step in 0..plan.max_tokens {
            if let Some(active) = observers.as_deref_mut()
                && active.poll()? == ControlFlow::Stop
            {
                finish = GenerationFinish::ObserverStop;
                break;
            }
            self.ensure_context_capacity()?;
            let (token, distribution) =
                self.sample_token(step, &mut sampler, pipeline.as_deref_mut(), measure)?;
            if self.model.is_end_of_generation(token) {
                finish = GenerationFinish::EndOfGeneration { token };
                break;
            }

            let piece = self.model.token_piece(token)?;
            self.admit_token(token, &mut sampler, pipeline.as_deref_mut())?;
            output_tokens.push(token);
            output_bytes.extend_from_slice(&piece);
            extend_stop_window(plan, &mut stop_window, &piece);
            if let Some(active) = observers.as_deref_mut()
                && deliver_admission(
                    active,
                    distribution,
                    ObservedToken {
                        token,
                        piece: &piece,
                        position: self.position,
                    },
                )? == ControlFlow::Stop
            {
                finish = GenerationFinish::ObserverStop;
                break;
            }
            if let Some(stopped) = stop_sequence_finish(plan, &stop_window)? {
                finish = stopped;
                break;
            }
        }

        let receipt = GenerationReceipt {
            plan: plan_identity,
            initial_position,
            admitted_tokens: u32::try_from(output_tokens.len()).map_err(|_out_of_range| {
                Error::Invalid("generated token accounting overflowed".to_owned())
            })?,
            admitted_bytes: u64::try_from(output_bytes.len()).map_err(|_out_of_range| {
                Error::Invalid("generated byte accounting overflowed".to_owned())
            })?,
            final_position: self.position,
            finish,
            transform_receipt: pipeline
                .as_deref()
                .map(|active| active.receipt().digest())
                .transpose()?,
            observer_receipts: observer_receipt_digests(observers.as_deref())?,
        };
        receipt.digest()?;
        Ok(StatefulGenerationOutput {
            output: GenerationOutput {
                bytes: output_bytes,
                tokens: output_tokens,
                receipt,
            },
            sampler,
            stop_tail: checkpoint_stop_tail(plan, &stop_window),
        })
    }

    /// Samples one token, measuring its raw distribution when `measure` is set.
    fn sample_token(
        &mut self,
        step: u32,
        sampler: &mut LlamaSampler,
        pipeline: Option<&mut Pipeline>,
        measure: bool,
    ) -> Result<(TokenId, Option<TokenDistribution>), Error> {
        let mut logits = catch_unwind(AssertUnwindSafe(|| self.context.get_logits().to_vec()))
            .map_err(|_panicked| Error::Native("llama.cpp logits were unavailable".to_owned()))?;
        // A pipeline rewrites the row in place; the measurement must see what
        // the model produced, so only then is a raw copy kept.
        let raw = (measure && pipeline.is_some()).then(|| logits.clone());
        if let Some(active) = pipeline {
            active.apply_to_vocabulary(step, &self.token_history, &mut logits)?;
        }
        let data = logits
            .iter()
            .copied()
            .enumerate()
            .map(|(index, logit)| {
                let token = i32::try_from(index).map_err(|_out_of_range| {
                    Error::Native("vocabulary token identifier overflowed".to_owned())
                })?;
                Ok(LlamaTokenData::new(LlamaToken::new(token), logit, 0.0))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut candidates = LlamaTokenDataArray::new(data, false);
        sampler.apply(&mut candidates);
        let selected = candidates
            .selected_token()
            .ok_or_else(|| Error::Native("native sampler did not select a token".to_owned()))?;
        let token = TokenId::new(selected.0)?;
        let distribution = measure
            .then(|| TokenDistribution::measure(raw.as_deref().unwrap_or(&logits), token))
            .transpose()
            .map_err(|error| Error::Native(format!("raw distribution: {error}")))?;
        Ok((token, distribution))
    }

    /// Captures opaque native state and exact causal lineage.
    ///
    /// # Errors
    ///
    /// Returns an error when native state capture or identity encoding fails.
    pub fn capture_state(&mut self) -> Result<StateSnapshot, Error> {
        self.ensure_healthy()?;
        if self.activation.is_some() {
            return Err(Error::Invalid(
                "activation sessions require an activation-bound checkpoint envelope".to_owned(),
            ));
        }
        if !self.active_steering.is_empty() {
            return Err(Error::Invalid(
                "clear active steering before capturing a checkpoint".to_owned(),
            ));
        }
        self.capture_state_inner()
    }

    pub(crate) fn capture_envelope_state(&mut self) -> Result<StateSnapshot, Error> {
        self.ensure_healthy()?;
        if !self.active_steering.is_empty() {
            return Err(Error::Invalid(
                "clear active steering before capturing an aggregate checkpoint".to_owned(),
            ));
        }
        if let Some(activation) = self.activation.as_mut() {
            activation.reset()?;
        }
        self.capture_state_inner()
    }

    fn capture_state_inner(&mut self) -> Result<StateSnapshot, Error> {
        let size = self.context.state_get_size();
        if size == 0 {
            return Err(Error::Native(
                "llama.cpp returned a zero-sized state".to_owned(),
            ));
        }
        let mut bytes = vec![0_u8; size];
        let written = self.context.state_get_data(&mut bytes);
        if written == 0 || written > bytes.len() {
            return Err(Error::Native(
                "llama.cpp returned invalid state accounting".to_owned(),
            ));
        }
        bytes.truncate(written);
        let receipt = CheckpointReceipt {
            model: self.model.artifact_digest().clone(),
            backend: self.backend.clone(),
            state: Digest::of_bytes(STATE_BYTES_DOMAIN, &bytes),
            state_bytes: u64::try_from(bytes.len()).map_err(|_out_of_range| {
                Error::Native("native state size exceeds u64".to_owned())
            })?,
            token_history: Digest::of_serializable(TOKEN_HISTORY_DOMAIN, &self.token_history)?,
            position: self.position,
        };
        StateSnapshot::from_parts(bytes, self.token_history.clone(), receipt)
    }

    /// Restores an exact compatible checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an identity or native restore error. Local lineage changes only
    /// after llama.cpp accepts the complete state bytes.
    pub fn restore_state(&mut self, snapshot: &StateSnapshot) -> Result<(), Error> {
        self.ensure_healthy()?;
        if self.activation.is_some() {
            return Err(Error::Invalid(
                "activation sessions require an activation-bound checkpoint envelope".to_owned(),
            ));
        }
        if !self.active_steering.is_empty() {
            return Err(Error::Invalid(
                "clear active steering before restoring a checkpoint".to_owned(),
            ));
        }
        self.restore_state_inner(snapshot)?;
        if let Some(last_token) = snapshot.tokens.last().copied()
            && let Err(error) =
                self.refresh_logits_after_restore(last_token, snapshot.receipt.position, None)
        {
            self.record_poison(&error);
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn restore_envelope_state(
        &mut self,
        snapshot: &StateSnapshot,
        refresh_phase: Option<ActivationPhaseV1>,
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        if !self.active_steering.is_empty() {
            return Err(Error::Invalid(
                "clear active steering before restoring an aggregate checkpoint".to_owned(),
            ));
        }
        self.restore_state_inner(snapshot)?;
        if let Some(last_token) = snapshot.tokens.last().copied()
            && let Err(error) = self.refresh_logits_after_restore(
                last_token,
                snapshot.receipt.position,
                refresh_phase,
            )
        {
            self.record_poison(&error);
            return Err(error);
        }
        if let Some(activation) = self.activation.as_mut() {
            activation.reset()?;
        }
        Ok(())
    }

    pub(crate) fn refresh_restored_logits_with_active_steering(
        &mut self,
        activation_phase: Option<ActivationPhaseV1>,
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        if self.active_steering.is_empty() {
            return Ok(());
        }
        let Some(last_token) = self.token_history.last().copied() else {
            return Err(Error::Incompatible(
                "an actively steered checkpoint must contain a causal token".to_owned(),
            ));
        };
        if let Err(error) =
            self.refresh_logits_after_restore(last_token, self.position, activation_phase)
        {
            self.record_poison(&error);
            return Err(error);
        }
        if let Some(activation) = self.activation.as_mut()
            && let Err(error) = activation.reset()
        {
            self.record_poison(&error);
            return Err(error);
        }
        Ok(())
    }

    fn restore_state_inner(&mut self, snapshot: &StateSnapshot) -> Result<(), Error> {
        snapshot.validate_contents()?;
        if snapshot.receipt.model != *self.model.artifact_digest()
            || snapshot.receipt.backend != self.backend
        {
            return Err(Error::Incompatible(
                "checkpoint model or backend identity does not match".to_owned(),
            ));
        }
        if snapshot.receipt.position > u64::from(self.options.context_size.get()) {
            return Err(Error::Incompatible(
                "checkpoint position exceeds the destination context".to_owned(),
            ));
        }
        self.model.validate_tokens(&snapshot.tokens)?;
        let read = self.context.state_set_data(&snapshot.bytes);
        if read != snapshot.bytes.len() {
            let error = Error::Native(format!(
                "llama.cpp restored {read} of {} state bytes",
                snapshot.bytes.len()
            ));
            self.record_poison(&error);
            return Err(error);
        }
        self.token_history.clone_from(&snapshot.tokens);
        self.position = snapshot.receipt.position;
        Ok(())
    }

    fn refresh_logits_after_restore(
        &mut self,
        last_token: TokenId,
        position: u64,
        activation_phase: Option<ActivationPhaseV1>,
    ) -> Result<(), Error> {
        let Some((last_position, end_position)) = checkpoint_logit_refresh_range(position)? else {
            return Ok(());
        };
        let removed = self
            .context
            .clear_kv_cache_seq(Some(0), Some(last_position), Some(end_position))
            .map_err(native)?;
        if !removed {
            return Err(Error::Incompatible(
                "native memory cannot remove the final checkpoint position to refresh logits"
                    .to_owned(),
            ));
        }

        let native_position = i32::try_from(last_position).map_err(|_out_of_range| {
            Error::Incompatible("checkpoint position exceeds i32".to_owned())
        })?;
        let mut batch = LlamaBatch::new(1, 1);
        batch
            .add(
                LlamaToken::new(last_token.get()),
                native_position,
                &[0],
                true,
            )
            .map_err(native)?;
        if let (Some(activation), Some(phase)) = (self.activation.as_ref(), activation_phase) {
            activation.begin_decode(phase, false, ActivationTelemetryDispositionV1::Admitted)?;
        }
        let decode_result = self.context.decode(&mut batch);
        let callback_state = match (self.activation.as_ref(), activation_phase) {
            (Some(activation), Some(_)) => Some(activation.end_decode()),
            _ => None,
        };
        if let Err(error) = decode_result {
            return Err(native(error));
        }
        let active_decode = match callback_state {
            Some(result) => Some(result?),
            None => None,
        };
        if let Some(active_decode) = active_decode {
            let captures = self
                .context
                .tensor_transactions_mut()
                .ok_or_else(|| {
                    Error::Poisoned(
                        "activation context lost its tensor transaction state".to_owned(),
                    )
                })?
                .take_captures();
            self.activation
                .as_mut()
                .ok_or_else(|| {
                    Error::Poisoned("activation controller became unavailable".to_owned())
                })?
                .consume_captures(captures, active_decode)?;
        }
        Ok(())
    }

    pub(crate) fn decode_tokens(
        &mut self,
        tokens: &[TokenId],
        phase: ActivationPhaseV1,
        last_prefill: bool,
        disposition: ActivationTelemetryDispositionV1,
    ) -> Result<(), Error> {
        self.model.validate_tokens(tokens)?;
        let token_count = u64::try_from(tokens.len()).map_err(|_out_of_range| {
            Error::Invalid("native batch token count overflowed".to_owned())
        })?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        for (offset, token) in tokens.iter().enumerate() {
            let offset = u64::try_from(offset).map_err(|_out_of_range| {
                Error::Invalid("native batch offset overflowed".to_owned())
            })?;
            let position = self
                .position
                .checked_add(offset)
                .ok_or_else(|| Error::Invalid("native position overflowed".to_owned()))?;
            let position = i32::try_from(position).map_err(|_out_of_range| {
                Error::Invalid("native position exceeds i32".to_owned())
            })?;
            batch
                .add(
                    LlamaToken::new(token.get()),
                    position,
                    &[0],
                    offset + 1 == token_count,
                )
                .map_err(native)?;
        }
        if let Some(activation) = self.activation.as_ref() {
            activation.begin_decode(phase, last_prefill, disposition)?;
        }
        let decode_result = self.context.decode(&mut batch);
        let callback_state = self
            .activation
            .as_ref()
            .map(ActivationController::end_decode);
        if let Err(error) = decode_result {
            let error = native(error);
            if self.activation.is_some() {
                self.record_poison(&error);
            }
            return Err(error);
        }
        self.token_history.extend_from_slice(tokens);
        self.position = self
            .position
            .checked_add(token_count)
            .ok_or_else(|| Error::Invalid("causal position overflowed".to_owned()))?;
        let active_decode = match callback_state {
            Some(Ok(active)) => Some(active),
            Some(Err(error)) => {
                self.record_poison(&error);
                return Err(error);
            }
            None => None,
        };
        if let Some(active_decode) = active_decode {
            let captures = self
                .context
                .tensor_transactions_mut()
                .ok_or_else(|| {
                    Error::Poisoned(
                        "activation context lost its tensor transaction state".to_owned(),
                    )
                })?
                .take_captures();
            let result = self
                .activation
                .as_mut()
                .ok_or_else(|| {
                    Error::Poisoned("activation controller became unavailable".to_owned())
                })?
                .consume_captures(captures, active_decode);
            if let Err(error) = result {
                self.record_poison(&error);
                return Err(error);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_steering_available(&self) -> Result<(), Error> {
        self.ensure_healthy()?;
        if !self.active_steering.is_empty() {
            return Err(Error::Invalid(
                "clear active steering before applying another steering scope".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn mark_steering_active(&mut self, kind: SteeringKind) {
        self.active_steering.push(kind);
    }

    pub(crate) fn mark_steering_stack_active(&mut self, kinds: Vec<SteeringKind>) {
        debug_assert_ne!(kinds, [] as [SteeringKind; 0]);
        debug_assert_eq!(self.active_steering, [] as [SteeringKind; 0]);
        self.active_steering = kinds;
    }

    pub(crate) fn mark_steering_cleared(&mut self) {
        self.active_steering.clear();
    }

    pub(crate) fn record_cleanup_failure(&mut self, error: &Error) {
        self.record_poison(error);
    }

    pub(crate) fn record_poison(&mut self, error: &Error) {
        self.poison_reason.get_or_insert_with(|| error.to_string());
    }

    pub(crate) fn ensure_healthy(&self) -> Result<(), Error> {
        if let Some(reason) = &self.poison_reason {
            return Err(Error::Poisoned(reason.clone()));
        }
        Ok(())
    }
}

fn matching_stop(stops: &[Vec<u8>], output: &[u8]) -> Option<usize> {
    stops.iter().position(|stop| output.ends_with(stop))
}

fn validate_stop_tail(plan: &GenerationPlan, tail: &[u8]) -> Result<(), Error> {
    let maximum = maximum_stop_bytes(plan).saturating_sub(1);
    if tail.len() > maximum {
        return Err(Error::Incompatible(
            "ordinary checkpoint stop-prefix state exceeds the generation plan".to_owned(),
        ));
    }
    Ok(())
}

/// Delivers one admitted token to the observers, preceded by the raw
/// distribution it was sampled from when one was measured.
fn deliver_admission(
    observers: &mut ObserverSet,
    distribution: Option<TokenDistribution>,
    token: ObservedToken<'_>,
) -> Result<ControlFlow, Error> {
    if let Some(distribution) = distribution {
        observers.observe_distribution(distribution)?;
    }
    Ok(observers.observe(token)?)
}

fn admit_chunk(progress: &mut PrefillProgress, tokens: usize) -> Result<(), Error> {
    let chunk_tokens = u64::try_from(tokens)
        .map_err(|_out_of_range| Error::Invalid("prefill chunk size overflowed".to_owned()))?;
    progress.admitted_tokens = progress
        .admitted_tokens
        .checked_add(chunk_tokens)
        .ok_or_else(|| Error::Invalid("prefill token accounting overflowed".to_owned()))?;
    progress.admitted_chunks = progress
        .admitted_chunks
        .checked_add(1)
        .ok_or_else(|| Error::Invalid("prefill chunk accounting overflowed".to_owned()))?;
    Ok(())
}

fn stop_sequence_finish(
    plan: &GenerationPlan,
    stop_window: &[u8],
) -> Result<Option<GenerationFinish>, Error> {
    matching_stop(&plan.stops, stop_window)
        .map(|index| {
            let index = u32::try_from(index).map_err(|_out_of_range| {
                Error::Invalid("stop sequence index overflowed".to_owned())
            })?;
            Ok(GenerationFinish::StopSequence { index })
        })
        .transpose()
}

fn observer_receipt_digests(observers: Option<&ObserverSet>) -> Result<Vec<Digest>, Error> {
    Ok(observers
        .map_or_else(Vec::new, ObserverSet::receipts)
        .into_iter()
        .map(|receipt| receipt.digest())
        .collect::<Result<Vec<_>, _>>()?)
}

fn extend_stop_window(plan: &GenerationPlan, window: &mut Vec<u8>, piece: &[u8]) {
    let maximum = maximum_stop_bytes(plan);
    if maximum == 0 {
        window.clear();
        return;
    }
    if piece.len() >= maximum {
        window.clear();
        window.extend_from_slice(&piece[piece.len() - maximum..]);
        return;
    }
    window.extend_from_slice(piece);
    if window.len() > maximum {
        window.drain(..window.len() - maximum);
    }
}

fn checkpoint_stop_tail(plan: &GenerationPlan, window: &[u8]) -> Vec<u8> {
    let maximum = maximum_stop_bytes(plan).saturating_sub(1);
    window[window.len().saturating_sub(maximum)..].to_vec()
}

fn maximum_stop_bytes(plan: &GenerationPlan) -> usize {
    plan.stops.iter().map(Vec::len).max().unwrap_or(0)
}

fn checkpoint_logit_refresh_range(position: u64) -> Result<Option<(u32, u32)>, Error> {
    let Some(last_position) = position.checked_sub(1) else {
        return Ok(None);
    };
    let last_position = u32::try_from(last_position).map_err(|_out_of_range| {
        Error::Incompatible("checkpoint position exceeds u32".to_owned())
    })?;
    let end_position = last_position
        .checked_add(1)
        .ok_or_else(|| Error::Incompatible("checkpoint position overflowed".to_owned()))?;
    Ok(Some((last_position, end_position)))
}

const fn ordinary_checkpoint_recurrent_state_slots(
    checkpoint_capable: bool,
    recurrent_or_hybrid: bool,
) -> u32 {
    if checkpoint_capable && recurrent_or_hybrid {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_options_reject_native_position_overflow() {
        let options = SessionOptions {
            context_size: NonZeroU32::new(u32::MAX).unwrap(),
            ..SessionOptions::default()
        };
        assert!(options.validate().is_err());
    }

    #[test]
    fn session_options_enforce_batch_and_thread_bounds() {
        let defaults = SessionOptions::default();
        assert!(defaults.validate().is_ok());
        assert!(
            SessionOptions {
                micro_batch_size: defaults.batch_size + 1,
                ..defaults
            }
            .validate()
            .is_err()
        );
        assert!(
            SessionOptions {
                threads: 0,
                ..defaults
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn session_options_reject_a_quantized_cache_without_flash_attention() {
        let defaults = SessionOptions::default();
        for kv_cache_type in [KvCacheType::Q8_0, KvCacheType::Q4_0] {
            assert!(
                SessionOptions {
                    kv_cache_type,
                    flash_attention: FlashAttention::Disabled,
                    ..defaults
                }
                .validate()
                .is_err()
            );
            for flash_attention in [FlashAttention::Auto, FlashAttention::Enabled] {
                assert!(
                    SessionOptions {
                        kv_cache_type,
                        flash_attention,
                        ..defaults
                    }
                    .validate()
                    .is_ok()
                );
            }
        }
        assert!(
            SessionOptions {
                flash_attention: FlashAttention::Disabled,
                ..defaults
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn checkpoint_compatibility_binds_session_options() {
        let defaults = SessionOptions::default();
        let compatibility = ContextCompatibility {
            runtime: Digest::of_bytes("test-runtime", b"one"),
            options: defaults,
            context: ContextKind::Ordinary,
            recurrent_state_slots: 0,
        };
        let identity = compatibility.digest();
        assert_eq!(identity, compatibility.digest());
        let variants = [
            ContextCompatibility {
                runtime: Digest::of_bytes("test-runtime", b"two"),
                ..compatibility.clone()
            },
            ContextCompatibility {
                options: SessionOptions {
                    context_size: NonZeroU32::new(defaults.context_size.get() + 1).unwrap(),
                    ..defaults
                },
                ..compatibility.clone()
            },
            ContextCompatibility {
                options: SessionOptions {
                    threads: defaults.threads + 1,
                    ..defaults
                },
                ..compatibility.clone()
            },
            ContextCompatibility {
                options: SessionOptions {
                    kv_cache_type: KvCacheType::Q8_0,
                    ..defaults
                },
                ..compatibility.clone()
            },
            ContextCompatibility {
                options: SessionOptions {
                    flash_attention: FlashAttention::Enabled,
                    ..defaults
                },
                ..compatibility.clone()
            },
            ContextCompatibility {
                context: ContextKind::Mtp,
                recurrent_state_slots: 4,
                ..compatibility.clone()
            },
            ContextCompatibility {
                recurrent_state_slots: 1,
                ..compatibility
            },
        ];
        for variant in &variants {
            assert_ne!(identity, variant.digest(), "{variant:?}");
        }
        let mut digests: Vec<Digest> = variants.iter().map(ContextCompatibility::digest).collect();
        digests.sort();
        digests.dedup();
        assert_eq!(digests.len(), variants.len());
    }

    #[test]
    fn ordinary_checkpoint_sessions_reserve_only_the_required_recurrent_snapshot() {
        assert_eq!(ordinary_checkpoint_recurrent_state_slots(false, false), 0);
        assert_eq!(ordinary_checkpoint_recurrent_state_slots(false, true), 0);
        assert_eq!(ordinary_checkpoint_recurrent_state_slots(true, false), 0);
        assert_eq!(ordinary_checkpoint_recurrent_state_slots(true, true), 1);
    }

    #[test]
    fn generation_output_preserves_arbitrary_bytes() {
        let output = GenerationOutput {
            bytes: vec![0xff],
            tokens: vec![TokenId::new(1).unwrap()],
            receipt: GenerationReceipt {
                plan: Digest::of_bytes("test-plan", b"bytes"),
                initial_position: 0,
                admitted_tokens: 1,
                admitted_bytes: 1,
                final_position: 1,
                finish: GenerationFinish::TokenLimit,
                transform_receipt: None,
                observer_receipts: Vec::new(),
            },
        };
        assert!(output.text().is_err());
        assert_eq!(output.bytes, [0xff]);
    }

    #[test]
    fn checkpoint_parts_validate_before_native_restore() {
        let bytes = vec![1, 2, 3];
        let tokens = vec![TokenId::new(4).unwrap()];
        let receipt = CheckpointReceipt {
            model: Digest::of_bytes("test-model", b"one"),
            backend: Digest::of_bytes("test-backend", b"one"),
            state: Digest::of_bytes(STATE_BYTES_DOMAIN, &bytes),
            state_bytes: 3,
            token_history: Digest::of_serializable(TOKEN_HISTORY_DOMAIN, &tokens).unwrap(),
            position: 1,
        };
        let snapshot =
            StateSnapshot::from_parts(bytes.clone(), tokens.clone(), receipt.clone()).unwrap();
        assert_eq!(snapshot.bytes(), bytes);
        assert_eq!(snapshot.tokens(), tokens);
        assert_eq!(snapshot.receipt(), &receipt);
        assert_eq!(snapshot.into_parts(), (bytes, tokens, receipt));
    }

    #[test]
    fn checkpoint_parts_reject_tampered_accounting() {
        let bytes = vec![1, 2, 3];
        let tokens = vec![TokenId::new(4).unwrap()];
        let mut receipt = CheckpointReceipt {
            model: Digest::of_bytes("test-model", b"one"),
            backend: Digest::of_bytes("test-backend", b"one"),
            state: Digest::of_bytes(STATE_BYTES_DOMAIN, &bytes),
            state_bytes: 4,
            token_history: Digest::of_serializable(TOKEN_HISTORY_DOMAIN, &tokens).unwrap(),
            position: 1,
        };
        assert!(StateSnapshot::from_parts(bytes.clone(), tokens.clone(), receipt.clone()).is_err());

        receipt.state_bytes = 3;
        receipt.position = 2;
        assert!(StateSnapshot::from_parts(bytes, tokens, receipt).is_err());
    }

    #[test]
    fn overlapping_stops_choose_the_lowest_declared_index() {
        let stops = vec![b"bc".to_vec(), b"abc".to_vec(), b"c".to_vec()];
        assert_eq!(matching_stop(&stops, b"zabc"), Some(0));
        assert_eq!(matching_stop(&stops, b"zab"), None);
    }

    #[test]
    fn ordinary_checkpoint_stop_tail_preserves_cross_operation_matches() {
        let plan = GenerationPlan {
            sampling: logit_loom::SamplingPlan::default(),
            max_tokens: 4,
            biases: Vec::new(),
            grammar: None,
            stops: vec![b"abcd".to_vec()],
        };
        let mut window = b"ab".to_vec();
        extend_stop_window(&plan, &mut window, b"cd");
        assert_eq!(matching_stop(&plan.stops, &window), Some(0));
        assert_eq!(checkpoint_stop_tail(&plan, b"zabc"), b"abc");
        assert!(validate_stop_tail(&plan, b"abc").is_ok());
        assert!(validate_stop_tail(&plan, b"abcd").is_err());
    }

    #[test]
    fn checkpoint_logit_refresh_targets_only_the_last_position() {
        assert_eq!(checkpoint_logit_refresh_range(0).unwrap(), None);
        assert_eq!(checkpoint_logit_refresh_range(1).unwrap(), Some((0, 1)));
        assert_eq!(
            checkpoint_logit_refresh_range(i32::MAX as u64).unwrap(),
            Some((i32::MAX as u32 - 1, i32::MAX as u32))
        );
        assert!(checkpoint_logit_refresh_range(u64::MAX).is_err());
    }
}
