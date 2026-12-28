// SPDX-License-Identifier: MIT OR Apache-2.0

#![doc = include_str!("../README.md")]
// Unsafe code is confined to the private `native_stage` module; see SAFETY.md.
#![deny(unsafe_code)]

mod activation;
mod error;
mod logprobs;
mod mechanics;
mod model;
mod native_stage;
mod sampler;
mod session;
mod speculation;
mod steering;
mod structured;

pub use activation::{
    ActivationCaptureOutput, ActivationConfiguration, ActivationProgramOutput,
    LlamaCppTensorProfile,
};
pub use error::Error;
pub use logprobs::{TokenLogprobs, TopLogprob};
pub use mechanics::{
    OrdinaryTextMechanicsSnapshot, TextMechanicsCheckpoint, TextMechanicsExecutionOutput,
    TextMechanicsOutput, TextMechanicsRequest, TextMechanicsResume, execute_text_mechanics,
};
pub use model::{
    AuthorizedModelArtifact, DevicePolicy, MAX_TOKENIZATION_BYTES, Model, ModelOptions,
    PreverifiedModelArtifact, Runtime, Tokenization, architecture_implementation,
    binding_compatibility_label,
};
pub use native_stage::DistributionProbe;
pub use session::{
    ContextCompatibility, ContextKind, FlashAttention, GenerationOutput, KvCacheType,
    PrefillOutput, Session, SessionOptions, StateSnapshot,
};
pub use speculation::{
    SpeculativeActivationOutput, SpeculativeActivations, SpeculativeCheckpointOutput,
    SpeculativeCheckpointRequest, SpeculativeContinuationRequest, SpeculativeGenerationOutput,
    SpeculativeRequest, SpeculativeSessionOptions, SpeculativeStateSnapshot, generate_speculative,
    generate_speculative_checkpointed, resume_speculative, resume_speculative_checkpointed,
    speculation_implementation_identity,
};
pub use steering::{
    AuthorizedLoraArtifact, ControlVector, ControlVectorScope, LoraAdapter, LoraApplication,
    LoraScope, SteeringScope,
};
pub use structured::{
    ByteFeedback, ByteFeedbackCandidate, ByteFeedbackError, InstalledByteFeedback,
    InstalledStructuredValidator, MAX_STRUCTURED_TOKENIZER_TABLE_BYTES,
    MAX_STRUCTURED_VALIDATION_EVIDENCE_BYTES, StructuredAttemptOutput,
    StructuredProjectionController, StructuredValidationContext, StructuredValidationOutcome,
    StructuredValidator, StructuredValidatorError,
};

/// Exact native Rust binding version used by this adapter release.
pub const LLAMA_CPP_BINDING_VERSION: &str = "llama-cpp-4:0.13.0";
/// Source revision on which the linked native binding is based.
pub const LLAMA_CPP_BINDING_SOURCE_REVISION: &str = env!("LOOM_LLAMA_BINDING_REVISION");
/// Upstream llama.cpp revision on which the linked native sources are based.
pub const LLAMA_CPP_REVISION: &str = env!("LOOM_LLAMA_UPSTREAM_REVISION");
/// Declared registry checksums or the linked provider's digest over both binding crates.
pub const LLAMA_CPP_SOURCE_IDENTITY: &str = env!("LOOM_LLAMA_SOURCE_IDENTITY");
