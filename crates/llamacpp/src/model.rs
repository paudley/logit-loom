// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native backend and model ownership.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{AddBos, LlamaBackendDeviceType, LlamaModel, Special};
use llama_cpp_4::token::LlamaToken;
use logit_loom::{Digest, TextModelTopologyV1, TextSpeculativeMechanismV1, TokenId};

use crate::{
    ActivationConfiguration, Error, LLAMA_CPP_BINDING_SOURCE_REVISION, LLAMA_CPP_BINDING_VERSION,
    LLAMA_CPP_REVISION, LLAMA_CPP_SOURCE_IDENTITY, Session, SessionOptions, error::native,
};

const MODEL_ARTIFACT_DOMAIN: &str = "llamacpp-model-file-blake3-v1";
pub(crate) const LORA_ARTIFACT_DOMAIN: &str = "llamacpp-lora-file-blake3-v1";

/// Maximum UTF-8 bytes accepted by one native tokenization call.
pub const MAX_TOKENIZATION_BYTES: usize = 16 * 1024 * 1024;

/// Process-wide initialized llama.cpp backend.
#[derive(Debug)]
pub struct Runtime {
    pub(crate) native: LlamaBackend,
    identity: Digest,
    compatibility: String,
}

impl Runtime {
    /// Initializes llama.cpp once for the process.
    ///
    /// # Errors
    ///
    /// Returns an error if another owner already initialized the binding or
    /// llama.cpp initialization fails.
    pub fn initialize() -> Result<Self, Error> {
        let native = LlamaBackend::init().map_err(native)?;
        let compatibility = binding_compatibility_label();
        Ok(Self {
            native,
            identity: Digest::of_bytes("llamacpp-binding-identity-v3", compatibility.as_bytes()),
            compatibility,
        })
    }

    /// Returns the native binding compatibility identity.
    #[must_use]
    pub const fn identity(&self) -> &Digest {
        &self.identity
    }

    /// Returns the readable build compatibility label bound into checkpoints.
    #[must_use]
    pub fn compatibility_label(&self) -> &str {
        &self.compatibility
    }

    /// Borrows the initialized native backend for coordinator-owned mechanics
    /// that are outside Logit Loom's text receipt surface.
    ///
    /// This does not transfer backend lifecycle authority. Operations issued
    /// through the returned handle are not covered by Logit Loom plans or
    /// receipts.
    #[must_use]
    pub const fn native_backend(&self) -> &LlamaBackend {
        &self.native
    }

    /// Suppresses llama.cpp log output for this process.
    pub fn silence_native_logs(&mut self) {
        self.native.void_logs();
    }
}

/// Runtime placement requirement checked after model loading.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DevicePolicy {
    /// Reject a model with no accelerator-backed tensors.
    #[default]
    RequireAccelerator,
    /// Permit any placement selected by llama.cpp.
    Any,
}

/// Model-loading options exposed by the first adapter release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelOptions {
    /// Number of repeating layers requested for GPU offload.
    pub gpu_layers: u32,
    /// Primary accelerator index.
    pub main_gpu: i32,
    /// Post-load placement requirement.
    pub device_policy: DevicePolicy,
}

/// Exact content evidence for an immutable model artifact verified by its caller.
///
/// This contract is intended for a local resource authority that has already
/// streamed and BLAKE3-verified the complete artifact into an immutable sealed
/// descriptor. The caller must keep that exact immutable object alive for the
/// complete native load. Ordinary mutable paths must use [`Model::load`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreverifiedModelArtifact {
    content_blake3: [u8; 32],
    byte_length: u64,
}

/// Provider-owned identity and exact length for an immutable model artifact.
///
/// This contract is for a local model authority that deliberately identifies
/// model generations without hashing model payload bytes. The provider must
/// keep the named object immutable for the complete native load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorizedModelArtifact {
    identity: Digest,
    byte_length: u64,
}

impl AuthorizedModelArtifact {
    /// Binds one provider-owned model identity and exact byte length.
    #[must_use]
    pub const fn new(identity: Digest, byte_length: u64) -> Self {
        Self {
            identity,
            byte_length,
        }
    }

    /// Returns the provider-owned model identity.
    #[must_use]
    pub const fn identity(&self) -> &Digest {
        &self.identity
    }

    /// Returns the provider-authorized exact byte length.
    #[must_use]
    pub const fn byte_length(&self) -> u64 {
        self.byte_length
    }
}

impl PreverifiedModelArtifact {
    /// Binds an exact BLAKE3 content digest and byte length.
    #[must_use]
    pub const fn new(content_blake3: [u8; 32], byte_length: u64) -> Self {
        Self {
            content_blake3,
            byte_length,
        }
    }

    /// Returns the caller-verified raw BLAKE3 digest.
    #[must_use]
    pub const fn content_blake3(self) -> [u8; 32] {
        self.content_blake3
    }

    /// Returns the exact caller-verified byte length.
    #[must_use]
    pub const fn byte_length(self) -> u64 {
        self.byte_length
    }

    fn artifact_digest(self) -> Digest {
        model_artifact_digest(self.content_blake3)
    }
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            gpu_layers: u32::MAX,
            main_gpu: 0,
            device_policy: DevicePolicy::RequireAccelerator,
        }
    }
}

/// Tokenization flags for exact text admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tokenization {
    /// Add the model's beginning-of-sequence token.
    pub add_bos: bool,
}

/// Immutable loaded model with content and placement identity.
pub struct Model {
    pub(crate) native: LlamaModel,
    artifact: Digest,
    topology: TextModelTopologyV1,
    tensor_selector_implementation: Digest,
    architecture: String,
    devices: Vec<String>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Model")
            .field("artifact", &self.artifact)
            .field("architecture", &self.architecture)
            .field("topology", &self.topology)
            .field("devices", &self.devices)
            .finish_non_exhaustive()
    }
}

impl Model {
    /// Loads one GGUF model and verifies the selected device policy.
    ///
    /// # Errors
    ///
    /// Returns an I/O, native load, or placement error.
    pub fn load(
        runtime: &Runtime,
        path: impl AsRef<Path>,
        options: ModelOptions,
    ) -> Result<Self, Error> {
        validate_model_options(options)?;
        let path = path.as_ref();
        let artifact_before_load = digest_file(path, MODEL_ARTIFACT_DOMAIN)?;
        let model = Self::load_with_artifact(runtime, path, options, artifact_before_load.clone())?;
        let artifact = digest_file(path, MODEL_ARTIFACT_DOMAIN)?;
        if artifact != artifact_before_load {
            return Err(Error::Incompatible(
                "model file changed while llama.cpp was loading it".to_owned(),
            ));
        }
        Ok(model)
    }

    /// Loads a caller-verified immutable GGUF without rereading it for hashing.
    ///
    /// The caller must have verified the complete raw BLAKE3 digest and exact
    /// length, and must guarantee that `path` names those same immutable bytes
    /// for the complete call. A sealed descriptor owned by a local resource
    /// authority satisfies that contract. This method checks the exact length
    /// before and after native loading but deliberately does not trust mutable
    /// path content.
    ///
    /// # Errors
    ///
    /// Returns an I/O, length, native load, or placement error.
    pub fn load_preverified(
        runtime: &Runtime,
        path: impl AsRef<Path>,
        artifact: PreverifiedModelArtifact,
        options: ModelOptions,
    ) -> Result<Self, Error> {
        validate_model_options(options)?;
        let path = path.as_ref();
        verify_artifact_length(path, artifact.byte_length())?;
        let model = Self::load_with_artifact(runtime, path, options, artifact.artifact_digest())?;
        verify_artifact_length(path, artifact.byte_length())?;
        Ok(model)
    }

    /// Loads an immutable GGUF under a provider-owned identity and length.
    ///
    /// Unlike [`Self::load`] and [`Self::load_preverified`], this path never
    /// hashes model payload bytes. The provider is responsible for assigning a
    /// new identity to every replacement and for keeping the supplied object
    /// immutable throughout this call.
    ///
    /// # Errors
    ///
    /// Returns an I/O, length, native load, or placement error.
    pub fn load_authorized(
        runtime: &Runtime,
        path: impl AsRef<Path>,
        artifact: &AuthorizedModelArtifact,
        options: ModelOptions,
    ) -> Result<Self, Error> {
        validate_model_options(options)?;
        let path = path.as_ref();
        verify_artifact_length(path, artifact.byte_length())?;
        let model = Self::load_with_artifact(runtime, path, options, artifact.identity().clone())?;
        verify_artifact_length(path, artifact.byte_length())?;
        Ok(model)
    }

    fn load_with_artifact(
        runtime: &Runtime,
        path: &Path,
        options: ModelOptions,
        artifact: Digest,
    ) -> Result<Self, Error> {
        let params = LlamaModelParams::default()
            .with_n_gpu_layers(options.gpu_layers)
            .with_main_gpu(options.main_gpu)
            // Load MTP/NextN tensors whenever the artifact carries them. The
            // loader otherwise skips them (TENSOR_SKIP), which leaves a
            // NextN-declaring model with null MTP weights and turns the first
            // MTP draft into an uncatchable native assert.
            .with_load_mtp(true);
        let native_model =
            LlamaModel::load_from_file(&runtime.native, path, &params).map_err(native)?;
        validate_vocabulary_size(native_model.n_vocab())?;
        let mut has_accelerator = false;
        let devices = native_model
            .devices()
            .map(|device| {
                let device_type = device.device_type();
                has_accelerator |= matches!(
                    device_type,
                    LlamaBackendDeviceType::Gpu
                        | LlamaBackendDeviceType::IntegratedGpu
                        | LlamaBackendDeviceType::Accel
                );
                let name = device.name().unwrap_or("unknown");
                format!("{name}:{device_type:?}")
            })
            .collect::<Vec<_>>();
        if options.device_policy == DevicePolicy::RequireAccelerator && !has_accelerator {
            return Err(Error::Native(accelerator_placement_error(&devices)));
        }
        let architecture = native_model
            .meta_val_str("general.architecture", 256)
            .map_err(native)?;
        if architecture.is_empty() || architecture.len() > 256 {
            return Err(Error::Incompatible(
                "model architecture metadata is empty or excessive".to_owned(),
            ));
        }
        let architecture_implementation =
            architecture_implementation(runtime.identity(), &architecture)?;
        let tensor_selector_implementation =
            tensor_selector_implementation(&architecture_implementation)?;
        let layers = positive_native_dimension(native_model.n_layer(), "model layer count")?;
        let embedding_width =
            positive_native_dimension(native_model.n_embd(), "model embedding width")?;
        let experts = optional_native_dimension(native_model.n_expert(), "model expert count")?;
        let experts_used = experts.and_then(|_| {
            native_model
                .meta_val_str(&format!("{architecture}.expert_used_count"), 64)
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
        });
        let nextn_layers =
            optional_native_dimension(native_model.n_layer_nextn(), "model NextN layer count")?
                .unwrap_or(0);
        let mut supported_speculation = Vec::with_capacity(2);
        if nextn_layers > 0 {
            supported_speculation.push(TextSpeculativeMechanismV1::Mtp);
        }
        if native_model.has_decoder() && !native_model.is_diffusion() {
            supported_speculation.push(TextSpeculativeMechanismV1::Eagle3);
        }
        let topology = TextModelTopologyV1 {
            model: artifact.clone(),
            backend: runtime.identity().clone(),
            architecture_implementation,
            layers,
            embedding_width,
            experts,
            experts_used,
            nextn_layers,
            supported_speculation,
        };
        topology.digest()?;
        Ok(Self {
            native: native_model,
            artifact,
            topology,
            tensor_selector_implementation,
            architecture,
            devices,
        })
    }

    /// Returns the content identity of the exact GGUF bytes.
    #[must_use]
    pub const fn artifact_digest(&self) -> &Digest {
        &self.artifact
    }

    /// Returns the exact architecture name reported by GGUF metadata.
    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Returns content- and backend-bound text topology.
    #[must_use]
    pub const fn topology(&self) -> &TextModelTopologyV1 {
        &self.topology
    }

    /// Borrows the loaded native model for coordinator-owned mechanics that
    /// are outside Logit Loom's text receipt surface.
    ///
    /// This does not transfer model lifecycle authority. Operations issued
    /// through the returned handle are not covered by Logit Loom plans or
    /// receipts.
    #[must_use]
    pub const fn native_model(&self) -> &LlamaModel {
        &self.native
    }

    /// Returns the exact llama.cpp graph-selector implementation identity.
    ///
    /// Router and named tensor sites must carry this identity before they can
    /// be lowered by this adapter revision.
    #[must_use]
    pub const fn tensor_selector_implementation(&self) -> &Digest {
        &self.tensor_selector_implementation
    }

    /// Returns observed llama.cpp device descriptions.
    #[must_use]
    pub fn devices(&self) -> &[String] {
        &self.devices
    }

    /// Returns the model vocabulary size.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp reports a non-positive size.
    pub fn vocabulary_size(&self) -> Result<u32, Error> {
        validate_vocabulary_size(self.native.n_vocab())?;
        u32::try_from(self.native.n_vocab())
            .map_err(|_out_of_range| Error::Native("model vocabulary size exceeds u32".to_owned()))
    }

    /// Tokenizes exact UTF-8 input with the model tokenizer.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is oversized or contains NUL, or when
    /// native tokenization fails or emits a negative ID.
    pub fn tokenize(&self, text: &str, options: Tokenization) -> Result<Vec<TokenId>, Error> {
        validate_tokenization_input(text)?;
        let add_bos = if options.add_bos {
            AddBos::Always
        } else {
            AddBos::Never
        };
        let tokens = self
            .native
            .str_to_token(text, add_bos)
            .map_err(native)?
            .into_iter()
            .map(|token| TokenId::new(token.0).map_err(Error::from))
            .collect::<Result<Vec<_>, _>>()?;
        self.validate_tokens(&tokens)?;
        Ok(tokens)
    }

    /// Returns one exact, potentially non-UTF-8 token piece.
    ///
    /// # Errors
    ///
    /// Returns an error when the token is outside the loaded vocabulary or
    /// native detokenization fails.
    pub fn token_piece(&self, token: TokenId) -> Result<Vec<u8>, Error> {
        self.validate_tokens(std::slice::from_ref(&token))?;
        self.native
            .token_to_raw_bytes(LlamaToken::new(token.get()), Special::Tokenize)
            .map_err(native)
    }

    /// Returns whether a token terminates generation.
    #[must_use]
    pub fn is_end_of_generation(&self, token: TokenId) -> bool {
        self.native.is_eog_token(LlamaToken::new(token.get()))
    }

    pub(crate) fn validate_tokens(&self, tokens: &[TokenId]) -> Result<(), Error> {
        validate_token_ids(self.native.n_vocab(), tokens)
    }

    /// Creates one single-owner causal session.
    ///
    /// # Errors
    ///
    /// Returns a validation or native context-allocation error.
    pub fn session<'model>(
        &'model self,
        runtime: &Runtime,
        options: SessionOptions,
    ) -> Result<Session<'model>, Error> {
        Session::new(self, runtime, options)
    }

    /// Creates one causal session with an owned transactional activation
    /// runtime.
    ///
    /// # Errors
    ///
    /// Returns a validation, callback-lowering, or native context-allocation
    /// error.
    pub fn session_with_activation<'model>(
        &'model self,
        runtime: &Runtime,
        options: SessionOptions,
        activation: ActivationConfiguration,
    ) -> Result<Session<'model>, Error> {
        Session::new_with_activation(self, runtime, options, activation)
    }
}

fn accelerator_placement_error(devices: &[String]) -> String {
    let observed = if devices.is_empty() {
        "none".to_owned()
    } else {
        devices.join(", ")
    };
    format!("model placement contains no accelerator device; observed devices: {observed}")
}

fn validate_token_ids(n_vocab: i32, tokens: &[TokenId]) -> Result<(), Error> {
    validate_vocabulary_size(n_vocab)?;
    if let Some(token) = tokens.iter().find(|token| token.get() >= n_vocab) {
        return Err(Error::Invalid(format!(
            "token {} is outside vocabulary size {n_vocab}",
            token.get()
        )));
    }
    Ok(())
}

pub(crate) fn digest_file(path: &Path, domain: &str) -> Result<Digest, Error> {
    let mut file = File::open(path)?;
    digest_reader(&mut file, domain)
}

fn digest_reader(reader: &mut impl Read, domain: &str) -> Result<Digest, Error> {
    let mut hasher = thin_rust_blake3::Hasher::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(Digest::of_bytes(domain, hasher.finalize().as_bytes()))
}

fn model_artifact_digest(content_blake3: [u8; 32]) -> Digest {
    Digest::of_bytes(MODEL_ARTIFACT_DOMAIN, &content_blake3)
}

pub(crate) fn verify_artifact_length(path: &Path, expected: u64) -> Result<(), Error> {
    let actual = std::fs::metadata(path)?.len();
    if actual != expected {
        return Err(Error::Incompatible(format!(
            "authorized artifact length differs: expected {expected}, observed {actual}"
        )));
    }
    Ok(())
}

fn validate_model_options(options: ModelOptions) -> Result<(), Error> {
    if options.main_gpu < 0 {
        return Err(Error::Invalid(
            "main GPU index must be non-negative".to_owned(),
        ));
    }
    Ok(())
}

fn validate_tokenization_input(text: &str) -> Result<(), Error> {
    validate_tokenization_shape(text.len(), text.as_bytes().contains(&0))
}

fn validate_tokenization_shape(bytes: usize, contains_nul: bool) -> Result<(), Error> {
    if bytes > MAX_TOKENIZATION_BYTES {
        return Err(Error::Invalid(format!(
            "tokenization input exceeds {MAX_TOKENIZATION_BYTES} UTF-8 bytes"
        )));
    }
    if contains_nul {
        return Err(Error::Invalid(
            "tokenization input must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

/// Returns the build compatibility label of the linked native binding.
///
/// The label is derived entirely from compile-time facts: the binding
/// version and source revision, the llama.cpp revision, the Logit Loom
/// adapter version, the target triple, and the enabled backend features. It
/// needs no initialized [`Runtime`], so a downstream can bind its own
/// implementation identity to the exact native build before the backend
/// starts. [`Runtime::identity`] hashes this same label.
#[must_use]
pub fn binding_compatibility_label() -> String {
    let features = [
        ("blas", cfg!(feature = "blas")),
        ("cuda", cfg!(feature = "cuda")),
        ("dynamic-link", cfg!(feature = "dynamic-link")),
        ("hip", cfg!(feature = "hip")),
        ("metal", cfg!(feature = "metal")),
        ("native-cpu", cfg!(feature = "native-cpu")),
        ("opencl", cfg!(feature = "opencl")),
        ("openmp", cfg!(feature = "openmp")),
        ("prebuilt", cfg!(feature = "prebuilt")),
        ("rpc", cfg!(feature = "rpc")),
        ("vulkan", cfg!(feature = "vulkan")),
        ("webgpu", cfg!(feature = "webgpu")),
    ]
    .into_iter()
    .filter_map(|(name, enabled)| enabled.then_some(name))
    .collect::<Vec<_>>();
    let features = if features.is_empty() {
        "baseline".to_owned()
    } else {
        features.join(",")
    };
    format!(
        "{LLAMA_CPP_BINDING_VERSION};binding-revision={LLAMA_CPP_BINDING_SOURCE_REVISION};llama-revision={LLAMA_CPP_REVISION};native-source={LLAMA_CPP_SOURCE_IDENTITY};logit-loom={};target={}-{}-{};features={features}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(target_endian = "little") {
            "little"
        } else {
            "big"
        },
    )
}

fn validate_vocabulary_size(n_vocab: i32) -> Result<(), Error> {
    if n_vocab <= 0 {
        return Err(Error::Native(
            "model returned a non-positive vocabulary size".to_owned(),
        ));
    }
    Ok(())
}

fn positive_native_dimension(value: i32, field: &'static str) -> Result<u32, Error> {
    if value <= 0 {
        return Err(Error::Incompatible(format!(
            "{field} must be positive, got {value}"
        )));
    }
    u32::try_from(value)
        .map_err(|_out_of_range| Error::Incompatible(format!("{field} exceeds the u32 contract")))
}

fn optional_native_dimension(value: i32, field: &'static str) -> Result<Option<u32>, Error> {
    if value < 0 {
        return Err(Error::Incompatible(format!(
            "{field} must not be negative, got {value}"
        )));
    }
    if value == 0 {
        return Ok(None);
    }
    u32::try_from(value)
        .map(Some)
        .map_err(|_out_of_range| Error::Incompatible(format!("{field} exceeds the u32 contract")))
}

/// Computes the `llamacpp-architecture-implementation-v1` identity of one
/// text-mechanics architecture without loading a model.
///
/// `runtime` is [`Runtime::identity`]. `architecture` is the exact
/// `general.architecture` value from the GGUF metadata; it is hashed as the
/// caller supplies it, so a caller must pass the value the artifact reports,
/// not a normalized spelling. The result is the value a loaded [`Model`]
/// reports in its text topology for the same runtime and architecture.
///
/// # Errors
///
/// Returns [`Error`] when the identity fields cannot be serialized for hashing.
pub fn architecture_implementation(runtime: &Digest, architecture: &str) -> Result<Digest, Error> {
    Ok(Digest::of_serializable(
        "llamacpp-architecture-implementation-v1",
        &(
            runtime,
            architecture,
            LLAMA_CPP_BINDING_VERSION,
            LLAMA_CPP_BINDING_SOURCE_REVISION,
            LLAMA_CPP_REVISION,
            "l_out-{layer};ffn_moe_logits-{layer};ffn_moe_probs-{layer};ffn_moe_topk-{layer}",
        ),
    )?)
}

fn tensor_selector_implementation(architecture: &Digest) -> Result<Digest, Error> {
    Ok(Digest::of_serializable(
        "llamacpp-tensor-selector-implementation-v1",
        &(
            architecture,
            LLAMA_CPP_BINDING_VERSION,
            LLAMA_CPP_BINDING_SOURCE_REVISION,
            LLAMA_CPP_REVISION,
            "exact-name;f32-or-i32;batch-token-rows-v1",
        ),
    )?)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn compatibility_label_binds_version_target_and_features() {
        let label = binding_compatibility_label();
        assert!(label.contains(LLAMA_CPP_BINDING_VERSION));
        assert!(label.contains(LLAMA_CPP_BINDING_SOURCE_REVISION));
        assert!(label.contains(LLAMA_CPP_REVISION));
        assert!(label.contains(LLAMA_CPP_SOURCE_IDENTITY));
        assert!(label.contains(std::env::consts::ARCH));
        assert!(label.contains(std::env::consts::OS));
        assert!(label.contains("features="));
    }

    #[test]
    fn artifact_domains_separate_models_and_lora_adapters() {
        let bytes = b"same artifact bytes";
        let model = digest_reader(&mut Cursor::new(bytes), MODEL_ARTIFACT_DOMAIN).unwrap();
        let lora = digest_reader(&mut Cursor::new(bytes), LORA_ARTIFACT_DOMAIN).unwrap();
        assert_ne!(model, lora);
    }

    #[test]
    fn preverified_artifact_preserves_model_identity() {
        let bytes = b"same immutable model bytes";
        let streamed = digest_reader(&mut Cursor::new(bytes), MODEL_ARTIFACT_DOMAIN).unwrap();
        let raw = *thin_rust_blake3::hash(bytes).as_bytes();
        let preverified = PreverifiedModelArtifact::new(raw, u64::try_from(bytes.len()).unwrap());
        assert_eq!(preverified.artifact_digest(), streamed);
        assert_eq!(preverified.byte_length(), bytes.len() as u64);
        assert_eq!(preverified.content_blake3(), raw);
    }

    #[test]
    fn authorized_artifact_preserves_provider_identity_without_payload() {
        let identity = Digest::of_bytes("provider-artifact-id-v1", b"director-primary");
        let artifact = AuthorizedModelArtifact::new(identity.clone(), 17_392_736_384);
        assert_eq!(artifact.identity(), &identity);
        assert_eq!(artifact.byte_length(), 17_392_736_384);
    }

    #[test]
    fn tokenization_inputs_are_bounded_before_native_calls() {
        assert!(validate_tokenization_input("hello").is_ok());
        assert!(validate_tokenization_input("hello\0world").is_err());
        assert!(validate_tokenization_shape(MAX_TOKENIZATION_BYTES + 1, false).is_err());
    }

    #[test]
    fn vocabulary_size_must_be_positive() {
        assert!(validate_vocabulary_size(1).is_ok());
        assert!(validate_vocabulary_size(0).is_err());
        assert!(validate_vocabulary_size(-1).is_err());
    }

    #[test]
    fn token_ids_must_fit_the_loaded_vocabulary() {
        let inside = TokenId::new(9).unwrap();
        let outside = TokenId::new(10).unwrap();
        assert!(validate_token_ids(10, &[inside]).is_ok());
        assert!(validate_token_ids(10, &[outside]).is_err());
    }

    #[test]
    fn accelerator_placement_errors_report_observed_devices() {
        assert_eq!(
            accelerator_placement_error(&[]),
            "model placement contains no accelerator device; observed devices: none"
        );
        assert_eq!(
            accelerator_placement_error(&["CPU:Cpu".to_owned(), "NPU:Unknown".to_owned()]),
            "model placement contains no accelerator device; observed devices: CPU:Cpu, NPU:Unknown"
        );
    }
}
