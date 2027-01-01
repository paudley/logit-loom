// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified failures from façade construction and delegated execution.

use std::fmt;

use logit_loom::{CoreError, ObserverError, PipelineError, PrefillObserverError, TransformError};
use logit_loom_llamacpp::Error as AdapterError;
use logit_loom_models::{ArtifactError, CatalogError};

/// Result type returned by `logit-loom-runtime`.
pub type Result<T> = std::result::Result<T, Error>;

/// Failures from convenience-layer validation or delegated mechanics.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// The llama.cpp adapter rejected an operation.
    Adapter(AdapterError),
    /// A backend-neutral contract was invalid.
    Contract(CoreError),
    /// A transform constructor rejected its configuration.
    Transform(TransformError),
    /// A transform pipeline was invalid.
    Pipeline(PipelineError),
    /// A generated-token observer set was invalid.
    Observer(ObserverError),
    /// A controlled-prefill observer was invalid.
    PrefillObserver(PrefillObserverError),
    /// The packaged model profile catalog was invalid.
    ModelCatalog(CatalogError),
    /// A caller-supplied profiled model artifact failed verification.
    ModelArtifact(ArtifactError),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(cause) => cause.fmt(formatter),
            Self::Contract(cause) => cause.fmt(formatter),
            Self::Transform(cause) => cause.fmt(formatter),
            Self::Pipeline(cause) => cause.fmt(formatter),
            Self::Observer(cause) => cause.fmt(formatter),
            Self::PrefillObserver(cause) => cause.fmt(formatter),
            Self::ModelCatalog(cause) => cause.fmt(formatter),
            Self::ModelArtifact(cause) => cause.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Adapter(cause) => cause.source(),
            Self::Contract(cause) => cause.source(),
            Self::Transform(cause) => cause.source(),
            Self::Pipeline(cause) => cause.source(),
            Self::Observer(cause) => cause.source(),
            Self::PrefillObserver(cause) => cause.source(),
            Self::ModelCatalog(cause) => cause.source(),
            Self::ModelArtifact(cause) => cause.source(),
        }
    }
}

thin_rust_error::variant_from!(Error { Adapter(AdapterError), Contract(CoreError), Transform(TransformError), Pipeline(PipelineError), Observer(ObserverError), PrefillObserver(PrefillObserverError), ModelCatalog(CatalogError), ModelArtifact(ArtifactError) });

impl thin_rust_error::StructuredError for Error {
    thin_rust_error::error_visit! {
        Adapter(cause) => "adapter" { "cause" => Cause(cause) },
        Contract(cause) => "contract" { "cause" => Cause(cause) },
        Transform(cause) => "transform" { "cause" => Cause(cause) },
        Pipeline(cause) => "pipeline" { "cause" => Cause(cause) },
        Observer(cause) => "observer" { "cause" => Cause(cause) },
        PrefillObserver(cause) => "prefill-observer" { "cause" => Cause(cause) },
        ModelCatalog(cause) => "model-catalog" { "cause" => Cause(cause) },
        ModelArtifact(cause) => "model-artifact" { "cause" => Cause(cause) },
    }
}
