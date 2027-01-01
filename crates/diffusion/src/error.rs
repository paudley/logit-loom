// SPDX-License-Identifier: MIT OR Apache-2.0

//! Diffusion contract and callback failures.

use std::fmt;

use logit_loom_core::CoreError;

/// Result returned by backend-neutral diffusion mechanics.
pub type Result<T> = std::result::Result<T, Error>;

/// Failure before native state can be committed.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A serializable contract was invalid.
    Contract(CoreError),
    /// The supplied state does not match the declared tensor contract.
    Incompatible(String),
    /// An ordered intervention stage returned an error.
    Intervention {
        /// Zero-based stage index.
        stage: usize,
        /// Bounded callback detail.
        message: String,
    },
    /// A post-step observer returned an error.
    Observer {
        /// Zero-based observer index.
        observer: usize,
        /// Bounded callback detail.
        message: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(cause) => cause.fmt(formatter),
            Self::Incompatible(reason) => {
                write!(formatter, "diffusion state is incompatible: {reason}")
            }
            Self::Intervention { stage, message } => write!(
                formatter,
                "diffusion intervention stage {stage} failed: {message}"
            ),
            Self::Observer { observer, message } => {
                write!(formatter, "diffusion observer {observer} failed: {message}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(cause) => cause.source(),
            Self::Incompatible(_) | Self::Intervention { .. } | Self::Observer { .. } => None,
        }
    }
}

thin_rust_error::variant_from!(Error { Contract(CoreError) });

impl thin_rust_error::StructuredError for Error {
    thin_rust_error::error_visit! {
        Contract(cause) => "contract" { "cause" => Cause(cause) },
        Incompatible(reason) => "incompatible" { "reason" => Message(reason) },
        Intervention { stage, message } => "intervention" { "stage" => Unsigned(*stage as u128), "message" => Message(message) },
        Observer { observer, message } => "observer" { "observer" => Unsigned(*observer as u128), "message" => Message(message) },
    }
}
