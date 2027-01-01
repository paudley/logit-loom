// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{fmt, path::PathBuf};

/// Result returned by the stable-diffusion.cpp adapter.
pub type Result<T> = std::result::Result<T, Error>;

/// Safe adapter failure.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A public input violated a documented bound or invariant.
    Invalid(String),
    /// The dynamic library could not be opened or resolved.
    Library {
        /// Caller-selected library path.
        path: PathBuf,
        /// Loader detail.
        message: String,
    },
    /// The companion ABI or upstream revision differs.
    Incompatible(String),
    /// A model catalog or artifact check failed.
    Catalog(logit_loom_models::CatalogError),
    /// A local model artifact check failed.
    Artifact(logit_loom_models::ArtifactError),
    /// A backend-neutral diffusion contract failed.
    Diffusion(logit_loom_diffusion::Error),
    /// File inspection or hashing failed.
    Io {
        /// Caller-selected path.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Native context construction or generation failed.
    Native(String),
    /// Cooperative cancellation reached the documented post-step boundary.
    Cancelled,
    /// Native state or cleanup is uncertain and this session cannot be reused.
    Poisoned(String),
    /// A contained step-program callback failed.
    Callback(String),
    /// The host allocator refused a request sized by a native or caller-declared
    /// length. No size is capped by this crate; the allocator is the authority.
    Allocation {
        /// What was being allocated.
        what: &'static str,
        /// Requested size in bytes.
        bytes: u64,
    },
    /// A caller-owned image sink rejected or failed to retain output bytes.
    Output(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => {
                write!(formatter, "invalid stable-diffusion.cpp input: {reason}")
            }
            Self::Library { path, message } => write!(
                formatter,
                "failed to load stable-diffusion.cpp companion {}: {message}",
                path.display()
            ),
            Self::Incompatible(reason) => write!(
                formatter,
                "incompatible stable-diffusion.cpp companion: {reason}"
            ),
            Self::Catalog(cause) => cause.fmt(formatter),
            Self::Artifact(cause) => cause.fmt(formatter),
            Self::Diffusion(cause) => cause.fmt(formatter),
            Self::Io { path, source } => {
                write!(formatter, "failed to inspect {}: {source}", path.display())
            }
            Self::Native(reason) => {
                write!(formatter, "stable-diffusion.cpp native failure: {reason}")
            }
            Self::Cancelled => formatter.write_str("stable-diffusion.cpp execution cancelled"),
            Self::Poisoned(reason) => write!(
                formatter,
                "stable-diffusion.cpp session is poisoned: {reason}"
            ),
            Self::Callback(reason) => write!(formatter, "diffusion step program failed: {reason}"),
            Self::Allocation { what, bytes } => write!(
                formatter,
                "the host allocator refused {bytes} bytes for {what}"
            ),
            Self::Output(reason) => write!(formatter, "diffusion image output failed: {reason}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Catalog(cause) => cause.source(),
            Self::Artifact(cause) => cause.source(),
            Self::Diffusion(cause) => cause.source(),
            Self::Io { source, .. } => Some(source),
            Self::Invalid(_)
            | Self::Library { .. }
            | Self::Incompatible(_)
            | Self::Native(_)
            | Self::Cancelled
            | Self::Poisoned(_)
            | Self::Callback(_)
            | Self::Allocation { .. }
            | Self::Output(_) => None,
        }
    }
}

thin_rust_error::variant_from!(Error { Catalog(logit_loom_models::CatalogError), Artifact(logit_loom_models::ArtifactError), Diffusion(logit_loom_diffusion::Error) });

impl thin_rust_error::StructuredError for Error {
    thin_rust_error::error_visit! {
        Invalid(reason) => "invalid" { "reason" => Message(reason) },
        Library { path, message } => "library" { "path" => Bytes(path.as_os_str().as_encoded_bytes()), "message" => Message(message) },
        Incompatible(reason) => "incompatible" { "reason" => Message(reason) },
        Catalog(cause) => "catalog" { "cause" => Cause(cause) },
        Artifact(cause) => "artifact" { "cause" => Cause(cause) },
        Diffusion(cause) => "diffusion" { "cause" => Cause(cause) },
        Io { path, source } => "io" { "path" => Bytes(path.as_os_str().as_encoded_bytes()), "cause" => Cause(source) },
        Native(reason) => "native" { "reason" => Message(reason) },
        Cancelled => "cancelled" {},
        Poisoned(reason) => "poisoned" { "reason" => Message(reason) },
        Callback(reason) => "callback" { "reason" => Message(reason) },
        Allocation { what, bytes } => "allocation" { "what" => Code(what), "bytes" => ByteCount(u128::from(*bytes)) },
        Output(reason) => "output" { "reason" => Message(reason) },
    }
}

impl logit_loom_executor::ClassifiedExecutionError for Error {
    fn disposition(&self) -> logit_loom_executor::FailureDisposition {
        use logit_loom_executor::FailureDisposition;

        match self {
            Self::Cancelled => FailureDisposition::Cancelled,
            Self::Native(_) | Self::Poisoned(_) | Self::Callback(_) => FailureDisposition::Poisoned,
            Self::Invalid(_)
            | Self::Library { .. }
            | Self::Incompatible(_)
            | Self::Catalog(_)
            | Self::Artifact(_)
            | Self::Diffusion(_)
            | Self::Io { .. }
            | Self::Allocation { .. }
            | Self::Output(_) => FailureDisposition::Rejected,
        }
    }
}
