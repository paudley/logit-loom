// SPDX-License-Identifier: MIT OR Apache-2.0

//! Typed adapter failures.

use std::fmt;

use logit_loom::{CoreError, ObserverError, PipelineError, PrefillObserverError};

/// Failures from native execution, callback boundaries, or identity checks.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// llama.cpp or its safe binding returned an error.
    Native(String),
    /// A backend-neutral public contract was invalid.
    Contract(CoreError),
    /// A Logit Loom transform pipeline failed.
    Pipeline(PipelineError),
    /// A generated-token observer failed.
    Observer(ObserverError),
    /// A controlled-prefill observer failed.
    PrefillObserver(PrefillObserverError),
    /// A structured exact-byte feedback callback failed or panicked.
    StructuredFeedback(String),
    /// A structured authoritative validator failed or panicked.
    StructuredValidator(String),
    /// A caller supplied an invalid bounded argument.
    Invalid(String),
    /// An artifact or checkpoint belongs to another execution identity.
    Incompatible(String),
    /// Native state is uncertain after a failed reversible operation.
    Poisoned(String),
    /// A local artifact could not be read.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(reason) => write!(formatter, "llama.cpp error: {reason}"),
            Self::Contract(cause) => cause.fmt(formatter),
            Self::Pipeline(cause) => cause.fmt(formatter),
            Self::Observer(cause) => cause.fmt(formatter),
            Self::PrefillObserver(cause) => cause.fmt(formatter),
            Self::StructuredFeedback(reason) => {
                write!(formatter, "structured byte feedback failed: {reason}")
            }
            Self::StructuredValidator(reason) => {
                write!(formatter, "structured validator failed: {reason}")
            }
            Self::Invalid(reason) => write!(formatter, "invalid argument: {reason}"),
            Self::Incompatible(reason) => write!(formatter, "incompatible artifact: {reason}"),
            Self::Poisoned(reason) => write!(formatter, "session is poisoned: {reason}"),
            Self::Io(cause) => write!(formatter, "I/O error: {cause}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(cause) => cause.source(),
            Self::Pipeline(cause) => cause.source(),
            Self::Observer(cause) => cause.source(),
            Self::PrefillObserver(cause) => cause.source(),
            Self::Io(cause) => Some(cause),
            Self::Native(_)
            | Self::StructuredFeedback(_)
            | Self::StructuredValidator(_)
            | Self::Invalid(_)
            | Self::Incompatible(_)
            | Self::Poisoned(_) => None,
        }
    }
}

thin_rust_error::variant_from!(Error { Contract(CoreError), Pipeline(PipelineError), Observer(ObserverError), PrefillObserver(PrefillObserverError), Io(std::io::Error) });

impl thin_rust_error::StructuredError for Error {
    thin_rust_error::error_visit! {
        Native(reason) => "native" { "reason" => Message(reason) },
        Contract(cause) => "contract" { "cause" => Cause(cause) },
        Pipeline(cause) => "pipeline" { "cause" => Cause(cause) },
        Observer(cause) => "observer" { "cause" => Cause(cause) },
        PrefillObserver(cause) => "prefill-observer" { "cause" => Cause(cause) },
        StructuredFeedback(reason) => "structured-feedback" { "reason" => Message(reason) },
        StructuredValidator(reason) => "structured-validator" { "reason" => Message(reason) },
        Invalid(reason) => "invalid" { "reason" => Message(reason) },
        Incompatible(reason) => "incompatible" { "reason" => Message(reason) },
        Poisoned(reason) => "poisoned" { "reason" => Message(reason) },
        Io(cause) => "io" { "cause" => Cause(cause) },
    }
}

pub(crate) fn native(error: impl fmt::Display) -> Error {
    Error::Native(error.to_string())
}
