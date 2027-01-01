// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runtime callback and pipeline failures.

use std::fmt;

use logit_loom_core::{CallbackFailure, CoreError};

/// Implements the error traits of a type that holds one caller message.
macro_rules! message_error {
    ($kind:ident, $code:literal) => {
        impl fmt::Display for $kind {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.message)
            }
        }

        impl std::error::Error for $kind {}

        impl thin_rust_error::StructuredError for $kind {
            thin_rust_error::error_visit! {
                @record self { message } => $code { "message" => Message(&self.message) }
            }
        }
    };
}

message_error!(TransformError, "transform");
message_error!(ObserverError, "observer");
message_error!(DistributionError, "distribution");
message_error!(PrefillObserverError, "prefill-observer");

/// Error returned by a user-defined logit transform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformError {
    message: String,
}

impl TransformError {
    /// Creates an implementation error.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Error returned by a generated-token observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObserverError {
    message: String,
}

impl ObserverError {
    /// Creates an observer error.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Error returned when a logit row cannot be measured as a distribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistributionError {
    message: String,
}

impl DistributionError {
    /// Creates a distribution-measurement error.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Error returned by a prefill observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillObserverError {
    message: String,
}

impl PrefillObserverError {
    /// Creates a prefill observer error.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Failure while validating or executing an ordered pipeline.
#[non_exhaustive]
#[derive(Debug)]
pub enum PipelineError {
    /// A public contract was invalid.
    Contract(CoreError),
    /// A pipeline was used before a successful [`Pipeline::begin`](crate::Pipeline::begin).
    NotBegun,
    /// A failed pipeline was reused without beginning a fresh call.
    Failed,
    /// The caller supplied a sampling step out of sequence.
    InvalidStep {
        /// Next zero-based step expected by the pipeline.
        expected: u32,
        /// Step supplied by the caller.
        actual: u32,
    },
    /// A token was reported without a successful unmatched transform step.
    UnexpectedAdmission,
    /// A new step began before the prior selected token was reported.
    AdmissionPending,
    /// Candidate arrays disagreed or exceeded a supported bound.
    InvalidCandidates(String),
    /// Exact mechanical accounting exceeded its integer representation.
    AccountingOverflow(&'static str),
    /// One user callback returned an error or panicked.
    Callback {
        /// Zero-based stage index.
        stage: usize,
        /// Contained failure.
        failure: CallbackFailure,
    },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(cause) => cause.fmt(formatter),
            Self::NotBegun => formatter.write_str("pipeline has not begun"),
            Self::Failed => formatter.write_str("pipeline is failed; call begin before reuse"),
            Self::InvalidStep { expected, actual } => write!(
                formatter,
                "invalid transform step {actual}; expected {expected}"
            ),
            Self::UnexpectedAdmission => formatter
                .write_str("token admission has no unmatched successful transform invocation"),
            Self::AdmissionPending => formatter
                .write_str("previous transform invocation is still awaiting causal admission"),
            Self::InvalidCandidates(reason) => {
                write!(formatter, "invalid candidate view: {reason}")
            }
            Self::AccountingOverflow(counter) => {
                write!(formatter, "pipeline accounting overflowed: {counter}")
            }
            Self::Callback { stage, failure } => {
                write!(formatter, "transform stage {stage} failed: {failure:?}")
            }
        }
    }
}

impl std::error::Error for PipelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(cause) => cause.source(),
            Self::NotBegun
            | Self::Failed
            | Self::InvalidStep { .. }
            | Self::UnexpectedAdmission
            | Self::AdmissionPending
            | Self::InvalidCandidates(_)
            | Self::AccountingOverflow(_)
            | Self::Callback { .. } => None,
        }
    }
}

thin_rust_error::variant_from!(PipelineError { Contract(CoreError) });

impl thin_rust_error::StructuredError for PipelineError {
    thin_rust_error::error_visit! {
        Contract(cause) => "contract" { "cause" => Cause(cause) },
        NotBegun => "not-begun" {},
        Failed => "failed" {},
        InvalidStep { expected, actual } => "invalid-step" { "expected" => Unsigned(u128::from(*expected)), "actual" => Unsigned(u128::from(*actual)) },
        UnexpectedAdmission => "unexpected-admission" {},
        AdmissionPending => "admission-pending" {},
        InvalidCandidates(reason) => "invalid-candidates" { "reason" => Message(reason) },
        AccountingOverflow(counter) => "accounting-overflow" { "counter" => Text(counter) },
        Callback { stage, failure } => "callback" { "stage" => Unsigned(*stage as u128), "failure" => Record(failure) },
    }
}
