// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validation and deterministic-encoding failures.

use std::fmt;

/// Failures raised while constructing or validating public contracts.
#[non_exhaustive]
#[derive(Debug)]
pub enum CoreError {
    /// A required field was empty.
    Empty {
        /// Stable field name.
        field: &'static str,
    },
    /// A floating-point field was NaN or infinite.
    NonFinite {
        /// Stable field name.
        field: &'static str,
    },
    /// A field violated a bounded structural contract.
    Invalid {
        /// Stable field name.
        field: &'static str,
        /// Bounded explanation.
        reason: String,
    },
    /// Deterministic JSON encoding failed.
    Serialization(serde_json::Error),
}

impl fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { field } => write!(formatter, "{field} must not be empty"),
            Self::NonFinite { field } => write!(formatter, "{field} must be finite"),
            Self::Invalid { field, reason } => write!(formatter, "{field} is invalid: {reason}"),
            Self::Serialization(cause) => write!(formatter, "unable to encode contract: {cause}"),
        }
    }
}

thin_rust_error::error_sources!(CoreError, Serialization);

thin_rust_error::variant_from!(CoreError { Serialization(serde_json::Error) });

impl thin_rust_error::StructuredError for CoreError {
    thin_rust_error::error_visit! {
        Empty { field } => "empty" { "field" => Code(field) },
        NonFinite { field } => "non-finite" { "field" => Code(field) },
        Invalid { field, reason } => "invalid" { "field" => Code(field), "reason" => Message(reason) },
        Serialization(cause) => "serialization" { "line" => Unsigned(cause.line() as u128), "column" => Unsigned(cause.column() as u128) },
    }
}

impl CoreError {
    /// Creates a structural validation error.
    pub fn invalid(field: &'static str, reason: impl Into<String>) -> Self {
        Self::Invalid {
            field,
            reason: reason.into(),
        }
    }
}
