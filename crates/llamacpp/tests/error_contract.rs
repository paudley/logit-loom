// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;
use std::io;

use logit_loom::{CoreError, ObserverError, PipelineError, PrefillObserverError};
use logit_loom_llamacpp::{ByteFeedbackError, Error, StructuredValidatorError};

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn callback_errors_show_their_message() {
    fn public(error: &(impl StdError + thin_rust_error::StructuredError), message: &str) {
        shows(error, message, None);
    }
    public(&ByteFeedbackError::new("a {b}"), "a {b}");
    public(&StructuredValidatorError::new("schema"), "schema");
}

#[test]
fn adapter_errors_keep_their_text() {
    let detail = || "detail".to_owned();
    for (error, message) in [
        (Error::Native(detail()), "llama.cpp error: detail"),
        (
            Error::StructuredFeedback(detail()),
            "structured byte feedback failed: detail",
        ),
        (
            Error::StructuredValidator(detail()),
            "structured validator failed: detail",
        ),
        (Error::Invalid(detail()), "invalid argument: detail"),
        (
            Error::Incompatible(detail()),
            "incompatible artifact: detail",
        ),
        (Error::Poisoned(detail()), "session is poisoned: detail"),
    ] {
        shows(&error, message, None);
    }
}

#[test]
fn delegated_errors_keep_their_text_and_source() {
    let json = || serde_json::from_str::<u8>("x").unwrap_err();
    let text = json().to_string();
    let encode = format!("unable to encode contract: {text}");
    shows(&Error::from(CoreError::from(json())), &encode, Some(&text));
    shows(
        &Error::from(PipelineError::from(CoreError::from(json()))),
        &encode,
        Some(&text),
    );
    shows(&Error::from(ObserverError::new("seen")), "seen", None);
    shows(
        &Error::from(PrefillObserverError::new("prefill")),
        "prefill",
        None,
    );
    shows(
        &Error::from(io::Error::other("gone")),
        "I/O error: gone",
        Some("gone"),
    );
}
