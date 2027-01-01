// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;

use logit_loom::{
    CallbackFailure, CallbackPhase, CoreError, DistributionError, ObserverError, PipelineError,
    PrefillObserverError, TransformError,
};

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
    shows(&TransformError::new("a {b}"), "a {b}", None);
    shows(&ObserverError::new("observer"), "observer", None);
    shows(&DistributionError::new("row"), "row", None);
    shows(&PrefillObserverError::new("prefill"), "prefill", None);
}

#[test]
fn pipeline_errors_keep_their_text_and_source() {
    let json = serde_json::from_str::<u8>("x").unwrap_err();
    let text = json.to_string();
    shows(
        &PipelineError::from(CoreError::Empty { field: "name" }),
        "name must not be empty",
        None,
    );
    shows(
        &PipelineError::from(CoreError::from(json)),
        &format!("unable to encode contract: {text}"),
        Some(&text),
    );
    for (error, message) in [
        (PipelineError::NotBegun, "pipeline has not begun"),
        (
            PipelineError::Failed,
            "pipeline is failed; call begin before reuse",
        ),
        (
            PipelineError::InvalidStep {
                expected: 2,
                actual: 5,
            },
            "invalid transform step 5; expected 2",
        ),
        (
            PipelineError::UnexpectedAdmission,
            "token admission has no unmatched successful transform invocation",
        ),
        (
            PipelineError::AdmissionPending,
            "previous transform invocation is still awaiting causal admission",
        ),
        (
            PipelineError::InvalidCandidates("lengths".to_owned()),
            "invalid candidate view: lengths",
        ),
        (
            PipelineError::AccountingOverflow("steps"),
            "pipeline accounting overflowed: steps",
        ),
        (
            PipelineError::Callback {
                stage: 3,
                failure: CallbackFailure {
                    phase: CallbackPhase::Apply,
                    panicked: true,
                    message: "boom".to_owned(),
                },
            },
            "transform stage 3 failed: CallbackFailure { phase: Apply, panicked: true, \
             message: \"boom\" }",
        ),
    ] {
        shows(&error, message, None);
    }
}
