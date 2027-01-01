// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;

use logit_loom_core::CoreError;

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn core_errors_keep_their_text_and_source() {
    let json = serde_json::from_str::<u8>("x").unwrap_err();
    let text = json.to_string();
    shows(
        &CoreError::Empty { field: "name" },
        "name must not be empty",
        None,
    );
    shows(
        &CoreError::NonFinite { field: "scale" },
        "scale must be finite",
        None,
    );
    shows(
        &CoreError::invalid("digest", "too short"),
        "digest is invalid: too short",
        None,
    );
    shows(
        &CoreError::from(json),
        &format!("unable to encode contract: {text}"),
        Some(&text),
    );
}
