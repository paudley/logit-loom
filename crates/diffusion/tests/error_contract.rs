// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;

use logit_loom_core::CoreError;
use logit_loom_diffusion::Error;

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn diffusion_errors_keep_their_text_and_source() {
    let json = serde_json::from_str::<u8>("x").unwrap_err();
    let text = json.to_string();
    shows(
        &Error::from(CoreError::Empty { field: "name" }),
        "name must not be empty",
        None,
    );
    shows(
        &Error::from(CoreError::from(json)),
        &format!("unable to encode contract: {text}"),
        Some(&text),
    );
    shows(
        &Error::Incompatible("shape".to_owned()),
        "diffusion state is incompatible: shape",
        None,
    );
    shows(
        &Error::Intervention {
            stage: 1,
            message: "refused".to_owned(),
        },
        "diffusion intervention stage 1 failed: refused",
        None,
    );
    shows(
        &Error::Observer {
            observer: 2,
            message: "refused".to_owned(),
        },
        "diffusion observer 2 failed: refused",
        None,
    );
}
