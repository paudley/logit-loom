// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;
use std::io;
use std::path::PathBuf;

use logit_loom_models::{ArtifactError, CatalogError};
use logit_loom_runtime::low_level::llamacpp::Error as AdapterError;
use logit_loom_runtime::{
    CoreError, Error, ObserverError, PipelineError, PrefillObserverError, TransformError,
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
fn delegated_errors_keep_their_text_and_source() {
    let json = || serde_json::from_str::<u8>("x").unwrap_err();
    let text = json().to_string();
    let encode = format!("unable to encode contract: {text}");
    shows(
        &Error::from(AdapterError::from(io::Error::other("gone"))),
        "I/O error: gone",
        Some("gone"),
    );
    shows(&Error::from(CoreError::from(json())), &encode, Some(&text));
    shows(
        &Error::from(PipelineError::from(CoreError::from(json()))),
        &encode,
        Some(&text),
    );
    shows(&Error::from(TransformError::new("stage")), "stage", None);
    shows(&Error::from(ObserverError::new("seen")), "seen", None);
    shows(
        &Error::from(PrefillObserverError::new("prefill")),
        "prefill",
        None,
    );
    shows(
        &Error::from(CatalogError::Invalid("slug".to_owned())),
        "invalid model catalog: slug",
        None,
    );
    shows(
        &Error::from(ArtifactError::Read {
            path: PathBuf::from("/m.gguf"),
            source: io::Error::other("gone"),
        }),
        "failed to read artifact /m.gguf: gone",
        Some("gone"),
    );
}
