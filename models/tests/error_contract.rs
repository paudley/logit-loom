// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;
use std::io;
use std::path::PathBuf;

use logit_loom_models::{AcquisitionReportError, ArtifactError, CatalogError};

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn parse_errors_keep_their_text_and_name_no_source() {
    let json = || serde_json::from_str::<u8>("x").unwrap_err();
    let text = json().to_string();
    shows(
        &CatalogError::Parse(json()),
        &format!("failed to parse model catalog: {text}"),
        None,
    );
    shows(
        &CatalogError::Invalid("slug".to_owned()),
        "invalid model catalog: slug",
        None,
    );
    shows(
        &AcquisitionReportError::Parse(json()),
        &format!("failed to parse model acquisition report: {text}"),
        None,
    );
    shows(
        &AcquisitionReportError::Invalid("slug".to_owned()),
        "invalid model acquisition report: slug",
        None,
    );
}

#[test]
fn artifact_errors_keep_their_text_and_source() {
    let path = || PathBuf::from("/m.gguf");
    shows(
        &ArtifactError::Unknown {
            profile: "p".to_owned(),
            source_id: "s".to_owned(),
            path: "a\"b".to_owned(),
        },
        r#"profile "p" has no artifact "s"/"a\"b""#,
        None,
    );
    shows(
        &ArtifactError::Metadata {
            path: path(),
            source: io::Error::other("gone"),
        },
        "failed to inspect artifact /m.gguf: gone",
        Some("gone"),
    );
    shows(
        &ArtifactError::Size {
            path: path(),
            actual: 1,
            expected: 2,
        },
        "artifact /m.gguf has 1 bytes; expected 2",
        None,
    );
    shows(
        &ArtifactError::Read {
            path: path(),
            source: io::Error::other("gone"),
        },
        "failed to read artifact /m.gguf: gone",
        Some("gone"),
    );
    shows(
        &ArtifactError::Digest {
            path: path(),
            actual: "aa".to_owned(),
            expected: "bb".to_owned(),
        },
        "artifact /m.gguf has SHA-256 aa; expected bb",
        None,
    );
}
