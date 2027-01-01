// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;
use std::io;
use std::path::PathBuf;

use logit_loom_core::CoreError;
use logit_loom_diffusion::Error as DiffusionError;
use logit_loom_diffusion_sdcpp::Error;
use logit_loom_models::{ArtifactError, CatalogError};

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn adapter_errors_keep_their_text() {
    for (error, message) in [
        (
            Error::Invalid("steps".to_owned()),
            "invalid stable-diffusion.cpp input: steps",
        ),
        (
            Error::Library {
                path: PathBuf::from("/lib/sd.so"),
                message: "absent".to_owned(),
            },
            "failed to load stable-diffusion.cpp companion /lib/sd.so: absent",
        ),
        (
            Error::Incompatible("abi".to_owned()),
            "incompatible stable-diffusion.cpp companion: abi",
        ),
        (
            Error::Native("status 2".to_owned()),
            "stable-diffusion.cpp native failure: status 2",
        ),
        (Error::Cancelled, "stable-diffusion.cpp execution cancelled"),
        (
            Error::Poisoned("cleanup".to_owned()),
            "stable-diffusion.cpp session is poisoned: cleanup",
        ),
        (
            Error::Callback("step".to_owned()),
            "diffusion step program failed: step",
        ),
        (
            Error::Allocation {
                what: "latents",
                bytes: 64,
            },
            "the host allocator refused 64 bytes for latents",
        ),
        (
            Error::Output("sink".to_owned()),
            "diffusion image output failed: sink",
        ),
    ] {
        shows(&error, message, None);
    }
}

#[test]
fn delegated_errors_keep_their_text_and_source() {
    shows(
        &Error::Io {
            path: PathBuf::from("/m.gguf"),
            source: io::Error::other("gone"),
        },
        "failed to inspect /m.gguf: gone",
        Some("gone"),
    );
    shows(
        &Error::from(CatalogError::Invalid("slug".to_owned())),
        "invalid model catalog: slug",
        None,
    );
    shows(
        &Error::from(ArtifactError::Metadata {
            path: PathBuf::from("/m.gguf"),
            source: io::Error::other("gone"),
        }),
        "failed to inspect artifact /m.gguf: gone",
        Some("gone"),
    );
    let json = serde_json::from_str::<u8>("x").unwrap_err();
    let text = json.to_string();
    shows(
        &Error::from(DiffusionError::from(CoreError::from(json))),
        &format!("unable to encode contract: {text}"),
        Some(&text),
    );
}
