// SPDX-License-Identifier: MIT OR Apache-2.0

//! Select the linked native source identity for receipts and checkpoints.

use std::env::{self, VarError};

fn metadata(key: &str) -> Result<Option<String>, String> {
    match env::var(key) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => Err(format!("{key} must be UTF-8")),
    }
}

fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn main() -> Result<(), String> {
    println!("cargo::rerun-if-changed=build.rs");
    let binding = metadata("DEP_LLAMA_BINDING_REVISION")?;
    let upstream = metadata("DEP_LLAMA_UPSTREAM_REVISION")?;
    let source = metadata("DEP_LLAMA_SOURCE_IDENTITY")?;

    let (binding, upstream, source) = match (binding.as_deref(), upstream.as_deref(), source.as_deref()) {
        // Registry release 0.7.0 predates links metadata. Cargo does not expose
        // dependency provenance here, so label these as the declared pins.
        // Any source override must supply the full binding pair's metadata.
        (None, None, None) => (
            "49d8c466cd9674601e5a0467747cd152402de595",
            "22397c31a00e78f55ae556c41fc78b717c5911bd",
            concat!(
                "registry-pins:llama-cpp-4=sha256:1e96540d25df04a9ca6c6eeb01e8dea0cf7616ead1cae4853c37b7175dcba620,",
                "llama-cpp-sys-4=sha256:214c3edb9ae21c244a7cad2caf8e33a98a68d1f82a070542bf482915bda17834",
            ),
        ),
        (Some(binding), Some(upstream), Some(source)) => {
            if !lower_hex(binding, 40) || !lower_hex(upstream, 40) {
                return Err("llama native build metadata must identify binding_revision and upstream_revision by full lowercase Git commit IDs".into());
            }
            if !source.strip_prefix("blake3:").is_some_and(|digest| lower_hex(digest, 64)) {
                return Err("llama native build metadata source_identity must be blake3: followed by a full lowercase digest".into());
            }
            (binding, upstream, source)
        }
        _ => return Err("incomplete llama native build metadata: provide binding_revision, upstream_revision and source_identity together".into()),
    };
    println!("cargo::rustc-env=LOOM_LLAMA_BINDING_REVISION={binding}");
    println!("cargo::rustc-env=LOOM_LLAMA_UPSTREAM_REVISION={upstream}");
    println!("cargo::rustc-env=LOOM_LLAMA_SOURCE_IDENTITY={source}");
    Ok(())
}
