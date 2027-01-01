// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded JSON of every public contract of this crate.
//!
//! A stored receipt stays readable only while each contract reads its recorded
//! text and writes the same bytes again. The values exercise the encoding and
//! need not pass a contract's validation.

#![expect(
    clippy::panic,
    reason = "a failed case names its contract and its recorded text"
)]

use logit_loom_models as contracts;
use serde::{Serialize, de::DeserializeOwned};

fn read<T: DeserializeOwned>(name: &str, text: &str) -> T {
    serde_json::from_str(text).unwrap_or_else(|error| panic!("{name} reads {text}: {error}"))
}

fn write<T: Serialize>(name: &str, value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|error| panic!("{name} writes: {error}"))
}

fn holds<T: Serialize + DeserializeOwned>(name: &str, recorded: &[&str]) {
    for &text in recorded {
        let value = read::<T>(name, text);
        assert_eq!(write(name, &value), text, "{name} changed its bytes");
    }
}

macro_rules! recorded {
    ($($contract:ident [$($text:literal),+ $(,)?])+) => {
        $(holds::<contracts::$contract>(stringify!($contract), &[$($text),+]);)+
    };
}

#[test]
#[rustfmt::skip]
fn each_contract_reads_and_writes_its_recorded_bytes() {
    recorded! {
        AcquisitionReport [
            r#"{"schema_version":4294967295,"identity_domain":"line\nfeed\ttab","catalog_sha256":"\u0001é😀/","recorded_at_utc":"b-2","hf_cli_version":"a","filesystem_available_bytes":18446744073709551615,"profiles":[{"profile_id":"b-2","method":"hf-fetch","status":"verified","catalog_artifact_bytes":18446744073709551615,"verified_artifact_bytes":18446744073709551615,"measured_profile_storage_bytes":18446744073709551615,"verified_artifacts":[{"catalog_domain":"\u0001é😀/","catalog_sha256":"b-2","profile_id":"a","source_id":"quote \" slash \\ end","repository":"line\nfeed\ttab","revision":"\u0001é😀/","artifact_path":"b-2","bytes":18446744073709551615,"sha256":"line\nfeed\ttab"}],"pending_artifacts":[{"source_id":"a","artifact_path":"quote \" slash \\ end","reason":"artifact-not-present"}]}]}"#,
            r#"{"schema_version":4294967295,"identity_domain":"\u0001é😀/","catalog_sha256":"b-2","recorded_at_utc":"a","hf_cli_version":"quote \" slash \\ end","filesystem_available_bytes":18446744073709551615,"profiles":[]}"#,
        ]
        AcquisitionMethod [
            r#""hf-fetch""#,
            r#""existing-local-artifacts""#,
            r#""mixed""#,
        ]
        AcquisitionStatus [
            r#""verified""#,
            r#""partial""#,
        ]
        ProfileAcquisition [
            r#"{"profile_id":"\u0001é😀/","method":"hf-fetch","status":"verified","catalog_artifact_bytes":18446744073709551615,"verified_artifact_bytes":18446744073709551615,"measured_profile_storage_bytes":18446744073709551615,"verified_artifacts":[{"catalog_domain":"line\nfeed\ttab","catalog_sha256":"\u0001é😀/","profile_id":"b-2","source_id":"a","repository":"quote \" slash \\ end","revision":"line\nfeed\ttab","artifact_path":"\u0001é😀/","bytes":18446744073709551615,"sha256":"quote \" slash \\ end"}],"pending_artifacts":[{"source_id":"b-2","artifact_path":"a","reason":"artifact-not-present"}]}"#,
            r#"{"profile_id":"b-2","method":"hf-fetch","status":"verified","catalog_artifact_bytes":18446744073709551615,"verified_artifact_bytes":18446744073709551615,"measured_profile_storage_bytes":null,"verified_artifacts":[],"pending_artifacts":[]}"#,
        ]
        PendingArtifact [
            r#"{"source_id":"a","artifact_path":"quote \" slash \\ end","reason":"artifact-not-present"}"#,
            r#"{"source_id":"quote \" slash \\ end","artifact_path":"line\nfeed\ttab","reason":"artifact-not-present"}"#,
        ]
        PendingReason [
            r#""artifact-not-present""#,
        ]
        Modality [
            r#""text""#,
            r#""image""#,
        ]
        Role [
            r#""toy""#,
            r#""advanced""#,
        ]
        AdapterTarget [
            r#""llamacpp""#,
            r#""diffusion""#,
        ]
        IntegrationStatus [
            r#""catalogued""#,
            r#""first-class""#,
        ]
        AcceptanceStatus [
            r#""not-run""#,
            r#""passed""#,
        ]
        RemoteCodePolicy [
            r#""forbidden""#,
        ]
        ArtifactReceipt [
            r#"{"catalog_domain":"b-2","catalog_sha256":"a","profile_id":"quote \" slash \\ end","source_id":"line\nfeed\ttab","repository":"\u0001é😀/","revision":"b-2","artifact_path":"a","bytes":18446744073709551615,"sha256":"\u0001é😀/"}"#,
            r#"{"catalog_domain":"a","catalog_sha256":"quote \" slash \\ end","profile_id":"line\nfeed\ttab","source_id":"\u0001é😀/","repository":"b-2","revision":"a","artifact_path":"quote \" slash \\ end","bytes":18446744073709551615,"sha256":null}"#,
        ]
    }
}

/// A reader accepts a document that leaves out an optional or defaulted field.
#[test]
#[rustfmt::skip]
fn an_absent_optional_field_reads_as_its_default() {
    assert_eq!(
        write("ProfileAcquisition", &read::<contracts::ProfileAcquisition>("ProfileAcquisition", r#"{"profile_id":"a","method":"hf-fetch","status":"verified","catalog_artifact_bytes":18446744073709551615,"verified_artifact_bytes":18446744073709551615,"verified_artifacts":[],"pending_artifacts":[]}"#)),
        r#"{"profile_id":"a","method":"hf-fetch","status":"verified","catalog_artifact_bytes":18446744073709551615,"verified_artifact_bytes":18446744073709551615,"measured_profile_storage_bytes":null,"verified_artifacts":[],"pending_artifacts":[]}"#
    );
    assert_eq!(
        write("ArtifactReceipt", &read::<contracts::ArtifactReceipt>("ArtifactReceipt", r#"{"catalog_domain":"a","catalog_sha256":"a","profile_id":"a","source_id":"a","repository":"a","revision":"a","artifact_path":"a","bytes":18446744073709551615}"#)),
        r#"{"catalog_domain":"a","catalog_sha256":"a","profile_id":"a","source_id":"a","repository":"a","revision":"a","artifact_path":"a","bytes":18446744073709551615,"sha256":null}"#
    );
}
