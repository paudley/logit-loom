// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded JSON of every public contract of this crate.
//!
//! Digests hash these bytes, so a stored identity stays valid only while each
//! contract reads its recorded text and writes the same bytes again. The
//! values exercise the encoding and need not pass a contract's validation.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a failed case names its contract and its recorded text"
)]

use logit_loom_core::Digest;
use logit_loom_executor as contracts;
use serde::{Serialize, de::DeserializeOwned};

const DOMAIN: &str = "recorded-contract-bytes";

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
        assert_eq!(
            Digest::of_serializable(DOMAIN, &value).expect("a recorded contract has a digest"),
            Digest::of_bytes(DOMAIN, text.as_bytes()),
            "{name} changed its digest"
        );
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
        ExecutorState [
            r#""unloaded""#,
            r#""resident""#,
            r#""busy""#,
            r#""poisoned""#,
            r#""closed""#,
        ]
        FailureDisposition [
            r#""rejected""#,
            r#""cancelled""#,
            r#""poisoned""#,
        ]
        BufferSpec [
            r#"{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"quote \" slash \\ end"}"#,
            r#"{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"line\nfeed\ttab"}"#,
        ]
        CleanupReceipt [
            r#"{"backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","cleared_epoch":18446744073709551615,"confirmed":true}"#,
        ]
        WholeGenerationFailure [
            r#""rejected""#,
            r#""unsupported""#,
            r#""cancelled""#,
            r#""deadline""#,
            r#""backend""#,
            r#""protocol""#,
            r#""commit-uncertain""#,
        ]
        ProviderOwnedSampler [
            r#"{"temperature":3.4028235e+38,"top_p":0.33333334}"#,
            r#"{"temperature":0.33333334,"top_p":0.1}"#,
        ]
        ProviderOwnedGenerationPlan [
            r#"{"max_tokens":4294967295,"seed":4294967295,"sampler":{"temperature":16777216.0,"top_p":3.4028235e+38}}"#,
            r#"{"max_tokens":4294967295,"seed":4294967295,"sampler":null}"#,
        ]
        WholeGenerationPlan [
            r#"{"authority":"exact","plan":{"sampling":{"seed":4294967295,"temperature":3.4028235e+38,"top_k":-7,"top_p":0.1,"min_p":1.0,"typical_p":-2.5,"repetition":{"last_n":-7,"repeat_penalty":0.33333334,"frequency_penalty":0.1,"presence_penalty":1.0},"dry":{"multiplier":16777216.0,"base":3.4028235e+38,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["b-2"]},"mirostat":{"version":"v1","tau":0.33333334,"eta":0.1,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":0.33333334}],"grammar":{"source":"\u0001é😀/","root":"b-2"},"stops":[[255]]}}"#,
            r#"{"authority":"provider-owned","plan":{"max_tokens":4294967295,"seed":4294967295,"sampler":{"temperature":3.4028235e+38,"top_p":0.33333334}}}"#,
            r#"{"authority":"exact","plan":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":-2.5,"min_p":1e-7,"typical_p":16777216.0},"max_tokens":4294967295,"biases":[],"stops":[]}}"#,
            r#"{"authority":"provider-owned","plan":{"max_tokens":4294967295,"seed":4294967295,"sampler":null}}"#,
        ]
        WholeGenerationEvidence [
            r#"{"media_type":"line\nfeed\ttab","identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":[255]}"#,
            r#"{"media_type":"\u0001é😀/","identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":[]}"#,
        ]
        WholeGenerationReceipt [
            r#"{"request":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","evidence":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"terminal_verified":true}"#,
            r#"{"request":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","evidence":[],"terminal_verified":true}"#,
        ]
        DurabilityReceipt [
            r#"{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        WholeGenerationCommitReceipt [
            r#"{"request":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","durability":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","acknowledged":true}"#,
        ]
    }
}

/// A reader accepts a document that leaves out an optional or defaulted field.
#[test]
#[rustfmt::skip]
fn an_absent_optional_field_reads_as_its_default() {
    assert_eq!(
        write("ProviderOwnedGenerationPlan", &read::<contracts::ProviderOwnedGenerationPlan>("ProviderOwnedGenerationPlan", r#"{"max_tokens":4294967295,"seed":4294967295}"#)),
        r#"{"max_tokens":4294967295,"seed":4294967295,"sampler":null}"#
    );
}
