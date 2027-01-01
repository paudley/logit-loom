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
use logit_loom_tokenizer as contracts;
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
#[expect(clippy::too_many_lines, reason = "the body is a table of recorded text")]
fn each_contract_reads_and_writes_its_recorded_bytes() {
    recorded! {
        BatchCandidate [
            r#"{"sequences":4294967295,"tokens":4294967295,"bytes":18446744073709551615}"#,
        ]
        BatchLimits [
            r#"{"maximum_rows":4294967295,"maximum_bytes":18446744073709551615,"maximum_tokens":18446744073709551615,"bucket_width":4294967295}"#,
        ]
        BpeMerge [
            r#"{"left":42,"right":42,"merged":42,"rank":4294967295}"#,
        ]
        BpeBoundaryTokens [
            r#"{"beginning":42,"ending":42}"#,
            r#"{"beginning":null,"ending":null}"#,
        ]
        CacheConfig [
            r#"{"maximum_entries":4294967295,"maximum_bytes":18446744073709551615,"maximum_span_bytes":4294967295,"admission_frequency":255,"sketch_width":4294967295}"#,
        ]
        CacheStats [
            r#"{"hits":18446744073709551615,"misses":18446744073709551615,"admissions":18446744073709551615,"evictions":18446744073709551615,"bypasses":18446744073709551615,"bytes_avoided":18446744073709551615,"resident_bytes":18446744073709551615,"resident_entries":18446744073709551615}"#,
        ]
        ChunkPolicy [
            r#"{"maximum_tokens":4294967295,"overlap_tokens":4294967295,"maximum_chunks":4294967295}"#,
        ]
        SourceChunk [
            r#"{"token_start":18446744073709551615,"token_end":18446744073709551615,"source_start":18446744073709551615,"source_end":18446744073709551615}"#,
        ]
        ChunkPlan [
            r#"{"chunks":[{"token_start":18446744073709551615,"token_end":18446744073709551615,"source_start":18446744073709551615,"source_end":18446744073709551615}],"complete":true}"#,
            r#"{"chunks":[],"complete":true}"#,
        ]
        TokenizationIdentity [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","vocabulary":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","merges":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","normalizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","unicode":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","added_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        TokenizationIdentityV2 [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","vocabulary":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","merges":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","normalizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","pretokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","unicode":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","added_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","special_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","policy_schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        TokenizationPolicy [
            r#"{"boundary_tokens":"none","source_special_tokens":"ordinary-text","offsets":"omit","count_through":18446744073709551615}"#,
            r#"{"boundary_tokens":"none","source_special_tokens":"ordinary-text","offsets":"omit","count_through":null}"#,
        ]
        BoundaryTokenPolicy [
            r#""none""#,
            r#""beginning""#,
            r#""ending""#,
            r#""both""#,
        ]
        SourceSpecialTokenPolicy [
            r#""ordinary-text""#,
            r#""recognize-configured""#,
        ]
        OffsetPolicy [
            r#""omit""#,
            r#""include""#,
        ]
        TokenSpan [
            r#"{"token":42,"start":4294967295,"end":4294967295}"#,
        ]
        CountResult [
            r#"{"count":18446744073709551615,"complete":true}"#,
        ]
        TokenizationOracleReceipt [
            r#"{"tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","policy":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","cases":4294967295,"source_bytes":18446744073709551615,"tokens":18446744073709551615,"transcript":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        PoolConfig [
            r#"{"workers":4294967295,"queue_capacity":4294967295}"#,
        ]
        PoolReceipt [
            r#"{"workers":4294967295,"queue_capacity":4294967295,"submitted":18446744073709551615,"completed":18446744073709551615,"panicked":18446744073709551615,"joined":true}"#,
        ]
        QwenPretokenizer [
            r#""qwen2""#,
            r#""qwen35""#,
        ]
        QwenDocumentKind [
            r#""qwen2""#,
            r#""qwen35""#,
            r#""qwen4""#,
        ]
        QwenTokenizerConfig [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundaries":{"beginning":42,"ending":42}}"#,
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundaries":{"beginning":null,"ending":null}}"#,
        ]
    }
}

/// A reader accepts a document that leaves out an optional or defaulted field.
#[test]
#[rustfmt::skip]
fn an_absent_optional_field_reads_as_its_default() {
    assert_eq!(
        write("BpeBoundaryTokens", &read::<contracts::BpeBoundaryTokens>("BpeBoundaryTokens", "{}")),
        r#"{"beginning":null,"ending":null}"#
    );
    assert_eq!(
        write("TokenizationPolicy", &read::<contracts::TokenizationPolicy>("TokenizationPolicy", r#"{"boundary_tokens":"none","source_special_tokens":"ordinary-text","offsets":"omit"}"#)),
        r#"{"boundary_tokens":"none","source_special_tokens":"ordinary-text","offsets":"omit","count_through":null}"#
    );
}
