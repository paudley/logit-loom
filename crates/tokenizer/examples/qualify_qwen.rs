// SPDX-License-Identifier: MIT OR Apache-2.0

//! Differentially qualifies the public ranked-BPE Qwen adapter against the
//! exact Rust tokenizer pipeline loaded from the same caller-supplied JSON.
//!
//! When the document is the Qwen4 tokenizer, the receipt also records whether
//! the content segments of the published Qwen4 chat reference token IDs are
//! reproduced; protocol tokens such as `<|im_start|>` are not tokenized from
//! text by the chat encoding, so only the content segments are checked.

#![expect(clippy::print_stdout, reason = "this example prints its result")]

use std::error::Error;
use std::path::PathBuf;
use std::str::FromStr;

use logit_loom_core::{Digest, TokenId};
use logit_loom_tokenizer::{
    BoundaryTokenPolicy, BpeBoundaryTokens, CancellationToken, OffsetPolicy, QwenDocumentKind,
    QwenRankedBpe, QwenTokenizerConfig, SourceSpecialTokenPolicy, TokenSpan, TokenizationIdentity,
    TokenizationIdentityV2, TokenizationOracleCase, TokenizationOracleReceipt, TokenizationPolicy,
    qualify_tokenizer_oracle,
};
use serde::Serialize;
use tokenizers::Tokenizer;

const CORPUS: &[&str] = &[
    "",
    "hello",
    "The quick brown fox can't jump 13.5 times.\n",
    "  leading\tand trailing  ",
    "\r\n\nline one\r\nline two",
    "café déjà vu",
    "cafe\u{301} de\u{301}ja\u{300} vu",
    "中文、かな、한국어",
    "العَرَبِيَّةُ",
    "हिन्दी और संस्कृत",
    "👩🏽‍💻🧑‍🚀🏳️‍🌈",
    "fn main() { println!(\"<tag>&value\"); }\n",
    "<|im_start|>user\nhello<|im_end|>",
    "<tool_call>{\"name\":\"x\"}</tool_call>",
    "Write a Python function to merge two sorted linked lists. <think>",
    "<think>\nreason</think><tool_response>ok</tool_response>",
    " function merge sorted linked lists Reasoning effort",
    "<|fim_prefix|>def f():\n<|fim_suffix|>\n<|fim_middle|>x <|file_sep|> y<|repo_name|><|fim_pad|>",
    "\u{2003}\u{2009}\u{00a0}\t\n",
    "Z͑͗͛a̐͊l͌g̎o̅",
];

#[derive(Debug, Serialize)]
struct Qualification {
    schema: &'static str,
    tokenizer_json_bytes: u64,
    tokenizer_json_blake3: String,
    pretokenizer: logit_loom_tokenizer::QwenPretokenizer,
    document_kind: QwenDocumentKind,
    qwen4_reference_segments_match: Option<bool>,
    legacy_identity: TokenizationIdentity,
    identity: TokenizationIdentityV2,
    ordinary_text: TokenizationOracleReceipt,
    configured_specials: TokenizationOracleReceipt,
    hostile_nul_rejected: bool,
    cancelled_before_work: bool,
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut arguments = std::env::args_os().skip(1);
    let tokenizer_path = PathBuf::from(
        arguments
            .next()
            .ok_or("usage: qualify_qwen TOKENIZER_JSON MODEL_BLAKE3")?,
    );
    let model = arguments
        .next()
        .ok_or("usage: qualify_qwen TOKENIZER_JSON MODEL_BLAKE3")?
        .into_string()
        .map_err(|_not_utf8| "model digest must be UTF-8")?;
    if arguments.next().is_some() {
        return Err("usage: qualify_qwen TOKENIZER_JSON MODEL_BLAKE3".into());
    }
    let model = Digest::from_str(&model)?;
    let tokenizer_json = std::fs::read(tokenizer_path)?;
    let ranked = QwenRankedBpe::from_tokenizer_json(
        QwenTokenizerConfig {
            model,
            boundaries: BpeBoundaryTokens::default(),
        },
        &tokenizer_json,
    )?;
    let ordinary_text = qualify_policy(
        &ranked,
        &tokenizer_json,
        SourceSpecialTokenPolicy::OrdinaryText,
    )?;
    let configured_specials = qualify_policy(
        &ranked,
        &tokenizer_json,
        SourceSpecialTokenPolicy::RecognizeConfigured,
    )?;
    let hostile_policy = policy(SourceSpecialTokenPolicy::OrdinaryText);
    let hostile_nul_rejected = logit_loom_tokenizer::ExactTokenizer::count(
        &ranked,
        b"a\0b",
        &hostile_policy,
        &CancellationToken::default(),
    )
    .is_err();
    let cancellation = CancellationToken::default();
    cancellation.request();
    let cancelled_before_work = logit_loom_tokenizer::ExactTokenizer::count(
        &ranked,
        b"cancel",
        &hostile_policy,
        &cancellation,
    )
    .is_err();
    let receipt = Qualification {
        schema: "logit-loom-qwen-ranked-bpe-qualification-v2",
        tokenizer_json_bytes: u64::try_from(tokenizer_json.len())?,
        tokenizer_json_blake3: thin_rust_hex::encode(
            thin_rust_blake3::hash(&tokenizer_json).as_bytes(),
        ),
        pretokenizer: ranked.pretokenizer(),
        document_kind: ranked.document_kind(),
        qwen4_reference_segments_match: (ranked.document_kind() == QwenDocumentKind::Qwen4)
            .then(|| reference_segments_match(&ranked))
            .transpose()?,
        legacy_identity: logit_loom_tokenizer::ExactTokenizer::identity(&ranked).clone(),
        identity: logit_loom_tokenizer::ExactTokenizer::identity_v2(&ranked)
            .ok_or("the Qwen adapter exposes no split identity")?
            .clone(),
        ordinary_text,
        configured_specials,
        hostile_nul_rejected,
        cancelled_before_work,
    };
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    if receipt.qwen4_reference_segments_match == Some(false) {
        return Err("published Qwen4 reference token IDs are not reproduced".into());
    }
    Ok(())
}

/// Content segments of the published Qwen4 chat reference for a high-effort
/// system line and a user message containing a literal `<think>`.
const QWEN4_REFERENCE_SEGMENTS: &[(&str, &[i32])] = &[
    ("system", &[8678]),
    ("\n", &[198]),
    (
        "Reasoning effort is set to high.",
        &[24342, 286, 4879, 369, 716, 310, 1496, 13],
    ),
    ("user", &[846]),
    (
        "Write a Python function to merge two sorted linked lists. <think>",
        &[
            7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        ],
    ),
    ("assistant", &[74455]),
];

fn reference_segments_match(ranked: &QwenRankedBpe) -> Result<bool, Box<dyn Error + Send + Sync>> {
    let mut all = true;
    for (source, expected) in QWEN4_REFERENCE_SEGMENTS {
        let mut spans = Vec::new();
        logit_loom_tokenizer::ExactTokenizer::tokenize_into(
            ranked,
            source.as_bytes(),
            &policy(SourceSpecialTokenPolicy::OrdinaryText),
            &mut spans,
            &CancellationToken::default(),
        )?;
        let actual = spans
            .iter()
            .map(|span| span.token.get())
            .collect::<Vec<_>>();
        all &= actual == *expected;
    }
    Ok(all)
}

fn qualify_policy(
    ranked: &QwenRankedBpe,
    tokenizer_json: &[u8],
    special_tokens: SourceSpecialTokenPolicy,
) -> Result<TokenizationOracleReceipt, Box<dyn Error + Send + Sync>> {
    let mut reference = if ranked.document_kind() == QwenDocumentKind::Qwen4
        && special_tokens == SourceSpecialTokenPolicy::OrdinaryText
    {
        // Qwen4 content never produces a control token, so every added token
        // is marked special before the ordinary-text switch applies.
        let mut document: serde_json::Value = serde_json::from_slice(tokenizer_json)?;
        for token in document["added_tokens"]
            .as_array_mut()
            .ok_or("added_tokens is absent")?
        {
            token["special"] = serde_json::Value::Bool(true);
        }
        Tokenizer::from_bytes(serde_json::to_vec(&document)?)?
    } else {
        Tokenizer::from_bytes(tokenizer_json)?
    };
    reference.set_encode_special_tokens(special_tokens == SourceSpecialTokenPolicy::OrdinaryText);
    let expected = CORPUS
        .iter()
        .map(|source| {
            let encoding = reference.encode(*source, false)?;
            encoding
                .get_ids()
                .iter()
                .zip(encoding.get_offsets())
                .map(|(&id, &(start, end))| {
                    Ok(TokenSpan {
                        token: TokenId::new(i32::try_from(id)?)?,
                        start: u32::try_from(start)?,
                        end: u32::try_from(end)?,
                    })
                })
                .collect::<Result<Vec<_>, Box<dyn Error + Send + Sync>>>()
        })
        .collect::<Result<Vec<_>, Box<dyn Error + Send + Sync>>>()?;
    let cases = CORPUS
        .iter()
        .zip(&expected)
        .map(|(source, expected)| TokenizationOracleCase {
            source: source.as_bytes(),
            expected,
        })
        .collect::<Vec<_>>();
    Ok(qualify_tokenizer_oracle(
        ranked,
        &policy(special_tokens),
        &cases,
        &CancellationToken::default(),
    )?)
}

const fn policy(special_tokens: SourceSpecialTokenPolicy) -> TokenizationPolicy {
    TokenizationPolicy {
        boundary_tokens: BoundaryTokenPolicy::None,
        source_special_tokens: special_tokens,
        offsets: OffsetPolicy::Include,
        count_through: None,
    }
}
