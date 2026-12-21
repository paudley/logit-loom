//! Reads a Qwen byte-level BPE tokenizer from the vocabulary a GGUF file embeds.
//!
//! A GGUF file carries its tokenizer as metadata under `tokenizer.ggml.*`. This
//! module reads that metadata and never a tensor. It rebuilds the `tokenizer.json`
//! document of the Qwen2 pipeline from those keys and hands the document to
//! [`QwenRankedBpe::from_tokenizer_json`], so validation, merge ranking and
//! identity follow the single path the JSON tokenizer uses.
//!
//! The GGUF metadata states no normalizer. The Qwen2 reference pipeline applies
//! NFC, and this reader adopts it; the qualification corpus checks that choice
//! on non-NFC text.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::qwen::QWEN2_PATTERN;
use crate::{QwenRankedBpe, QwenTokenizerConfig, TokenizationError};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Versions 2 and 3 share the layout read here: 64-bit counts and
/// length-prefixed strings. Version 1 used 32-bit counts and is refused.
const SUPPORTED_VERSIONS: [u32; 2] = [2, 3];

const KEY_MODEL: &str = "tokenizer.ggml.model";
const KEY_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";

/// llama.cpp token type of a control token: a special token.
const TOKEN_TYPE_CONTROL: i32 = 3;
/// llama.cpp token type of a user-defined token: an added, non-special token.
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// Metadata value types of the GGUF specification.
const VALUE_STRING: u32 = 8;
const VALUE_ARRAY: u32 = 9;
const VALUE_INT32: u32 = 5;

/// Builds the Qwen tokenizer whose vocabulary the GGUF file at `path` embeds.
///
/// Only the metadata section is read; tensor data is never touched.
///
/// # Errors
///
/// Returns [`TokenizationError::Invalid`] when the file cannot be read, is not a
/// GGUF file of a supported version, ends inside a declared length, names a
/// tokenizer model or pre-tokenizer other than byte-level BPE with the Qwen2
/// regex, lacks a required `tokenizer.ggml.*` key, or repeats a token. Every
/// message names the key or the value at fault. The Qwen constructor's own
/// errors pass through unchanged.
pub fn qwen_tokenizer_from_gguf(
    config: QwenTokenizerConfig,
    path: &Path,
) -> Result<QwenRankedBpe, TokenizationError> {
    let source = path.display().to_string();
    let file = File::open(path)
        .map_err(|error| TokenizationError::Invalid(format!("cannot open GGUF {source}: {error}")))?;
    let length = file
        .metadata()
        .map_err(|error| TokenizationError::Invalid(format!("cannot stat GGUF {source}: {error}")))?
        .len();
    let document = qwen_tokenizer_document(BufReader::new(file), length, &source)?;
    QwenRankedBpe::from_tokenizer_json(config, &document)
}

/// Rebuilds the Qwen2 `tokenizer.json` document from the GGUF metadata that
/// `reader` yields, reading `length` bytes in all.
pub(crate) fn qwen_tokenizer_document<R: Read>(
    reader: R,
    length: u64,
    source: &str,
) -> Result<Vec<u8>, TokenizationError> {
    let mut cursor = Cursor {
        reader,
        position: 0,
        length,
        source,
    };
    let tokenizer = cursor.tokenizer_metadata()?;
    tokenizer.into_document()
}

/// The tokenizer keys read from one GGUF file.
#[derive(Default)]
struct TokenizerMetadata {
    model: Option<String>,
    pre: Option<String>,
    tokens: Option<Vec<String>>,
    token_types: Option<Vec<i32>>,
    merges: Option<Vec<String>>,
}

impl TokenizerMetadata {
    fn into_document(self) -> Result<Vec<u8>, TokenizationError> {
        let model = self.model.ok_or_else(|| missing(KEY_MODEL))?;
        if model != "gpt2" {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {KEY_MODEL} is {model:?}; the Qwen reader accepts only \"gpt2\" byte-level BPE"
            )));
        }
        let pre = self.pre.ok_or_else(|| missing(KEY_PRE))?;
        if pre != "qwen2" {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {KEY_PRE} is {pre:?}; the Qwen reader accepts only \"qwen2\""
            )));
        }
        let tokens = self.tokens.ok_or_else(|| missing(KEY_TOKENS))?;
        let token_types = self.token_types.ok_or_else(|| missing(KEY_TOKEN_TYPE))?;
        if token_types.len() != tokens.len() {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {KEY_TOKEN_TYPE} holds {} entries for {} tokens",
                token_types.len(),
                tokens.len()
            )));
        }
        let merges = self.merges.ok_or_else(|| missing(KEY_MERGES))?;

        let mut vocabulary = Map::with_capacity(tokens.len());
        let mut added_tokens = Vec::new();
        for (id, (token, token_type)) in tokens.iter().zip(&token_types).enumerate() {
            if vocabulary
                .insert(token.clone(), Value::from(id))
                .is_some()
            {
                return Err(TokenizationError::Invalid(format!(
                    "GGUF {KEY_TOKENS} repeats a token at id {id}"
                )));
            }
            let special = match *token_type {
                TOKEN_TYPE_CONTROL => true,
                TOKEN_TYPE_USER_DEFINED => false,
                _ => continue,
            };
            added_tokens.push(json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": special,
            }));
        }
        let mut seen_merges = HashSet::with_capacity(merges.len());
        for merge in &merges {
            if !seen_merges.insert(merge.as_str()) {
                return Err(TokenizationError::Invalid(format!(
                    "GGUF {KEY_MERGES} repeats the merge {merge:?}"
                )));
            }
        }

        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": QWEN2_PATTERN},
                        "behavior": "Isolated",
                        "invert": false,
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false,
                    },
                ],
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocabulary,
                "merges": merges,
            },
        });
        serde_json::to_vec(&document).map_err(|error| {
            TokenizationError::Invalid(format!("cannot encode the GGUF tokenizer document: {error}"))
        })
    }
}

/// Byte width of a fixed-size metadata value type, or `None` for a
/// length-prefixed type.
fn fixed_size(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn missing(key: &str) -> TokenizationError {
    TokenizationError::Invalid(format!("GGUF file has no {key} metadata"))
}

/// A bounds-checked reader over the GGUF metadata section.
struct Cursor<'a, R> {
    reader: R,
    position: u64,
    length: u64,
    source: &'a str,
}

impl<R: Read> Cursor<'_, R> {
    /// Refuses a declared length that runs past the end of the file, before any
    /// allocation or read is sized from it.
    fn ensure(&self, bytes: u64, what: &str) -> Result<(), TokenizationError> {
        let end = self.position.checked_add(bytes);
        if end.is_none_or(|end| end > self.length) {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {} ends inside {what}: it needs {bytes} bytes at offset {}, file is {} bytes",
                self.source, self.position, self.length
            )));
        }
        Ok(())
    }

    fn read_exact(&mut self, buffer: &mut [u8], what: &str) -> Result<(), TokenizationError> {
        let bytes = u64::try_from(buffer.len()).unwrap_or(u64::MAX);
        self.ensure(bytes, what)?;
        self.reader.read_exact(buffer).map_err(|error| {
            TokenizationError::Invalid(format!("cannot read GGUF {}: {error}", self.source))
        })?;
        self.position += bytes;
        Ok(())
    }

    fn skip(&mut self, bytes: u64, what: &str) -> Result<(), TokenizationError> {
        self.ensure(bytes, what)?;
        let copied = io::copy(&mut (&mut self.reader).take(bytes), &mut io::sink()).map_err(
            |error| TokenizationError::Invalid(format!("cannot read GGUF {}: {error}", self.source)),
        )?;
        if copied != bytes {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {} ends inside {what}",
                self.source
            )));
        }
        self.position += bytes;
        Ok(())
    }

    fn u32(&mut self, what: &str) -> Result<u32, TokenizationError> {
        let mut buffer = [0; 4];
        self.read_exact(&mut buffer, what)?;
        Ok(u32::from_le_bytes(buffer))
    }

    fn u64(&mut self, what: &str) -> Result<u64, TokenizationError> {
        let mut buffer = [0; 8];
        self.read_exact(&mut buffer, what)?;
        Ok(u64::from_le_bytes(buffer))
    }

    fn string(&mut self, what: &str) -> Result<String, TokenizationError> {
        let length = self.u64(what)?;
        self.ensure(length, what)?;
        let length = usize::try_from(length).map_err(|_| {
            TokenizationError::Invalid(format!("GGUF {} holds a string longer than memory", self.source))
        })?;
        let mut buffer = vec![0; length];
        self.read_exact(&mut buffer, what)?;
        String::from_utf8(buffer).map_err(|error| {
            TokenizationError::Invalid(format!("GGUF {what} is not UTF-8: {error}"))
        })
    }

    fn tokenizer_metadata(&mut self) -> Result<TokenizerMetadata, TokenizationError> {
        let mut magic = [0; 4];
        self.read_exact(&mut magic, "the magic number")?;
        if magic != GGUF_MAGIC {
            return Err(TokenizationError::Invalid(format!(
                "{} is not a GGUF file (magic {magic:?})",
                self.source
            )));
        }
        let version = self.u32("the version")?;
        if !SUPPORTED_VERSIONS.contains(&version) {
            return Err(TokenizationError::Invalid(format!(
                "GGUF {} has version {version}; the reader accepts {SUPPORTED_VERSIONS:?}",
                self.source
            )));
        }
        let _tensor_count = self.u64("the tensor count")?;
        let metadata_count = self.u64("the metadata count")?;

        let mut metadata = TokenizerMetadata::default();
        for _ in 0..metadata_count {
            let key = self.string("a metadata key")?;
            let kind = self.u32("a metadata value type")?;
            let wanted = matches!(
                key.as_str(),
                KEY_MODEL | KEY_PRE | KEY_TOKENS | KEY_TOKEN_TYPE | KEY_MERGES
            );
            let value = self.value(kind, wanted, &key)?;
            match (key.as_str(), value) {
                (KEY_MODEL, MetadataValue::Text(text)) => metadata.model = Some(text),
                (KEY_PRE, MetadataValue::Text(text)) => metadata.pre = Some(text),
                (KEY_TOKENS, MetadataValue::Texts(texts)) => metadata.tokens = Some(texts),
                (KEY_TOKEN_TYPE, MetadataValue::Ints(ints)) => metadata.token_types = Some(ints),
                (KEY_MERGES, MetadataValue::Texts(texts)) => metadata.merges = Some(texts),
                (KEY_MODEL | KEY_PRE | KEY_TOKENS | KEY_TOKEN_TYPE | KEY_MERGES, _) => {
                    return Err(TokenizationError::Invalid(format!(
                        "GGUF {key} has a value type this reader does not accept"
                    )));
                }
                _ => {}
            }
        }
        Ok(metadata)
    }

    /// Reads one metadata value of `kind`. A wanted value is kept; any other is
    /// read past and discarded, so a file with many unrelated keys still reads.
    fn value(&mut self, kind: u32, keep: bool, key: &str) -> Result<MetadataValue, TokenizationError> {
        let what = format!("the value of {key}");
        match kind {
            0 | 1 | 7 => self.skip(1, &what).map(|()| MetadataValue::Other),
            2 | 3 => self.skip(2, &what).map(|()| MetadataValue::Other),
            4..=6 => self.skip(4, &what).map(|()| MetadataValue::Other),
            10..=12 => self.skip(8, &what).map(|()| MetadataValue::Other),
            VALUE_STRING => {
                if keep {
                    self.string(&what).map(MetadataValue::Text)
                } else {
                    let length = self.u64(&what)?;
                    self.skip(length, &what).map(|()| MetadataValue::Other)
                }
            }
            VALUE_ARRAY => self.array(keep, key),
            other => Err(TokenizationError::Invalid(format!(
                "GGUF {key} has unknown value type {other}"
            ))),
        }
    }

    fn array(&mut self, keep: bool, key: &str) -> Result<MetadataValue, TokenizationError> {
        let what = format!("the array {key}");
        let element = self.u32(&what)?;
        let count = self.u64(&what)?;
        match element {
            VALUE_STRING if keep => {
                let mut texts = Vec::new();
                for _ in 0..count {
                    texts.push(self.string(&what)?);
                }
                Ok(MetadataValue::Texts(texts))
            }
            VALUE_INT32 if keep => {
                let mut ints = Vec::new();
                for _ in 0..count {
                    let raw = self.u32(&what)?;
                    ints.push(i32::from_le_bytes(raw.to_le_bytes()));
                }
                Ok(MetadataValue::Ints(ints))
            }
            _ => {
                if let Some(size) = fixed_size(element) {
                    let total = count.checked_mul(size).ok_or_else(|| {
                        TokenizationError::Invalid(format!(
                            "GGUF {what} declares more bytes than a file can hold"
                        ))
                    })?;
                    self.skip(total, &what)?;
                } else {
                    for _ in 0..count {
                        self.value(element, false, key)?;
                    }
                }
                Ok(MetadataValue::Other)
            }
        }
    }
}

/// A metadata value this reader keeps, or discards.
enum MetadataValue {
    Text(String),
    Texts(Vec<String>),
    Ints(Vec<i32>),
    Other,
}


#[cfg(test)]
mod tests {
    use logit_loom_core::Digest;
    use tokenizers::Tokenizer;

    use super::*;
    use crate::operator::ExactTokenizer;
    use crate::{
        BoundaryTokenPolicy, BpeBoundaryTokens, CancellationToken, OffsetPolicy,
        SourceSpecialTokenPolicy, TokenSpan, TokenizationPolicy,
    };

    fn push_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(out: &mut Vec<u8>, value: &str) {
        push_u64(out, u64::try_from(value.len()).unwrap());
        out.extend_from_slice(value.as_bytes());
    }

    fn kv_string(key: &str, value: &str) -> Vec<u8> {
        let mut out = Vec::new();
        push_string(&mut out, key);
        push_u32(&mut out, VALUE_STRING);
        push_string(&mut out, value);
        out
    }

    fn kv_strings(key: &str, values: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        push_string(&mut out, key);
        push_u32(&mut out, VALUE_ARRAY);
        push_u32(&mut out, VALUE_STRING);
        push_u64(&mut out, u64::try_from(values.len()).unwrap());
        for value in values {
            push_string(&mut out, value);
        }
        out
    }

    fn kv_i32s(key: &str, values: &[i32]) -> Vec<u8> {
        let mut out = Vec::new();
        push_string(&mut out, key);
        push_u32(&mut out, VALUE_ARRAY);
        push_u32(&mut out, VALUE_INT32);
        push_u64(&mut out, u64::try_from(values.len()).unwrap());
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// A GGUF file whose metadata holds `entries` and no tensors.
    fn gguf(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        push_u32(&mut out, 3);
        push_u64(&mut out, 0);
        push_u64(&mut out, u64::try_from(entries.len()).unwrap());
        for entry in entries {
            out.extend_from_slice(entry);
        }
        out
    }

    /// Byte-level BPE vocabulary: `h e` merges to `he`, `l l` to `ll`, and
    /// `<|im_start|>` is a control token.
    fn fixture(model: &str, pre: &str, tokens: &[&str], types: &[i32]) -> Vec<u8> {
        gguf(&[
            kv_string(KEY_MODEL, model),
            kv_string(KEY_PRE, pre),
            kv_strings(KEY_TOKENS, tokens),
            kv_i32s(KEY_TOKEN_TYPE, types),
            kv_strings(KEY_MERGES, &["h e", "l l"]),
        ])
    }

    /// Multi-character and special tokens only: the single bytes are already in
    /// the byte-level alphabet, and a repeated token is refused.
    const TOKENS: [&str; 3] = ["he", "ll", "<|im_start|>"];
    const TYPES: [i32; 3] = [1, 1, 3];

    /// The GPT-2 byte-level alphabet: each byte maps to one character. Printable
    /// bytes map to themselves and the rest to U+0100 and above, in byte order.
    fn byte_level_alphabet() -> Vec<String> {
        let printable = |byte: u32| matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let mut next = 256;
        (0..256_u32)
            .map(|byte| {
                let code = if printable(byte) {
                    byte
                } else {
                    next += 1;
                    next - 1
                };
                char::from_u32(code)
                    .expect("byte-level code points are valid scalar values")
                    .to_string()
            })
            .collect()
    }

    fn policy() -> TokenizationPolicy {
        TokenizationPolicy {
            boundary_tokens: BoundaryTokenPolicy::None,
            source_special_tokens: SourceSpecialTokenPolicy::RecognizeConfigured,
            offsets: OffsetPolicy::Include,
            count_through: None,
        }
    }

    fn config() -> QwenTokenizerConfig {
        QwenTokenizerConfig {
            model: Digest::of_bytes("model", b"gguf-fixture"),
            boundaries: BpeBoundaryTokens::default(),
        }
    }

    /// The GGUF-built adapter must produce the spans the reference library
    /// produces for the document it was built from.
    #[test]
    fn embedded_vocabulary_encodes_as_the_reference_pipeline_of_its_document() {
        // A byte-level vocabulary holds every one of the 256 byte roots; the
        // adapter looks each input character up among them, so the fixture must too.
        let mut tokens = byte_level_alphabet();
        let mut types = vec![1; 256];
        tokens.extend(TOKENS.iter().map(|token| (*token).to_owned()));
        types.extend(TYPES);
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let bytes = fixture("gpt2", "qwen2", &token_refs, &types);
        let document = qwen_tokenizer_document(bytes.as_slice(), bytes.len() as u64, "fixture")
            .expect("the fixture is a valid Qwen2 GGUF");
        let adapter = QwenRankedBpe::from_tokenizer_json(config(), &document)
            .expect("the rebuilt document is accepted by the Qwen constructor");
        let reference = Tokenizer::from_bytes(&document).expect("the document is valid JSON");
        for source in ["hello he!", "<|im_start|>ll hh", "café\r\n"] {
            let mut actual: Vec<TokenSpan> = Vec::new();
            adapter
                .tokenize_into(source.as_bytes(), &policy(), &mut actual, &CancellationToken::default())
                .expect("the fixture text tokenizes");
            let encoding = reference.encode(source, false).expect("the reference encodes");
            let expected: Vec<(u32, u32, u32)> = encoding
                .get_ids()
                .iter()
                .zip(encoding.get_offsets())
                .map(|(&id, &(start, end))| (id, u32::try_from(start).unwrap(), u32::try_from(end).unwrap()))
                .collect();
            let observed: Vec<(u32, u32, u32)> = actual
                .iter()
                .map(|span| (span.token.get().try_into().unwrap(), span.start, span.end))
                .collect();
            assert_eq!(observed, expected, "source {source:?}");
        }
    }

    /// A model or pre-tokenizer the reader does not implement is refused, and
    /// the error names the value, so an operator sees what to change.
    #[test]
    fn unsupported_model_and_pretokenizer_fail_closed_naming_the_value() {
        let unigram = fixture("unigram", "qwen2", &TOKENS, &TYPES);
        let error = qwen_tokenizer_document(unigram.as_slice(), unigram.len() as u64, "f")
            .expect_err("only gpt2 is accepted");
        assert!(error.to_string().contains("unigram"), "{error}");

        let llama = fixture("gpt2", "llama-bpe", &TOKENS, &TYPES);
        let error = qwen_tokenizer_document(llama.as_slice(), llama.len() as u64, "f")
            .expect_err("only the qwen2 pre-tokenizer is accepted");
        assert!(error.to_string().contains("llama-bpe"), "{error}");
    }

    /// A required key that is absent is refused by name.
    #[test]
    fn a_missing_tokenizer_key_is_named() {
        let bytes = gguf(&[kv_string(KEY_MODEL, "gpt2"), kv_string(KEY_PRE, "qwen2")]);
        let error = qwen_tokenizer_document(bytes.as_slice(), bytes.len() as u64, "f")
            .expect_err("the vocabulary is required");
        assert!(error.to_string().contains(KEY_TOKENS), "{error}");
    }

    /// A declared string length that runs past the end of the file is refused
    /// before any read is sized from it.
    #[test]
    fn a_declared_length_past_the_end_of_the_file_is_refused() {
        let mut bytes = b"GGUF".to_vec();
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, u64::MAX);
        let error = qwen_tokenizer_document(bytes.as_slice(), bytes.len() as u64, "f")
            .expect_err("the key length exceeds the file");
        assert!(error.to_string().contains("ends inside"), "{error}");
    }

    /// Only a GGUF file of a supported version is read.
    #[test]
    fn a_file_that_is_not_a_supported_gguf_is_refused() {
        let bytes = b"NOPE\x03\x00\x00\x00".to_vec();
        let error = qwen_tokenizer_document(bytes.as_slice(), bytes.len() as u64, "f")
            .expect_err("the magic number is wrong");
        assert!(error.to_string().contains("not a GGUF file"), "{error}");
    }

    /// Two tokens with the same text would collapse into one vocabulary entry,
    /// so the reader refuses the file.
    #[test]
    fn a_repeated_token_is_refused() {
        let bytes = fixture("gpt2", "qwen2", &["a", "a"], &[1, 1]);
        let error = qwen_tokenizer_document(bytes.as_slice(), bytes.len() as u64, "f")
            .expect_err("the token repeats");
        assert!(error.to_string().contains("repeats a token"), "{error}");
    }
}
