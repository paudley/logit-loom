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

use logit_loom_core as contracts;
use logit_loom_core::Digest;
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
        TextSpeculativeMechanismV1 [
            r#""mtp""#,
            r#""eagle3""#,
        ]
        TextModelTopologyV1 [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","architecture_implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","layers":4294967295,"embedding_width":4294967295,"experts":4294967295,"experts_used":4294967295,"nextn_layers":4294967295,"supported_speculation":["mtp"]}"#,
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","architecture_implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","layers":4294967295,"embedding_width":4294967295,"nextn_layers":4294967295,"supported_speculation":[]}"#,
        ]
        TextTensorElementTypeV1 [
            r#""f32""#,
            r#""i32""#,
        ]
        TextTensorSiteFamilyV1 [
            r#""layer_output""#,
            r#""router_logits""#,
            r#""router_probabilities""#,
            r#""selected_experts""#,
            r#""named""#,
        ]
        TextTensorSiteV1 [
            r#"{"kind":"layer_output","layer":4294967295}"#,
            r#"{"kind":"router_logits","layer":4294967295,"selector":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"router_probabilities","layer":4294967295,"selector":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"selected_experts","layer":4294967295,"selector":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"named","name":"b-2","selector":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","element_type":"f32","row_elements":4294967295}"#,
        ]
        CausalPositionRangeV1 [
            r#"{"start":18446744073709551615,"end":18446744073709551615}"#,
        ]
        ActivationCapturePositionsV1 [
            r#"{"kind":"last_prefill_token"}"#,
            r#"{"kind":"inclusive_ranges","ranges":[{"start":18446744073709551615,"end":18446744073709551615}]}"#,
            r#"{"kind":"inclusive_ranges","ranges":[]}"#,
        ]
        ActivationCaptureRetentionV1 [
            r#""digest""#,
            r#""statistics""#,
            r#""snapshot""#,
        ]
        ActivationCapturePlanV1 [
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sites":[{"kind":"layer_output","layer":4294967295}],"positions":{"kind":"last_prefill_token"},"retention":"digest","maximum_elements":18446744073709551615,"maximum_retained_bytes":18446744073709551615}"#,
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sites":[],"positions":{"kind":"last_prefill_token"},"retention":"digest","maximum_elements":18446744073709551615,"maximum_retained_bytes":18446744073709551615}"#,
        ]
        ActivationTelemetryDispositionV1 [
            r#""provisional""#,
            r#""admitted""#,
            r#""rejected""#,
        ]
        ActivationStatisticsV1 [
            r#"{"minimum_bits":4294967295,"maximum_bits":4294967295,"mean_bits":4294967295,"l2_norm_bits":4294967295}"#,
        ]
        ActivationCapturedDataV1 [
            r#"{"kind":"digest","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","elements":4294967295}"#,
            r#"{"kind":"statistics","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","elements":4294967295,"statistics":{"minimum_bits":4294967295,"maximum_bits":4294967295,"mean_bits":4294967295,"l2_norm_bits":4294967295}}"#,
            r#"{"kind":"f32_snapshot","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","values":[0.33333334]}"#,
            r#"{"kind":"i32_snapshot","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","values":[-7]}"#,
            r#"{"kind":"f32_snapshot","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","values":[]}"#,
            r#"{"kind":"i32_snapshot","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","values":[]}"#,
        ]
        ActivationCaptureRecordV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","site":{"kind":"layer_output","layer":4294967295},"position":18446744073709551615,"disposition":"provisional","retained":{"kind":"digest","data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","elements":4294967295}}"#,
        ]
        ActivationCaptureReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","records":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"elements":18446744073709551615,"retained_bytes":18446744073709551615}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","records":[],"elements":18446744073709551615,"retained_bytes":18446744073709551615}"#,
        ]
        ActivationVectorNormalizationV1 [
            r#""none""#,
            r#""unit_l2""#,
        ]
        ActivationVectorOperationV1 [
            r#"{"kind":"mean","count":4294967295}"#,
            r#"{"kind":"difference_of_means","left_count":4294967295,"right_count":4294967295}"#,
        ]
        ActivationVectorProvenanceV1 [
            r#"{"accumulator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":{"kind":"mean","count":4294967295},"ordered_inputs":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}"#,
            r#"{"accumulator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":{"kind":"mean","count":4294967295},"ordered_inputs":[]}"#,
        ]
        ActivationVectorRowV1 [
            r#"{"layer":4294967295,"values":[3.4028235e+38]}"#,
            r#"{"layer":4294967295,"values":[]}"#,
            r#"{"layer":0,"values":[0.0,-0.0,1e-45,9.999999e-7,0.00001,0.0001,123456790000.0,1000000000000.0,9999999000000.0,1e+13,1.5e+16]}"#,
        ]
        ActivationVectorBankV1 [
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","site_family":"layer_output","row_elements":4294967295,"normalization":"none","rows":[{"layer":4294967295,"values":[0.33333334]}],"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","provenance":{"accumulator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":{"kind":"mean","count":4294967295},"ordered_inputs":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}}"#,
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","site_family":"layer_output","row_elements":4294967295,"normalization":"none","rows":[],"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","provenance":{"accumulator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":{"kind":"mean","count":4294967295},"ordered_inputs":[]}}"#,
        ]
        ActivationPhaseV1 [
            r#""prefill""#,
            r#""generation""#,
            r#""verification""#,
            r#""draft""#,
        ]
        ActivationPositionScopeV1 [
            r#"{"kind":"all"}"#,
            r#"{"kind":"inclusive_ranges","ranges":[{"start":18446744073709551615,"end":18446744073709551615}]}"#,
            r#"{"kind":"inclusive_ranges","ranges":[]}"#,
        ]
        ActivationOperatorV1 [
            r#""scaled_add""#,
            r#""scaled_projection_removal""#,
        ]
        ActivationOperationV1 [
            r#"{"sites":[{"kind":"layer_output","layer":4294967295}],"phase":"prefill","positions":{"kind":"all"},"vector_bank":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operator":"scaled_add","scale_bits":4294967295}"#,
            r#"{"sites":[],"phase":"prefill","positions":{"kind":"all"},"vector_bank":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operator":"scaled_add","scale_bits":4294967295}"#,
        ]
        ActivationProgramV1 [
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operations":[{"sites":[{"kind":"layer_output","layer":4294967295}],"phase":"prefill","positions":{"kind":"all"},"vector_bank":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operator":"scaled_add","scale_bits":4294967295}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}"#,
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operations":[],"observations":[]}"#,
        ]
        ActivationInvocationRowV1 [
            r#"{"batch_index":4294967295,"operations":[4294967295],"sequence_ids":[4294967295],"position":18446744073709551615,"disposition":"provisional"}"#,
            r#"{"batch_index":4294967295,"operations":[],"sequence_ids":[],"position":18446744073709551615,"disposition":"provisional"}"#,
        ]
        ActivationInvocationReceiptV1 [
            r#"{"site":{"kind":"layer_output","layer":4294967295},"phase":"prefill","rows":[{"batch_index":4294967295,"operations":[4294967295],"sequence_ids":[4294967295],"position":18446744073709551615,"disposition":"provisional"}],"elements":4294967295,"input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"site":{"kind":"layer_output","layer":4294967295},"phase":"prefill","rows":[],"elements":4294967295,"input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ActivationProgramReceiptV1 [
            r#"{"program":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","invocations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"elements_copied":18446744073709551615,"write_backs":18446744073709551615}"#,
            r#"{"program":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","invocations":[],"elements_copied":18446744073709551615,"write_backs":18446744073709551615}"#,
        ]
        ActivationVectorSampleV1 [
            r#"{"source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rows":[{"layer":4294967295,"values":[1e-7]}]}"#,
            r#"{"source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rows":[]}"#,
        ]
        AudioPrefillPlanV1 [
            r#"{"projector":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","projector_sample_rate_hz":4294967295,"maximum_frames":4294967295}"#,
        ]
        AudioPrefillReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","audio":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","frames":4294967295,"admitted_tokens":4294967295,"initial_position":18446744073709551615,"final_position":18446744073709551615,"prefill_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","audio":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","frames":4294967295,"admitted_tokens":4294967295,"initial_position":18446744073709551615,"final_position":18446744073709551615}"#,
        ]
        GenerationFinish [
            r#"{"kind":"end_of_generation","token":42}"#,
            r#"{"kind":"token_limit"}"#,
            r#"{"kind":"stop_sequence","index":4294967295}"#,
            r#"{"kind":"observer_stop"}"#,
        ]
        GenerationReceipt [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"transform_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_receipts":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"observer_receipts":[]}"#,
        ]
        ControlFlow [
            r#""continue""#,
            r#""stop""#,
        ]
        ObserverReceipt [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"requested_tokens":4294967295,"polls":4294967295,"observed_tokens":4294967295,"observed_bytes":18446744073709551615,"final_position":18446744073709551615,"stop_requested":true,"failure":{"phase":"reset","panicked":true,"message":"\u0001é😀/"}}"#,
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"requested_tokens":4294967295,"polls":4294967295,"observed_tokens":4294967295,"observed_bytes":18446744073709551615,"final_position":18446744073709551615,"stop_requested":true}"#,
        ]
        PrefillProgress [
            r#"{"initial_position":18446744073709551615,"requested_tokens":18446744073709551615,"admitted_tokens":18446744073709551615,"admitted_chunks":4294967295,"position":18446744073709551615}"#,
        ]
        PrefillFinish [
            r#""in_progress""#,
            r#""complete""#,
            r#""stopped""#,
        ]
        PrefillReceipt [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","progress":{"initial_position":18446744073709551615,"requested_tokens":18446744073709551615,"admitted_tokens":18446744073709551615,"admitted_chunks":4294967295,"position":18446744073709551615},"finish":"in_progress","polls":4294967295,"chunks":4294967295,"failure":{"phase":"reset","panicked":true,"message":"quote \" slash \\ end"}}"#,
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","progress":{"initial_position":18446744073709551615,"requested_tokens":18446744073709551615,"admitted_tokens":18446744073709551615,"admitted_chunks":4294967295,"position":18446744073709551615},"finish":"in_progress","polls":4294967295,"chunks":4294967295}"#,
        ]
        RepetitionSampler [
            r#"{"last_n":-7,"repeat_penalty":0.33333334,"frequency_penalty":0.1,"presence_penalty":1.0}"#,
            r#"{"last_n":-7,"repeat_penalty":0.1,"frequency_penalty":1.0,"presence_penalty":-2.5}"#,
        ]
        DrySampler [
            r#"{"multiplier":0.1,"base":1.0,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["quote \" slash \\ end"]}"#,
            r#"{"multiplier":1.0,"base":-2.5,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":[]}"#,
        ]
        MirostatVersion [
            r#""v1""#,
            r#""v2""#,
        ]
        MirostatSampler [
            r#"{"version":"v1","tau":3.4028235e+38,"eta":0.33333334,"m":-7}"#,
            r#"{"version":"v1","tau":0.33333334,"eta":0.1,"m":-7}"#,
        ]
        SamplingPlan [
            r#"{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":-2.5,"min_p":1e-7,"typical_p":16777216.0,"repetition":{"last_n":-7,"repeat_penalty":1.0,"frequency_penalty":-2.5,"presence_penalty":1e-7},"dry":{"multiplier":0.33333334,"base":0.1,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["quote \" slash \\ end"]},"mirostat":{"version":"v1","tau":1.0,"eta":-2.5,"m":-7}}"#,
            r#"{"seed":4294967295,"temperature":1.0,"top_k":-7,"top_p":1e-7,"min_p":16777216.0,"typical_p":3.4028235e+38}"#,
        ]
        LogitBias [
            r#"{"token":42,"bias":-2.5}"#,
            r#"{"token":42,"bias":1e-7}"#,
        ]
        Grammar [
            r#"{"source":"quote \" slash \\ end","root":"line\nfeed\ttab"}"#,
            r#"{"source":"line\nfeed\ttab","root":"\u0001é😀/"}"#,
        ]
        GrammarActivationV2 [
            r#"{"kind":"eager"}"#,
            r#"{"kind":"lazy","trigger_patterns":["b-2"],"trigger_tokens":[42]}"#,
            r#"{"kind":"lazy","trigger_patterns":[],"trigger_tokens":[]}"#,
        ]
        GrammarPlanV2 [
            r#"{"grammar":{"source":"line\nfeed\ttab","root":"\u0001é😀/"},"activation":{"kind":"eager"}}"#,
            r#"{"grammar":{"source":"\u0001é😀/","root":"b-2"},"activation":{"kind":"eager"}}"#,
        ]
        GenerationPlan [
            r#"{"sampling":{"seed":4294967295,"temperature":3.4028235e+38,"top_k":-7,"top_p":0.1,"min_p":1.0,"typical_p":-2.5,"repetition":{"last_n":-7,"repeat_penalty":0.33333334,"frequency_penalty":0.1,"presence_penalty":1.0},"dry":{"multiplier":16777216.0,"base":3.4028235e+38,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["\u0001é😀/"]},"mirostat":{"version":"v1","tau":0.33333334,"eta":0.1,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":0.33333334}],"grammar":{"source":"line\nfeed\ttab","root":"\u0001é😀/"},"stops":[[255]]}"#,
            r#"{"sampling":{"seed":4294967295,"temperature":0.33333334,"top_k":-7,"top_p":1.0,"min_p":-2.5,"typical_p":1e-7},"max_tokens":4294967295,"biases":[],"stops":[]}"#,
        ]
        GenerationPlanV2 [
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":1.0,"top_k":-7,"top_p":1e-7,"min_p":16777216.0,"typical_p":3.4028235e+38,"repetition":{"last_n":-7,"repeat_penalty":-2.5,"frequency_penalty":1e-7,"presence_penalty":16777216.0},"dry":{"multiplier":0.1,"base":1.0,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["quote \" slash \\ end"]},"mirostat":{"version":"v1","tau":-2.5,"eta":1e-7,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":-2.5}],"grammar":{"source":"a","root":"quote \" slash \\ end"},"stops":[[255]]},"grammar":{"grammar":{"source":"\u0001é😀/","root":"b-2"},"activation":{"kind":"eager"}}}"#,
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":-2.5,"top_k":-7,"top_p":16777216.0,"min_p":3.4028235e+38,"typical_p":0.33333334},"max_tokens":4294967295,"biases":[],"stops":[]}}"#,
        ]
        SpeculationActivationPolicyV1 [
            r#"{"kind":"none"}"#,
            r#"{"kind":"target_only","target_program":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"separate_draft_program","target_program":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_program":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        SpeculationPlanV1 [
            r#"{"target_model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mechanism":"mtp","sequences":4294967295,"maximum_draft_tokens":4294967295,"minimum_draft_tokens":4294967295,"probability_floor_bits":4294967295,"activation":{"kind":"none"}}"#,
        ]
        SpeculationTelemetryResolutionV1 [
            r#"{"provisional":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","disposition":"provisional","resolved":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        SpeculationBoundaryReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary":18446744073709551615,"proposal":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","proposed":4294967295,"accepted":4294967295,"rejected":4294967295,"telemetry":[{"provisional":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","disposition":"provisional","resolved":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary":18446744073709551615,"proposal":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","proposed":4294967295,"accepted":4294967295,"rejected":4294967295,"telemetry":[]}"#,
        ]
        SpeculationReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundaries":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"proposed":18446744073709551615,"accepted":18446744073709551615,"rejected":18446744073709551615}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundaries":[],"proposed":18446744073709551615,"accepted":18446744073709551615,"rejected":18446744073709551615}"#,
        ]
        SpeculativeCheckpointReceiptV1 [
            r#"{"mechanics":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","speculation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation_state_bytes":18446744073709551615,"target_sampler_lineage":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","admitted_history":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","position":18446744073709551615,"completed_boundaries":18446744073709551615,"target_activation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_activation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","parent":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"mechanics":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","speculation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation_state_bytes":18446744073709551615,"target_sampler_lineage":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","admitted_history":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","position":18446744073709551615,"completed_boundaries":18446744073709551615}"#,
        ]
        CheckpointReceipt [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state_bytes":18446744073709551615,"token_history":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","position":18446744073709551615}"#,
        ]
        LoraSpec [
            r#"{"artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scale":0.33333334}"#,
            r#"{"artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scale":0.1}"#,
        ]
        ControlVectorSpec [
            r#"{"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","embedding_width":4294967295,"layer_start":-7,"layer_end":-7}"#,
        ]
        SteeringKind [
            r#""lora""#,
            r#""control_vector""#,
        ]
        SteeringAction [
            r#""applied""#,
            r#""cleared""#,
        ]
        SteeringReceipt [
            r#"{"kind":"lora","resource":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","action":"applied","position":18446744073709551615}"#,
        ]
        StructuredMechanicIdentityV1 [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ByteFeedbackSpecV1 [
            r#"{"mechanic":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"mode":{"kind":"full_vocabulary"},"max_steps":4294967295,"max_output_bytes":4294967295}"#,
        ]
        StructuredProjectionPlanV1 [
            r#"{"scope":"b-2","target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","compiler":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"validator":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"feedback":{"mechanic":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"mode":{"kind":"full_vocabulary"},"max_steps":4294967295,"max_output_bytes":4294967295},"generation":{"generation":{"sampling":{"seed":4294967295,"temperature":1.0,"top_k":-7,"top_p":1e-7,"min_p":16777216.0,"typical_p":3.4028235e+38,"repetition":{"last_n":-7,"repeat_penalty":-2.5,"frequency_penalty":1e-7,"presence_penalty":16777216.0},"dry":{"multiplier":0.1,"base":1.0,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["\u0001é😀/"]},"mirostat":{"version":"v1","tau":-2.5,"eta":1e-7,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":-2.5}],"grammar":{"source":"line\nfeed\ttab","root":"\u0001é😀/"},"stops":[[255]]},"grammar":{"grammar":{"source":"a","root":"quote \" slash \\ end"},"activation":{"kind":"eager"}}},"transform_pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_set":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","maximum_attempts":4294967295}"#,
            r#"{"scope":"a","target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","compiler":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"validator":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"feedback":{"mechanic":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","configuration":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"mode":{"kind":"full_vocabulary"},"max_steps":4294967295,"max_output_bytes":4294967295},"generation":{"generation":{"sampling":{"seed":4294967295,"temperature":-2.5,"top_k":-7,"top_p":16777216.0,"min_p":3.4028235e+38,"typical_p":0.33333334},"max_tokens":4294967295,"biases":[],"stops":[]}},"maximum_attempts":4294967295}"#,
        ]
        StructuredCompilationReceiptV1 [
            r#"{"constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","compiler":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","grammar":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ByteFeedbackStepReceiptV1 [
            r#"{"step":4294967295,"accepted_tokens":4294967295,"output_bytes":4294967295,"output_prefix":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","candidate_tokens":4294967295,"eligible_candidates":4294967295,"allowed_candidates":4294967295,"rejected_candidates":4294967295,"allowed_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rejected_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ByteFeedbackReceiptV1 [
            r#"{"feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_token_count":18446744073709551615,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output_bytes":4294967295,"accepted_tokens":4294967295,"steps":[{"step":4294967295,"accepted_tokens":4294967295,"output_bytes":4294967295,"output_prefix":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","candidate_tokens":4294967295,"eligible_candidates":4294967295,"allowed_candidates":4294967295,"rejected_candidates":4294967295,"allowed_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rejected_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","complete":true}"#,
            r#"{"feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_token_count":18446744073709551615,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output_bytes":4294967295,"accepted_tokens":4294967295,"steps":[],"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","complete":true}"#,
        ]
        StructuredValidationStatusV1 [
            r#""conforms""#,
            r#""rejected""#,
        ]
        StructuredValidationReceiptV1 [
            r#"{"validator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","canonical_artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","validation_report":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","status":"conforms","violations":4294967295,"diagnostics":4294967295}"#,
            r#"{"validator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","status":"conforms","violations":4294967295,"diagnostics":4294967295}"#,
        ]
        StructuredAttemptDispositionV1 [
            r#""cancelled""#,
            r#""rejected""#,
            r#""selected""#,
        ]
        StructuredAttemptReceiptV1 [
            r#"{"attempt":4294967295,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation":{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"transform_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_receipts":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]},"feedback":{"feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_token_count":18446744073709551615,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output_bytes":4294967295,"accepted_tokens":4294967295,"steps":[{"step":4294967295,"accepted_tokens":4294967295,"output_bytes":4294967295,"output_prefix":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","candidate_tokens":4294967295,"eligible_candidates":4294967295,"allowed_candidates":4294967295,"rejected_candidates":4294967295,"allowed_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rejected_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","complete":true},"validation":{"validator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","canonical_artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","validation_report":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","status":"conforms","violations":4294967295,"diagnostics":4294967295},"disposition":"cancelled","boundary_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","terminal_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"attempt":4294967295,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation":{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"observer_receipts":[]},"feedback":{"feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_token_count":18446744073709551615,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output_bytes":4294967295,"accepted_tokens":4294967295,"steps":[],"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","complete":true},"disposition":"cancelled","boundary_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","terminal_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        StructuredProjectionReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","compilation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","attempts":[{"attempt":4294967295,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation":{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"transform_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_receipts":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]},"feedback":{"feedback":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tokenizer":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_token_count":18446744073709551615,"output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output_bytes":4294967295,"accepted_tokens":4294967295,"steps":[{"step":4294967295,"accepted_tokens":4294967295,"output_bytes":4294967295,"output_prefix":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","candidate_tokens":4294967295,"eligible_candidates":4294967295,"allowed_candidates":4294967295,"rejected_candidates":4294967295,"allowed_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rejected_tokens":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","complete":true},"validation":{"validator":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","constraints":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","canonical_artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","validation_report":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","status":"conforms","violations":4294967295,"diagnostics":4294967295},"disposition":"cancelled","boundary_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","terminal_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"selected_attempt":4294967295,"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","compilation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","attempts":[],"selected_attempt":4294967295,"final_state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        TextMechanicsPlanV1 [
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":-2.5,"min_p":1e-7,"typical_p":16777216.0,"repetition":{"last_n":-7,"repeat_penalty":1.0,"frequency_penalty":-2.5,"presence_penalty":1e-7},"dry":{"multiplier":0.33333334,"base":0.1,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["line\nfeed\ttab"]},"mirostat":{"version":"v1","tau":1.0,"eta":-2.5,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":1.0}],"grammar":{"source":"quote \" slash \\ end","root":"line\nfeed\ttab"},"stops":[[255]]},"controlled_prefill_tokens":4294967295,"transform_pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_set":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","loras":[{"artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scale":1e-7}],"control_vector":{"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","embedding_width":4294967295,"layer_start":-7,"layer_end":-7},"branch_checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","maximum_speculative_tokens":4294967295}"#,
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":1.0,"top_k":-7,"top_p":1e-7,"min_p":16777216.0,"typical_p":3.4028235e+38},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"loras":[],"maximum_speculative_tokens":4294967295}"#,
        ]
        TextMechanicsReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","prefill_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","branch_checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","accepted_speculative_tokens":4294967295}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","accepted_speculative_tokens":4294967295}"#,
        ]
        TextMechanicsPlanV2 [
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":16777216.0,"top_k":-7,"top_p":0.33333334,"min_p":0.1,"typical_p":1.0,"repetition":{"last_n":-7,"repeat_penalty":3.4028235e+38,"frequency_penalty":0.33333334,"presence_penalty":0.1},"dry":{"multiplier":1e-7,"base":16777216.0,"allowed_length":-7,"penalty_last_n":-7,"sequence_breakers":["quote \" slash \\ end"]},"mirostat":{"version":"v1","tau":3.4028235e+38,"eta":0.33333334,"m":-7}},"max_tokens":4294967295,"biases":[{"token":42,"bias":3.4028235e+38}],"grammar":{"source":"a","root":"quote \" slash \\ end"},"stops":[[255]]},"controlled_prefill_tokens":4294967295,"transform_pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observer_set":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","loras":[{"artifact":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scale":0.1}],"control_vector":{"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","embedding_width":4294967295,"layer_start":-7,"layer_end":-7},"target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target_activation":{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operations":[{"sites":[{"kind":"layer_output","layer":4294967295}],"phase":"prefill","positions":{"kind":"all"},"vector_bank":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operator":"scaled_add","scale_bits":4294967295}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]},"activation_captures":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"speculation":{"target_model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mechanism":"mtp","sequences":4294967295,"maximum_draft_tokens":4294967295,"minimum_draft_tokens":4294967295,"probability_floor_bits":4294967295,"activation":{"kind":"none"}},"branch_checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"generation":{"sampling":{"seed":4294967295,"temperature":3.4028235e+38,"top_k":-7,"top_p":0.1,"min_p":1.0,"typical_p":-2.5},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"loras":[],"target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","activation_captures":[]}"#,
        ]
        TextMechanicsCleanupReceiptV2 [
            r#"{"loras_removed":4294967295,"control_vector_removed":true,"target_activation_released":true,"draft_activation_released":true,"speculation_quiescent":true}"#,
        ]
        TextMechanicsCheckpointReceiptV2 [
            r#"{"mechanics":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","stop_tail":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","stop_tail_bytes":4294967295,"sampler_lineage":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","position":18446744073709551615,"parent":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"mechanics":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","stop_tail":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","stop_tail_bytes":4294967295,"sampler_lineage":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","position":18446744073709551615}"#,
        ]
        TextMechanicsReceiptV2 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","prefill_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","generation_receipt":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","activation_captures":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"target_activation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","draft_activation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","speculation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","branch_checkpoint":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","cleanup":{"loras_removed":4294967295,"control_vector_removed":true,"target_activation_released":true,"draft_activation_released":true,"speculation_quiescent":true}}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","activation_captures":[],"cleanup":{"loras_removed":4294967295,"control_vector_removed":true,"target_activation_released":true,"draft_activation_released":true,"speculation_quiescent":true}}"#,
        ]
        CandidateMode [
            r#"{"kind":"full_vocabulary"}"#,
            r#"{"kind":"sparse","limit":4294967295}"#,
        ]
        TransformSpec [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295}"#,
        ]
        PipelineSpec [
            r#"{"stages":[{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295}]}"#,
            r#"{"stages":[]}"#,
        ]
        CallbackPhase [
            r#""reset""#,
            r#""apply""#,
            r#""accept""#,
            r#""poll""#,
            r#""observe""#,
            r#""prefill""#,
        ]
        CallbackFailure [
            r#"{"phase":"reset","panicked":true,"message":"a"}"#,
            r#"{"phase":"reset","panicked":true,"message":"quote \" slash \\ end"}"#,
        ]
        StageReceipt [
            r#"{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295},"resets":4294967295,"invocations":4294967295,"candidates_seen":18446744073709551615,"logits_changed":18446744073709551615,"accepted_tokens":4294967295,"failure":{"phase":"reset","panicked":true,"message":"b-2"}}"#,
            r#"{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295},"resets":4294967295,"invocations":4294967295,"candidates_seen":18446744073709551615,"logits_changed":18446744073709551615,"accepted_tokens":4294967295}"#,
        ]
        PipelineReceipt [
            r#"{"specification":{"stages":[{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295}]},"pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","begins":4294967295,"invocations":4294967295,"candidates_copied":18446744073709551615,"candidates_committed":18446744073709551615,"failed_stage":4294967295,"stages":[{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mode":{"kind":"full_vocabulary"},"max_steps":4294967295},"resets":4294967295,"invocations":4294967295,"candidates_seen":18446744073709551615,"logits_changed":18446744073709551615,"accepted_tokens":4294967295,"failure":{"phase":"reset","panicked":true,"message":"line\nfeed\ttab"}}]}"#,
            r#"{"specification":{"stages":[]},"pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","begins":4294967295,"invocations":4294967295,"candidates_copied":18446744073709551615,"candidates_committed":18446744073709551615,"stages":[]}"#,
        ]
    }
}

/// A reader accepts a document that leaves out an optional or defaulted field.
#[test]
#[rustfmt::skip]
fn an_absent_optional_field_reads_as_its_default() {
    assert_eq!(
        write("TextModelTopologyV1", &read::<contracts::TextModelTopologyV1>("TextModelTopologyV1", r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","architecture_implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","layers":4294967295,"embedding_width":4294967295,"nextn_layers":4294967295}"#)),
        r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","architecture_implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","layers":4294967295,"embedding_width":4294967295,"nextn_layers":4294967295,"supported_speculation":[]}"#
    );
    assert_eq!(
        write("ActivationProgramV1", &read::<contracts::ActivationProgramV1>("ActivationProgramV1", r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operations":[]}"#)),
        r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operations":[],"observations":[]}"#
    );
    assert_eq!(
        write("GenerationReceipt", &read::<contracts::GenerationReceipt>("GenerationReceipt", r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42}}"#)),
        r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","initial_position":18446744073709551615,"admitted_tokens":4294967295,"admitted_bytes":18446744073709551615,"final_position":18446744073709551615,"finish":{"kind":"end_of_generation","token":42},"observer_receipts":[]}"#
    );
    assert_eq!(
        write("GenerationPlan", &read::<contracts::GenerationPlan>("GenerationPlan", r#"{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295}"#)),
        r#"{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295,"biases":[],"stops":[]}"#
    );
    assert_eq!(
        write("SpeculationBoundaryReceiptV1", &read::<contracts::SpeculationBoundaryReceiptV1>("SpeculationBoundaryReceiptV1", r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary":18446744073709551615,"proposal":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","proposed":4294967295,"accepted":4294967295,"rejected":4294967295}"#)),
        r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","boundary":18446744073709551615,"proposal":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","proposed":4294967295,"accepted":4294967295,"rejected":4294967295,"telemetry":[]}"#
    );
    assert_eq!(
        write("TextMechanicsPlanV1", &read::<contracts::TextMechanicsPlanV1>("TextMechanicsPlanV1", r#"{"generation":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"maximum_speculative_tokens":4294967295}"#)),
        r#"{"generation":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"loras":[],"maximum_speculative_tokens":4294967295}"#
    );
    assert_eq!(
        write("TextMechanicsPlanV2", &read::<contracts::TextMechanicsPlanV2>("TextMechanicsPlanV2", r#"{"generation":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#)),
        r#"{"generation":{"sampling":{"seed":4294967295,"temperature":0.1,"top_k":-7,"top_p":0.1,"min_p":0.1,"typical_p":0.1},"max_tokens":4294967295,"biases":[],"stops":[]},"controlled_prefill_tokens":4294967295,"loras":[],"target_topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","activation_captures":[]}"#
    );
    assert_eq!(
        write("TextMechanicsReceiptV2", &read::<contracts::TextMechanicsReceiptV2>("TextMechanicsReceiptV2", r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","cleanup":{"loras_removed":4294967295,"control_vector_removed":true,"target_activation_released":true,"draft_activation_released":true,"speculation_quiescent":true}}"#)),
        r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","activation_captures":[],"cleanup":{"loras_removed":4294967295,"control_vector_removed":true,"target_activation_released":true,"draft_activation_released":true,"speculation_quiescent":true}}"#
    );
}
