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

use logit_loom_diffusion as contracts;
use logit_loom_diffusion::Digest;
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
        TensorDType [
            r#""f32""#,
            r#""f16""#,
            r#""bf16""#,
        ]
        TensorLayout [
            r#""dimension_zero_fastest""#,
        ]
        TensorSpec [
            r#"{"shape":[18446744073709551615],"dtype":"f32","layout":"dimension_zero_fastest","device":"b-2"}"#,
            r#"{"shape":[],"dtype":"f32","layout":"dimension_zero_fastest","device":"b-2"}"#,
        ]
        DiffusionSchedule [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[-2.5]}"#,
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[]}"#,
        ]
        DiffusionPlan [
            r#"{"components":{"a":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"conditioning":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","seed":18446744073709551615,"tensor":{"shape":[18446744073709551615],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"},"schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[1e-7]}}"#,
            r#"{"components":{"quote \" slash \\ end":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"conditioning":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","seed":18446744073709551615,"tensor":{"shape":[],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"},"schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[]}}"#,
        ]
        StepContext [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","step_index":4294967295,"sigma_from":0.33333334,"sigma_to":0.1,"tensor":{"shape":[18446744073709551615],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"}}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","step_index":4294967295,"sigma_from":0.1,"sigma_to":1.0,"tensor":{"shape":[],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"}}"#,
        ]
        InterventionSpec [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295}"#,
        ]
        PipelineSpec [
            r#"{"stages":[{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295}]}"#,
            r#"{"stages":[]}"#,
        ]
        InterventionFailure [
            r#"{"panicked":true,"message":"line\nfeed\ttab"}"#,
            r#"{"panicked":true,"message":"\u0001é😀/"}"#,
        ]
        StageReceipt [
            r#"{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295},"resets":4294967295,"invocations":4294967295,"elements_seen":18446744073709551615,"elements_changed":18446744073709551615,"failure":{"panicked":true,"message":"b-2"}}"#,
            r#"{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295},"resets":4294967295,"invocations":4294967295,"elements_seen":18446744073709551615,"elements_changed":18446744073709551615}"#,
        ]
        PipelineReceipt [
            r#"{"specification":{"stages":[{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295}]},"pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","begins":4294967295,"invocations":4294967295,"elements_copied":18446744073709551615,"elements_committed":18446744073709551615,"failed_stage":4294967295,"stages":[{"specification":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensor":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","max_invocations":4294967295},"resets":4294967295,"invocations":4294967295,"elements_seen":18446744073709551615,"elements_changed":18446744073709551615,"failure":{"panicked":true,"message":"quote \" slash \\ end"}}]}"#,
            r#"{"specification":{"stages":[]},"pipeline":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","begins":4294967295,"invocations":4294967295,"elements_copied":18446744073709551615,"elements_committed":18446744073709551615,"stages":[]}"#,
        ]
        DiffusionCheckpointReceipt [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","next_step":4294967295,"state":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","continuation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ImageOperation [
            r#""text-to-image""#,
            r#""image-to-image""#,
            r#""inpaint""#,
            r#""outpaint""#,
            r#""vae-encode""#,
            r#""vae-decode""#,
        ]
        ImageOutputFormat [
            r#""rgb8""#,
            r#""rgba8""#,
            r#""png""#,
            r#""tensor""#,
        ]
        ImageBufferRole [
            r#""positive-conditioning""#,
            r#""negative-conditioning""#,
            r#""source-image""#,
            r#""reference-image""#,
            r#""mask""#,
            r#""lora""#,
            r#""checkpoint""#,
            r#""tensor-snapshot""#,
        ]
        ImageBufferLayout [
            r#"{"kind":"opaque"}"#,
            r#"{"kind":"utf8"}"#,
            r#"{"kind":"rgb8","width":4294967295,"height":4294967295,"row_stride":18446744073709551615}"#,
            r#"{"kind":"rgba8","width":4294967295,"height":4294967295,"row_stride":18446744073709551615}"#,
            r#"{"kind":"gray8","width":4294967295,"height":4294967295,"row_stride":18446744073709551615}"#,
            r#"{"kind":"tensor","shape":[18446744073709551615],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"}"#,
            r#"{"kind":"tensor","shape":[],"dtype":"f32","layout":"dimension_zero_fastest","device":"a"}"#,
        ]
        ImageBufferBinding [
            r#"{"slot":65535,"role":"positive-conditioning","buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"\u0001é😀/"},"layout":{"kind":"opaque"}}"#,
            r#"{"slot":65535,"role":"positive-conditioning","buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"b-2"},"layout":{"kind":"opaque"}}"#,
        ]
        SeedSelection [
            r#"{"kind":"fixed","seed":18446744073709551615}"#,
            r#"{"kind":"worker-selected","policy":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        StepSelector [
            r#"{"kind":"all"}"#,
            r#"{"kind":"exact","steps":[4294967295]}"#,
            r#"{"kind":"exact","steps":[]}"#,
        ]
        ScalePoint [
            r#"{"step":4294967295,"scale_bits":4294967295}"#,
        ]
        ScaleSchedule [
            r#"{"points":[{"step":4294967295,"scale_bits":4294967295}]}"#,
            r#"{"points":[]}"#,
        ]
        LoraStackEntry [
            r#"{"input_slot":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}"#,
            r#"{"input_slot":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[]}}"#,
        ]
        TensorSelector [
            r#"{"kind":"scheduler-state"}"#,
            r#"{"kind":"conditioning","label":"a"}"#,
            r#"{"kind":"model-block","component":"quote \" slash \\ end","block":4294967295,"site":"\u0001é😀/"}"#,
            r#"{"kind":"conditioning","label":"\u0001é😀/"}"#,
            r#"{"kind":"model-block","component":"b-2","block":4294967295,"site":"quote \" slash \\ end"}"#,
        ]
        OperatorInvocation [
            r#"{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}"#,
            r#"{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[]}"#,
        ]
        ObservationKind [
            r#""digest""#,
            r#""statistics""#,
            r#""snapshot""#,
        ]
        ObservationRequest [
            r#"{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}"#,
        ]
        ImageExecutionPlan [
            r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[-2.5]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"slot":65535,"role":"positive-conditioning","buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"quote \" slash \\ end"},"layout":{"kind":"opaque"}}],"loras":[{"input_slot":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}]}"#,
            r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[]}"#,
        ]
        ImageTerminal [
            r#"{"kind":"completed"}"#,
            r#"{"kind":"cancelled-before-start"}"#,
            r#"{"kind":"cancelled-after-step","step":4294967295}"#,
        ]
        ImageExecutionReceipt [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"outputs":[{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"line\nfeed\ttab"}],"checkpoints":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"outputs":[],"checkpoints":[],"observations":[]}"#,
        ]
        ImageValueSource [
            r#"{"kind":"primary"}"#,
            r#"{"kind":"input","slot":65535}"#,
            r#"{"kind":"composite","stage":65535}"#,
        ]
        ImageCompositeOperation [
            r#"{"kind":"mask-blend","base":{"kind":"primary"},"overlay":{"kind":"primary"},"mask_slot":65535}"#,
        ]
        ImageCompositeStage [
            r#"{"stage":65535,"operation":{"kind":"mask-blend","base":{"kind":"primary"},"overlay":{"kind":"primary"},"mask_slot":65535}}"#,
        ]
        ImageCheckpointPlan [
            r#"{"restore_from":65535,"capture_after_step":4294967295}"#,
            "{}",
        ]
        ImageOutputSource [
            r#"{"kind":"image","source":{"kind":"primary"}}"#,
            r#"{"kind":"checkpoint"}"#,
        ]
        ImageOutputRoute [
            r#"{"source":{"kind":"image","source":{"kind":"primary"}},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"b-2"},"layout":{"kind":"opaque"}}"#,
            r#"{"source":{"kind":"image","source":{"kind":"primary"}},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"a"},"layout":{"kind":"opaque"}}"#,
        ]
        ImageCleanupPolicy [
            r#""retain-session""#,
            r#""clear-session""#,
        ]
        ImageExecutionPlanV2 [
            r#"{"primary":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[-2.5]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"slot":65535,"role":"positive-conditioning","buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"line\nfeed\ttab"},"layout":{"kind":"opaque"}}],"loras":[{"input_slot":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}]},"checkpoint":{"restore_from":65535,"capture_after_step":4294967295},"composites":[{"stage":65535,"operation":{"kind":"mask-blend","base":{"kind":"primary"},"overlay":{"kind":"primary"},"mask_slot":65535}}],"outputs":[{"source":{"kind":"image","source":{"kind":"primary"}},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"\u0001é😀/"},"layout":{"kind":"opaque"}}],"cleanup":"retain-session"}"#,
            r#"{"primary":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[]},"checkpoint":{},"composites":[],"outputs":[],"cleanup":"retain-session"}"#,
        ]
        ImageOutputReceiptV2 [
            r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}"#,
        ]
        ImageCompositeReceipt [
            r#"{"stage":65535,"base":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","overlay":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mask":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ImageCleanupDisposition [
            r#"{"kind":"retained"}"#,
            r#"{"kind":"confirmed","cleared_epoch":18446744073709551615}"#,
            r#"{"kind":"not-required"}"#,
        ]
        ImageExecutionReceiptV2 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"primary":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","checkpoints":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"composites":[{"stage":65535,"base":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","overlay":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mask":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"outputs":[{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"cleanup":{"kind":"retained"}}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"cleanup":{"kind":"retained"}}"#,
        ]
        ImageExecutionPlanV3 [
            r#"{"primary":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[16777216.0]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"slot":65535,"role":"positive-conditioning","buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"quote \" slash \\ end"},"layout":{"kind":"opaque"}}],"loras":[{"input_slot":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}]},"checkpoint":{"restore_from":65535,"capture_after_step":4294967295},"composites":[{"stage":65535,"operation":{"kind":"mask-blend","base":{"kind":"primary"},"overlay":{"kind":"primary"},"mask_slot":65535}}],"outputs":[{"source":{"kind":"image","source":{"kind":"primary"}},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"line\nfeed\ttab"},"layout":{"kind":"opaque"}}],"cleanup":"retain-session"}"#,
            r#"{"primary":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[]},"checkpoint":{},"composites":[],"outputs":[],"cleanup":"retain-session"}"#,
        ]
        ImageOutputReceiptV3 [
            r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}"#,
        ]
        ImageExecutionReceiptV3 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"primary":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","checkpoints":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"composites":[{"stage":65535,"base":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","overlay":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","mask":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"outputs":[{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"cleanup":{"kind":"retained"}}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","session_epoch":18446744073709551615,"completed_steps":4294967295,"terminal":{"kind":"completed"},"cleanup":{"kind":"retained"}}"#,
        ]
        FlowScheduleFamilyV1 [
            r#"{"discrete-flow-shift":{"shift_bits":4294967295}}"#,
            r#"{"flux2-empirical":{"image_seq_len":4294967295,"mu_bits":4294967295}}"#,
            r#""explicit""#,
        ]
        FlowMatchScheduleV1 [
            r#"{"family":{"discrete-flow-shift":{"shift_bits":4294967295}},"steps":4294967295,"sigma_bits":[4294967295]}"#,
            r#"{"family":{"discrete-flow-shift":{"shift_bits":4294967295}},"steps":4294967295,"sigma_bits":[]}"#,
        ]
        ImageOpaqueValueKindV1 [
            r#""conditioning""#,
            r#""lora-artifact""#,
            r#""checkpoint-state""#,
        ]
        ImagePngColorV1 [
            r#""rgb8""#,
            r#""rgba8""#,
        ]
        ImageProgramValueSpecV1 [
            r#"{"kind":"utf8","maximum_bytes":18446744073709551615}"#,
            r#"{"kind":"rgb8","width":4294967295,"height":4294967295}"#,
            r#"{"kind":"rgba8","width":4294967295,"height":4294967295}"#,
            r#"{"kind":"png","width":4294967295,"height":4294967295,"color":"rgb8","encoding":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","maximum_bytes":18446744073709551615}"#,
            r#"{"kind":"gray8","width":4294967295,"height":4294967295}"#,
            r#"{"kind":"tensor","tensor":{"shape":[18446744073709551615],"dtype":"f32","layout":"dimension_zero_fastest","device":"line\nfeed\ttab"},"representation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"checkpoint","compatibility":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","maximum_bytes":18446744073709551615}"#,
            r#"{"kind":"opaque","opaque_kind":"conditioning","compatibility":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","maximum_bytes":18446744073709551615}"#,
            r#"{"kind":"tensor","tensor":{"shape":[],"dtype":"f32","layout":"dimension_zero_fastest","device":"b-2"},"representation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ImageProgramValueV1 [
            r#"{"value":65535,"spec":{"kind":"utf8","maximum_bytes":18446744073709551615}}"#,
        ]
        ImageProgramInputV1 [
            r#"{"value":65535,"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"b-2"}}"#,
            r#"{"value":65535,"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"a"}}"#,
        ]
        ImageProgramInputBindingV1 [
            r#"{"role":"positive-conditioning","value":65535}"#,
        ]
        ImageProgramLoraV1 [
            r#"{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}"#,
            r#"{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[]}}"#,
        ]
        ImageProgramNativeOutputRoleV1 [
            r#"{"kind":"primary"}"#,
            r#"{"kind":"checkpoint-state"}"#,
            r#"{"kind":"observation","observation":65535}"#,
        ]
        ImageProgramNativeOutputV1 [
            r#"{"role":{"kind":"primary"},"value":65535}"#,
        ]
        ImageProgramNativeStageV1 [
            r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[-2.5]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"role":"positive-conditioning","value":65535}],"loras":[{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}],"checkpoint_restore_at_step":4294967295,"checkpoint_after_step":4294967295,"outputs":[{"role":{"kind":"primary"},"value":65535}]}"#,
            r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[],"checkpoint_restore_at_step":null,"checkpoint_after_step":null,"outputs":[]}"#,
        ]
        ImageProgramStageOperationV1 [
            r#"{"kind":"native","plan":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[0.33333334]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"role":"positive-conditioning","value":65535}],"loras":[{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}],"checkpoint_restore_at_step":4294967295,"checkpoint_after_step":4294967295,"outputs":[{"role":{"kind":"primary"},"value":65535}]}}"#,
            r#"{"kind":"mask-blend","base":65535,"overlay":65535,"mask":65535,"output":65535}"#,
            r#"{"kind":"restore-checkpoint","checkpoint":65535,"state":65535,"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"capture-checkpoint","state":65535,"checkpoint":65535,"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"kind":"native","plan":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[],"checkpoint_restore_at_step":null,"checkpoint_after_step":null,"outputs":[]}}"#,
        ]
        ImageProgramStageV1 [
            r#"{"stage":65535,"operation":{"kind":"native","plan":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[0.33333334]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"role":"positive-conditioning","value":65535}],"loras":[{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}],"checkpoint_restore_at_step":4294967295,"checkpoint_after_step":4294967295,"outputs":[{"role":{"kind":"primary"},"value":65535}]}}}"#,
            r#"{"stage":65535,"operation":{"kind":"native","plan":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[],"checkpoint_restore_at_step":null,"checkpoint_after_step":null,"outputs":[]}}}"#,
        ]
        ImageProgramOutputSourceV1 [
            r#"{"kind":"value","value":65535}"#,
            r#"{"kind":"program-receipt"}"#,
        ]
        ImageProgramOutputRouteV1 [
            r#"{"route":65535,"source":{"kind":"value","value":65535},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"quote \" slash \\ end"}}"#,
            r#"{"route":65535,"source":{"kind":"value","value":65535},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"line\nfeed\ttab"}}"#,
        ]
        ImageProgramReleaseV1 [
            r#"{"value":65535,"after_stage":65535}"#,
            r#"{"value":65535,"after_stage":null}"#,
        ]
        ImageProgramLivenessV1 [
            r#"{"peak_bytes":18446744073709551615,"releases":[{"value":65535,"after_stage":65535}]}"#,
            r#"{"peak_bytes":18446744073709551615,"releases":[]}"#,
        ]
        ImageProgramPlanV1 [
            r#"{"values":[{"value":65535,"spec":{"kind":"utf8","maximum_bytes":18446744073709551615}}],"inputs":[{"value":65535,"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"a"}}],"stages":[{"stage":65535,"operation":{"kind":"native","plan":{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","sigmas":[16777216.0]},"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[{"role":"positive-conditioning","value":65535}],"loras":[{"value":65535,"target":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","scales":{"points":[{"step":4294967295,"scale_bits":4294967295}]}}],"operators":[{"schema":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"controls":[255]}],"observations":[{"selector":{"kind":"scheduler-state"},"steps":{"kind":"all"},"kind":"digest"}],"checkpoint_restore_at_step":4294967295,"checkpoint_after_step":4294967295,"outputs":[{"role":{"kind":"primary"},"value":65535}]}}}],"outputs":[{"route":65535,"source":{"kind":"value","value":65535},"buffer":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","byte_length":18446744073709551615,"media_type":"a"}}],"cleanup":"retain-session"}"#,
            r#"{"values":[],"inputs":[],"stages":[],"outputs":[],"cleanup":"retain-session"}"#,
        ]
        ImageProgramValueReceiptV1 [
            r#"{"value":65535,"content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}"#,
        ]
        ImageProgramStageReceiptV1 [
            r#"{"stage":65535,"operation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","outputs":[{"value":65535,"content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}"#,
            r#"{"stage":65535,"operation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","outputs":[],"observations":[]}"#,
        ]
        ImageProgramOutputReceiptV1 [
            r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}"#,
            r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":null,"bytes_written":18446744073709551615}"#,
        ]
        ImageProgramTerminalV1 [
            r#"{"kind":"completed"}"#,
            r#"{"kind":"cancelled-before-start"}"#,
            r#"{"kind":"cancelled-after-stage","stage":65535}"#,
            r#"{"kind":"cancelled-after-step","stage":65535,"step":4294967295}"#,
            r#"{"kind":"failed-at-stage","stage":65535,"failure":"line\nfeed\ttab"}"#,
            r#"{"kind":"cleanup-uncertain","after_stage":65535,"failure":"a"}"#,
            r#"{"kind":"failed-at-stage","stage":65535,"failure":"\u0001é😀/"}"#,
            r#"{"kind":"cleanup-uncertain","after_stage":null,"failure":"a"}"#,
        ]
        ImageProgramCleanupDispositionV1 [
            r#"{"kind":"retained"}"#,
            r#"{"kind":"confirmed","cleared_epoch":18446744073709551615}"#,
            r#"{"kind":"not-required"}"#,
            r#"{"kind":"uncertain","failure":"line\nfeed\ttab"}"#,
            r#"{"kind":"uncertain","failure":"quote \" slash \\ end"}"#,
        ]
        ImageProgramReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"completed_stages":65535,"stages":[{"stage":65535,"operation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","outputs":[{"value":65535,"content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}],"observations":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}],"outputs":[{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}],"terminal":{"kind":"completed"},"cleanup":{"kind":"retained"}}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"completed_stages":65535,"stages":[],"outputs":[],"terminal":{"kind":"completed"},"cleanup":{"kind":"retained"}}"#,
        ]
        ImageProgramValuePlacementV1 [
            r#"{"kind":"host"}"#,
            r#"{"kind":"device","device":"\u0001é😀/"}"#,
            r#"{"kind":"mixed","devices":["a"]}"#,
            r#"{"kind":"device","device":"quote \" slash \\ end"}"#,
            r#"{"kind":"mixed","devices":[]}"#,
        ]
        ImageProgramValueMeasurementV1 [
            r#"{"value":65535,"placement":{"kind":"host"},"host_to_device_transfers":18446744073709551615,"host_to_device_bytes":18446744073709551615,"device_to_host_transfers":18446744073709551615,"device_to_host_bytes":18446744073709551615}"#,
        ]
        ImageProgramMeasurementsV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"stage_wall_time_ns":[18446744073709551615],"stage_native_time_ns":[18446744073709551615],"peak_arena_bytes":18446744073709551615,"values":[{"value":65535,"placement":{"kind":"host"},"host_to_device_transfers":18446744073709551615,"host_to_device_bytes":18446744073709551615,"device_to_host_transfers":18446744073709551615,"device_to_host_bytes":18446744073709551615}]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"stage_wall_time_ns":[],"stage_native_time_ns":[],"peak_arena_bytes":18446744073709551615,"values":[]}"#,
        ]
        KreaActivationElementTypeV1 [
            r#""f32""#,
        ]
        KreaActivationLayoutV1 [
            r#""feature_token_batch""#,
        ]
        KreaActivationBoundaryKindV1 [
            r#""pre_denoiser""#,
            r#""transition""#,
        ]
        KreaActivationSiteKindV1 [
            r#"{"kind":"conditioner_layer_output","layer":4294967295}"#,
            r#"{"kind":"conditioning_post_fusion"}"#,
            r#"{"kind":"conditioning_post_projection"}"#,
            r#"{"kind":"text_residual","block":4294967295}"#,
            r#"{"kind":"transformer_residual","block":4294967295}"#,
        ]
        KreaTokenDomainKindV1 [
            r#""text""#,
            r#""image""#,
            r#""reference""#,
        ]
        KreaTokenDomainV1 [
            r#"{"kind":"text","maximum_tokens":4294967295}"#,
        ]
        KreaCfgBranchV1 [
            r#""conditional""#,
            r#""unconditional""#,
        ]
        KreaActivationSiteV1 [
            r#"{"site":65535,"kind":{"kind":"conditioner_layer_output","layer":4294967295},"width":4294967295,"element_type":"f32","layout":"feature_token_batch","boundaries":["pre_denoiser"],"token_domains":[{"kind":"text","maximum_tokens":4294967295}],"branches":["conditional"]}"#,
            r#"{"site":65535,"kind":{"kind":"conditioner_layer_output","layer":4294967295},"width":4294967295,"element_type":"f32","layout":"feature_token_batch","boundaries":[],"token_domains":[],"branches":[]}"#,
        ]
        ActivationMechanicsAbsentV1 [
            r#"{"profile":"\u0001é😀/","model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"profile":"b-2","model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        KreaActivationTopologyV1 [
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","conditioner_layers":4294967295,"transformer_blocks":4294967295,"sites":[{"site":65535,"kind":{"kind":"conditioner_layer_output","layer":4294967295},"width":4294967295,"element_type":"f32","layout":"feature_token_batch","boundaries":["pre_denoiser"],"token_domains":[{"kind":"text","maximum_tokens":4294967295}],"branches":["conditional"]}]}"#,
            r#"{"model":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","conditioner_layers":4294967295,"transformer_blocks":4294967295,"sites":[]}"#,
        ]
        KreaTokenRangeV1 [
            r#"{"start":4294967295,"end":4294967295}"#,
        ]
        KreaTokenSelectionV1 [
            r#"{"kind":"all","domain":"text"}"#,
            r#"{"kind":"ranges","domain":"text","ranges":[{"start":4294967295,"end":4294967295}]}"#,
            r#"{"kind":"ranges","domain":"text","ranges":[]}"#,
        ]
        KreaActivationBoundaryV1 [
            r#"{"kind":"pre_denoiser"}"#,
            r#"{"kind":"transitions","steps":{"kind":"all"}}"#,
        ]
        KreaActivationCaptureRetentionV1 [
            r#""digest""#,
            r#""statistics""#,
            r#""device_snapshot""#,
        ]
        KreaActivationCaptureV1 [
            r#"{"capture":65535,"site":65535,"tokens":{"kind":"all","domain":"text"},"boundary":{"kind":"pre_denoiser"},"branch":"conditional","retention":"digest","maximum_elements":18446744073709551615,"maximum_host_bytes":18446744073709551615,"maximum_device_bytes":18446744073709551615}"#,
        ]
        KreaVectorRepresentationV1 [
            r#""f32_rows""#,
            r#""orthonormal_f32_rows""#,
        ]
        KreaActivationInputKindV1 [
            r#"{"kind":"donor","site":65535,"domain":"text","tokens":4294967295,"branch":"conditional","width":4294967295}"#,
            r#"{"kind":"vector_bank","site":65535,"width":4294967295,"rank":65535,"representation":"f32_rows"}"#,
        ]
        KreaActivationInputSourceV1 [
            r#"{"kind":"sealed","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}"#,
            r#"{"kind":"capture","capture":65535}"#,
        ]
        KreaActivationInputV1 [
            r#"{"input":65535,"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":{"kind":"donor","site":65535,"domain":"text","tokens":4294967295,"branch":"conditional","width":4294967295},"source":{"kind":"sealed","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}}"#,
        ]
        KreaActivationOperatorV1 [
            r#"{"kind":"donor_transplant","input":65535}"#,
            r#"{"kind":"scaled_vector_add","input":65535,"vector":65535}"#,
            r#"{"kind":"scaled_vector_subtract","input":65535,"vector":65535}"#,
            r#"{"kind":"orthogonal_projection_removal","input":65535}"#,
            r#"{"kind":"one_sided_projection_removal","input":65535}"#,
        ]
        KreaActivationOperationV1 [
            r#"{"operation":65535,"site":65535,"tokens":{"kind":"all","domain":"text"},"boundary":{"kind":"pre_denoiser"},"branch":"conditional","operator":{"kind":"donor_transplant","input":65535},"strength_bits":4294967295}"#,
        ]
        KreaActivationPlanV1 [
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","step_count":4294967295,"inputs":[{"input":65535,"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":{"kind":"donor","site":65535,"domain":"text","tokens":4294967295,"branch":"conditional","width":4294967295},"source":{"kind":"sealed","content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes":18446744073709551615}}],"captures":[{"capture":65535,"site":65535,"tokens":{"kind":"all","domain":"text"},"boundary":{"kind":"pre_denoiser"},"branch":"conditional","retention":"digest","maximum_elements":18446744073709551615,"maximum_host_bytes":18446744073709551615,"maximum_device_bytes":18446744073709551615}],"operations":[{"operation":65535,"site":65535,"tokens":{"kind":"all","domain":"text"},"boundary":{"kind":"pre_denoiser"},"branch":"conditional","operator":{"kind":"donor_transplant","input":65535},"strength_bits":4294967295}],"maximum_host_bytes":18446744073709551615,"maximum_device_bytes":18446744073709551615,"maximum_applications":18446744073709551615}"#,
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","step_count":4294967295,"inputs":[],"captures":[],"operations":[],"maximum_host_bytes":18446744073709551615,"maximum_device_bytes":18446744073709551615,"maximum_applications":18446744073709551615}"#,
        ]
        KreaActivationCaptureReceiptV1 [
            r#"{"capture":65535,"reached":18446744073709551615,"elements":18446744073709551615,"content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","statistics":{"minimum_bits":4294967295,"maximum_bits":4294967295,"mean_bits":4294967295,"l2_norm_bits":4294967295},"snapshot":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"capture":65535,"reached":18446744073709551615,"elements":18446744073709551615,"content":null,"statistics":null,"snapshot":null}"#,
        ]
        KreaActivationApplicationV1 [
            r#"{"operation":65535,"reached":18446744073709551615,"applied":18446744073709551615,"unchanged":18446744073709551615,"input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"operation":65535,"reached":18446744073709551615,"applied":18446744073709551615,"unchanged":18446744073709551615,"input":null,"output":null}"#,
        ]
        KreaActivationTerminalV1 [
            r#"{"kind":"completed"}"#,
            r#"{"kind":"cancelled","after_transition":4294967295}"#,
            r#"{"kind":"cancelled","after_transition":null}"#,
        ]
        KreaActivationCleanupDispositionV1 [
            r#""confirmed""#,
            r#""poisoned""#,
        ]
        KreaActivationReceiptV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"terminal":{"kind":"completed"},"captures":[{"capture":65535,"reached":18446744073709551615,"elements":18446744073709551615,"content":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","statistics":{"minimum_bits":4294967295,"maximum_bits":4294967295,"mean_bits":4294967295,"l2_norm_bits":4294967295},"snapshot":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"applications":[{"operation":65535,"reached":18446744073709551615,"applied":18446744073709551615,"unchanged":18446744073709551615,"input":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],"cleanup":"confirmed"}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","backend":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"terminal":{"kind":"completed"},"captures":[],"applications":[],"cleanup":"confirmed"}"#,
        ]
        KreaActivationInputMeasurementV1 [
            r#"{"input":65535,"device":"b-2","resident_bytes":18446744073709551615,"host_to_device_transfers":18446744073709551615,"host_to_device_bytes":18446744073709551615,"jobs":18446744073709551615}"#,
            r#"{"input":65535,"device":"a","resident_bytes":18446744073709551615,"host_to_device_transfers":18446744073709551615,"host_to_device_bytes":18446744073709551615,"jobs":18446744073709551615}"#,
        ]
        KreaActivationMeasurementsV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"peak_host_bytes":18446744073709551615,"peak_device_bytes":18446744073709551615,"inputs":[{"input":65535,"device":"line\nfeed\ttab","resident_bytes":18446744073709551615,"host_to_device_transfers":18446744073709551615,"host_to_device_bytes":18446744073709551615,"jobs":18446744073709551615}]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","runtime_epoch":18446744073709551615,"peak_host_bytes":18446744073709551615,"peak_device_bytes":18446744073709551615,"inputs":[]}"#,
        ]
        KreaDiscreteFlowScheduleV1 [
            r#"{"steps":4294967295,"flow_shift_bits":4294967295,"sigma_bits":[4294967295]}"#,
            r#"{"steps":4294967295,"flow_shift_bits":4294967295,"sigma_bits":[]}"#,
        ]
        ObserverReceipt [
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observed_steps":4294967295,"elements_seen":18446744073709551615,"stop_requested":true,"failure":{"panicked":true,"message":"quote \" slash \\ end"}}"#,
            r#"{"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","observed_steps":4294967295,"elements_seen":18446744073709551615,"stop_requested":true}"#,
        ]
        ProjectedComponentFormulaV1 [
            r#""left_projection""#,
            r#""right_projection""#,
        ]
        ProjectedComponentReductionV1 [
            r#""ordered_f64_to_f32""#,
        ]
        ProjectedComponentBasisV1 [
            r#"{"feature_width":4294967295,"rank":4294967295,"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ProjectedComponentPlanV1 [
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","basis":{"feature_width":4294967295,"rank":4294967295,"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"formula":"left_projection","reduction":"ordered_f64_to_f32","strength_bits":4294967295,"tensors":["a"],"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
            r#"{"topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","basis":{"feature_width":4294967295,"rank":4294967295,"data":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"formula":"left_projection","reduction":"ordered_f64_to_f32","strength_bits":4294967295,"tensors":[],"implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
        ]
        ProjectedComponentTensorReceiptV1 [
            r#"{"name":"line\nfeed\ttab","before":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","after":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rows":18446744073709551615,"columns":18446744073709551615}"#,
            r#"{"name":"\u0001é😀/","before":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","after":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rows":18446744073709551615,"columns":18446744073709551615}"#,
        ]
        ProjectedComponentManifestV1 [
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","basis":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","formula":"left_projection","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensors":[{"name":"\u0001é😀/","before":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","after":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","rows":18446744073709551615,"columns":18446744073709551615}]}"#,
            r#"{"plan":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","source":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","topology":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","basis":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","formula":"left_projection","implementation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","output":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","tensors":[]}"#,
        ]
    }
}

/// A reader accepts a document that leaves out an optional or defaulted field.
#[test]
#[rustfmt::skip]
fn an_absent_optional_field_reads_as_its_default() {
    assert_eq!(
        write("ImageExecutionPlan", &read::<contracts::ImageExecutionPlan>("ImageExecutionPlan", r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[]}"#)),
        r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[]}"#
    );
    assert_eq!(
        write("ImageProgramNativeStageV1", &read::<contracts::ImageProgramNativeStageV1>("ImageProgramNativeStageV1", r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[],"outputs":[]}"#)),
        r#"{"profile":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","load":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","operation":"text-to-image","width":4294967295,"height":4294967295,"output_format":"rgb8","seed":{"kind":"fixed","seed":18446744073709551615},"rng":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","placement":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","schedule":null,"guidance_scale_bits":4294967295,"strength_bits":4294967295,"inputs":[],"loras":[],"operators":[],"observations":[],"checkpoint_restore_at_step":null,"checkpoint_after_step":null,"outputs":[]}"#
    );
    assert_eq!(
        write("ImageProgramReleaseV1", &read::<contracts::ImageProgramReleaseV1>("ImageProgramReleaseV1", r#"{"value":65535}"#)),
        r#"{"value":65535,"after_stage":null}"#
    );
    assert_eq!(
        write("ImageProgramOutputReceiptV1", &read::<contracts::ImageProgramOutputReceiptV1>("ImageProgramOutputReceiptV1", r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","bytes_written":18446744073709551615}"#)),
        r#"{"route":65535,"allocation":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","content":null,"bytes_written":18446744073709551615}"#
    );
    assert_eq!(
        write("ImageProgramTerminalV1", &read::<contracts::ImageProgramTerminalV1>("ImageProgramTerminalV1", r#"{"kind":"cleanup-uncertain","failure":"a"}"#)),
        r#"{"kind":"cleanup-uncertain","after_stage":null,"failure":"a"}"#
    );
    assert_eq!(
        write("KreaActivationCaptureReceiptV1", &read::<contracts::KreaActivationCaptureReceiptV1>("KreaActivationCaptureReceiptV1", r#"{"capture":65535,"reached":18446744073709551615,"elements":18446744073709551615}"#)),
        r#"{"capture":65535,"reached":18446744073709551615,"elements":18446744073709551615,"content":null,"statistics":null,"snapshot":null}"#
    );
    assert_eq!(
        write("KreaActivationApplicationV1", &read::<contracts::KreaActivationApplicationV1>("KreaActivationApplicationV1", r#"{"operation":65535,"reached":18446744073709551615,"applied":18446744073709551615,"unchanged":18446744073709551615}"#)),
        r#"{"operation":65535,"reached":18446744073709551615,"applied":18446744073709551615,"unchanged":18446744073709551615,"input":null,"output":null}"#
    );
    assert_eq!(
        write("KreaActivationTerminalV1", &read::<contracts::KreaActivationTerminalV1>("KreaActivationTerminalV1", r#"{"kind":"cancelled"}"#)),
        r#"{"kind":"cancelled","after_transition":null}"#
    );
}
