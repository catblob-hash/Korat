//! What the engine is asked for pictures and videos, command by command: graphs of every family, with every node and option that has a way of its own, against an engine that writes down what
//! it gets (testdata/pictures/engine.py) and model folders of headers alone. The record (testdata/pictures/record.txt) has each command's text, with the hash of what is in the files it names,
//! what the job told of itself and what came of it. A change here is a change of somebody's picture.
//!
//! `KORAT_RECORD=FILE`: the record is written there and compared with nothing. `KORAT_TEST_DATA=FOLDER`: with the tokenizers that are there in place of small ones (another record, to be compared
//! with one made the same way). `KORAT_RECORD_ALL=1`: every option of every node besides, one at a time. `KORAT_RECORD_ONLY=a|b`: the cases with one of these in their name.

use crate::state::App;
use base64::Engine as _;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

mod cases;

const ENGINE: &str = include_str!("../testdata/pictures/engine.py");

// ------------------------------------------------------------------ model files

/// (folder, name, metadata, tensors: name -> [type, shape])
fn files() -> Vec<(&'static str, &'static str, Value, Value)> {
    let w = |s: &[u64]| json!(["BF16", s]);
    let one = |l: &[(&str, &[u64])]| Value::Object(l.iter().map(|(k, s)| ((*k).to_owned(), w(s))).collect());
    let none = || json!({});
    let vl = |wide: u64, pre: &str| {
        let v = if pre.starts_with("model.") { "model.visual" } else { "visual" };
        json!({format!("{pre}embed_tokens.weight"): w(&[151936, wide]), format!("{pre}layers.0.self_attn.q_proj.weight"): w(&[wide, wide]), format!("{pre}layers.0.self_attn.q_norm.weight"): w(&[128]),
            format!("{v}.deepstack_merger_list.0.norm.weight"): w(&[4096]), format!("{v}.patch_embed.proj.weight"): w(&[1024, 3, 2, 16, 16]), format!("{v}.blocks.0.attn.qkv.weight"): w(&[3072, 1024]), "lm_head.weight": w(&[151936, wide])})
    };
    let qwen35 = |wide: u64, last: bool| {
        let mut t = json!({"model.language_model.embed_tokens.weight": w(&[248320, wide]), "model.language_model.layers.0.linear_attn.A_log": w(&[wide]), "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": w(&[wide, wide]),
            "model.language_model.layers.31.self_attn.q_norm.weight": w(&[128]), "model.language_model.layers.31.self_attn.q_proj.weight": w(&[wide, wide]), "model.visual.patch_embed.proj.weight": w(&[1024, 3, 2, 16, 16]), "lm_head.weight": w(&[248320, wide])});
        if last {
            t["model.language_model.layers.31.mlp.down_proj.weight"] = w(&[wide, 4 * wide]);
        }
        t
    };
    let qwen3 = |wide: u64| one(&[("model.embed_tokens.weight", &[151936, wide]), ("model.layers.0.self_attn.q_proj.weight", &[wide, wide]), ("model.layers.0.self_attn.q_norm.weight", &[128])]);
    let lora = |k: &str, down: &[u64]| {
        json!({format!("{k}.lora_A.weight"): w(down), format!("{k}.lora_B.weight"): w(&[*down.last().unwrap(), down[0]])})
    };
    let (qwen_l, krea_l, anima_l) = (lora("transformer_blocks.0.attn.to_q", &[16, 4096]), lora("transformer.blocks.0.attn.wq", &[16, 6144]), lora("diffusion_model.blocks.0.mlp.layer1", &[16, 2048]));
    let (ideo_l, moss_l, z_l) = (lora("diffusion_model.layers.0.attention.qkv", &[16, 4608]), lora("model.layers.0.self_attn_proj_x.proj", &[16, 3072]), lora("diffusion_model.layers.0.attention.to_q", &[16, 3840]));
    let h3_l = lora("diffusion_model.blocks.0.attn.qkv_proj", &[16, 5376]);
    let wan_l = lora("diffusion_model.blocks.0.cross_attn.q", &[16, 5120]);
    let wan_l = { let mut l = wan_l; l["diffusion_model.blocks.0.ffn.0.lora_A.weight"] = w(&[16, 5120]); l };
    let zit = json!({"cap_embedder.1.weight": w(&[3840, 2560]), "x_embedder.weight": w(&[3840, 64]), "x_pad_token": w(&[1, 3840]), "context_refiner.0.attention_norm1.weight": w(&[3840]), "layers.0.adaLN_modulation.0.weight": w(&[3840, 256]), "layers.29.attention.to_q.weight": w(&[3840, 3840])});
    let qwen = one(&[("img_in.weight", &[4096, 64]), ("txt_in.text_norm.weight", &[4096]), ("transformer_blocks.0.attn.to_q.weight", &[4096, 4096]), ("transformer_blocks.47.attn.to_q.weight", &[4096, 4096])]);
    let krea = one(&[("txtfusion.projector.weight", &[12, 1]), ("blocks.0.attn.wq.weight", &[6144, 6144]), ("blocks.27.attn.wq.weight", &[6144, 6144])]);
    let anima = |more: bool| {
        let mut t = one(&[("net.llm_adapter.embed.weight", &[32128, 1024]), ("net.x_embedder.proj.1.weight", &[2048, 68]), ("net.blocks.0.mlp.layer1.weight", &[8192, 2048]), ("net.blocks.27.mlp.layer1.weight", &[8192, 2048])]);
        if more {
            t["net.anima_v2_connector.quality_anchor.layer_mix_logits"] = w(&[4]);
        }
        t
    };
    let h3 = |video: bool| {
        let mut t = one(&[("video_patch_proj.weight", &[5376, 96]), ("condition_proj.weight", &[5376, 5120]), ("blocks.0.attn.qkv_proj.weight", &[16128, 5376]), ("blocks.47.attn.qkv_proj.weight", &[16128, 5376])]);
        if video {
            t["audio_patch_proj.weight"] = w(&[5376, 32]);
        }
        t
    };
    let steppe = |from: &str, to: &str| json!({"steppe.format": "1", "steppe.latent_space": to, "steppe.source_latent_space": from});
    let lt = |more: Value| {
        let mut t = json!({"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": w(&[16, 4096]), "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": w(&[4096, 16]), "diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.lora_A.weight": w(&[16, 4096])});
        t.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
        t
    };
    let sam = one(&[("detector.backbone.vision_backbone.trunk.pos_embed", &[1, 577, 1024]), ("detector.backbone.vision_backbone.interactive_convs.0.conv_1x1.weight", &[256, 1024, 1, 1])]);
    let clip = one(&[("vision_model.embeddings.class_embedding", &[1280]), ("vision_model.encoder.layers.31.self_attn.q_proj.weight", &[1280, 1280])]);
    vec![
        ("diffusion_models", "qwen_image_2.1_turbo_int8_convrot.safetensors", none(), qwen.clone()),
        ("diffusion_models", "qwen_image_2.1_bf16.safetensors", none(), qwen),
        ("diffusion_models", "moss_image_base_bf16.safetensors", none(), one(&[("shared_block_modulation.weight", &[18432, 3072]), ("layers.0.self_attn.q_proj.weight", &[3072, 3072]), ("layers.41.self_attn.q_proj.weight", &[3072, 3072])])),
        ("diffusion_models", "krea2_turbo_bf16.safetensors", none(), krea.clone()),
        ("diffusion_models", "krea2_raw_bf16.safetensors", none(), krea),
        ("diffusion_models", "anima_base_bf16.safetensors", none(), anima(false)),
        ("diffusion_models", "anima_turbo_bf16.safetensors", none(), anima(false)),
        ("diffusion_models", "anima_3.8b_bf16.safetensors", none(), anima(true)),
        ("diffusion_models", "ideogram_4.6_int8.safetensors", none(), one(&[("llm_cond_norm.weight", &[53248]), ("embed_image_indicator.weight", &[2, 4608]), ("layers.0.attention.qkv.weight", &[13824, 4608]), ("layers.33.attention.qkv.weight", &[13824, 4608])])),
        ("diffusion_models", "z_image_turbo_bf16.safetensors", none(), zit.clone()),
        ("diffusion_models", "z_image_bf16.safetensors", none(), zit),
        ("diffusion_models", "minimax_h3_image_bf16.safetensors", none(), h3(false)),
        ("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", none(), h3(true)),
        ("diffusion_models", "minimax_h3_ref2va_int8.safetensors", none(), h3(true)),
        ("diffusion_models", "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors", none(), one(&[("xattn_bias_table", &[1, 24]), ("time_embed_table", &[9, 1024])])),
        ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors", none(), vl(4096, "model.language_model.")),
        ("text_encoders", "qwen3vl_4b_bf16.safetensors", none(), vl(2560, "model.language_model.")),
        ("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", none(), vl(5120, "model.language_model.")),
        ("text_encoders", "qwen35_9b_bf16.safetensors", none(), qwen35(4096, true)),
        ("text_encoders", "qwen35_4b.safetensors", none(), qwen35(2560, false)),
        ("text_encoders", "qwen3_0.6b_bf16.safetensors", none(), qwen3(1024)),
        ("text_encoders", "qwen3_4b_bf16.safetensors", none(), qwen3(2560)),
        ("text_encoders", "umt5_xxl_int8_convrot.safetensors", none(), one(&[("shared.weight", &[256384, 4096]), ("encoder.block.0.layer.1.DenseReluDense.wi_0.weight", &[10240, 4096]), ("encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight", &[32, 64])])),
        ("vae", "qwen_image_2.1_vae_bf16.safetensors", none(), one(&[("encoder.downsamples.0.downsamples.0.residual.0.gamma", &[96, 1, 1, 1]), ("encoder.conv1.weight", &[96, 3, 3, 3, 3]), ("conv2.weight", &[64, 64, 1, 1, 1])])),
        ("vae", "flux2-vae.safetensors", none(), one(&[("bn.running_mean", &[128]), ("encoder.conv_in.weight", &[128, 3, 3, 3]), ("decoder.conv_in.weight", &[512, 32, 3, 3])])),
        ("vae", "ae.safetensors", none(), one(&[("encoder.conv_in.weight", &[128, 3, 3, 3]), ("decoder.conv_in.weight", &[512, 16, 3, 3])])),
        ("vae", "qwen_image_vae.safetensors", none(), one(&[("decoder.upsamples.0.residual.0.gamma", &[384, 1, 1, 1]), ("encoder.conv1.weight", &[96, 3, 3, 3, 3])])),
        ("vae", "qwen_image_layered_vae.safetensors", none(), one(&[("decoder.upsamples.0.residual.0.gamma", &[384, 1, 1, 1]), ("encoder.conv1.weight", &[96, 4, 3, 3, 3])])),
        ("vae", "wan_2.1_vae.safetensors", none(), one(&[("decoder.upsamples.0.residual.0.gamma", &[384, 1, 1, 1]), ("encoder.conv1.weight", &[96, 3, 3, 3, 3])])),
        ("vae", "minimax_h3_image_vae.safetensors", none(), one(&[("decoder.x_embedder.weight", &[1024, 24]), ("decoder.proj_out.weight", &[768, 1024]), ("encoder.x_embedder.weight", &[1024, 768])])),
        ("vae", "minimax_h3_video_vae_fp16.safetensors", none(), one(&[("decoder.x_embedder.weight", &[1024, 24]), ("latents_mean", &[24]), ("encoder.x_embedder.weight", &[1024, 3072])])),
        ("vae", "minimax_h3_audio_vae_fp32.safetensors", none(), one(&[("dec_in_proj.weight", &[1024, 32]), ("encoder.proj_in.weight", &[1024, 64])])),
        ("vae_approx", "taeh3.safetensors", none(), one(&[("decoder.1.weight", &[256, 24, 3, 3])])),
        ("vae_approx", "taeltx2_3.safetensors", none(), one(&[("decoder.1.weight", &[256, 128, 3, 3])])),
        ("vision_models", "sam3.1_multiplex_fp16.safetensors", none(), sam),
        ("clip_vision", "clip_vision_h.safetensors", none(), clip),
        // ---- LoRAs: a plain one of every family, few-step ones by their names and by what they say, those that read pictures or maps
        ("loras", "qwen-style.safetensors", none(), qwen_l.clone()),
        ("loras", "qwen-image-2.1-viggle.safetensors", none(), qwen_l.clone()),
        ("loras", "qwen-image-2.1-lightning-4steps.safetensors", none(), qwen_l.clone()),
        ("loras", "p_q_image_2.1_5_steps_v0.1.safetensors", json!({"comfyui_manual_sigmas": "1.0, 0.9, 0.7, 0.4, 0.2, 0.0", "cfg": "1.5"}), qwen_l),
        ("loras", "krea-style.safetensors", none(), krea_l.clone()),
        ("loras", "krea2_turbo_4step_rank_64_lora.safetensors", none(), krea_l.clone()),
        ("loras", "krea2-reid.safetensors", none(), krea_l.clone()),
        ("loras", "krea2-outpaint.safetensors", none(), krea_l.clone()),
        ("loras", "krea2-anypaint.safetensors", none(), krea_l.clone()),
        ("loras", "krea2-identity-edit.safetensors", none(), krea_l.clone()),
        ("loras", "krea2-openpose.safetensors", none(), krea_l),
        ("loras", "anima-style.safetensors", none(), anima_l.clone()),
        ("loras", "anima-turbo-lora.safetensors", none(), anima_l),
        ("loras", "anima-snapref.safetensors", none(), json!({"anima_ref_kv.blocks.0.lora_A.weight": w(&[16, 2048]), "anima_ref_kv.blocks.0.lora_B.weight": w(&[2048, 16])})),
        ("loras", "anima-connector.safetensors", none(), one(&[("layer_mix_logits", &[4]), ("semantic_attentions.0.q_proj.weight", &[1024, 1024])])),
        ("loras", "ideogram-style.safetensors", none(), ideo_l.clone()),
        ("loras", "ideogram46_turbo_4steps.safetensors", none(), ideo_l),
        ("loras", "moss-style.safetensors", none(), moss_l.clone()),
        ("loras", "moss_image_base_turbo_v1.1_fast.safetensors", none(), moss_l.clone()),
        ("loras", "moss-control.safetensors", none(), { let mut l = moss_l; l["video_embedder.weight"] = w(&[3072, 384]); l }),
        ("loras", "moss-snapref.safetensors", none(), one(&[("read.layers.0.lora_A.weight", &[16, 3072]), ("draw.layers.0.lora_A.weight", &[16, 3072])])),
        ("loras", "z-style.safetensors", none(), z_l.clone()),
        ("loras", "Z-Image-Fun-Lora-Distill-8-Steps-2603.safetensors", none(), z_l),
        ("loras", "h3-style.safetensors", none(), h3_l.clone()),
        ("loras", "h3_hyperflow_lora.safetensors", none(), h3_l.clone()),
        ("loras", "h3_fasth3_8step_lora.safetensors", none(), h3_l.clone()),
        ("loras", "h3_pdd.safetensors", json!({"pdd_num_steps": "32", "pdd_block_size": "8", "pdd_shift_video": "7", "pdd_shift_audio": "2.5"}), h3_l),
        ("loras", "Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors", none(), wan_l.clone()),
        ("loras", "wan-style.safetensors", none(), wan_l),
        ("loras", "ltx-style.safetensors", none(), lt(none())),
        ("loras", "ltx-2.5-22b-distilled-lora-450.safetensors", none(), lt(none())),
        ("loras", "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2.safetensors", none(), lt(none())),
        ("loras", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors", json!({"reference_downscale_factor": "2"}), lt(none())),
        ("loras", "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", none(), lt(none())),
        ("loras", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors", none(), lt(none())),
        ("loras", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0-scene-emb.safetensors", none(), one(&[("video_context", &[1, 2, 4096])])),
        ("loras", "msr-v2.safetensors", json!({"reference_downscale_factor": "1"}), lt(json!({"diffusion_model.reference_slot_embedding.frequencies": w(&[8]), "diffusion_model.reference_audio_slot_embedding.frequencies": w(&[8])}))),
        // ---- control networks
        ("controlnet", "qwen-image-2.1-fun-controlnet.safetensors", none(), one(&[("control_img_in.weight", &[4096, 132]), ("control_blocks.0.attn.to_q.weight", &[4096, 4096])])),
        ("controlnet", "z-image-fun-controlnet.safetensors", none(), one(&[("control_all_x_embedder.2-1.weight", &[3840, 132]), ("control_layers.0.attention.to_q.weight", &[3840, 3840])])),
        ("controlnet", "z-image-pose.safetensors", none(), one(&[("control_all_x_embedder.2-1.weight", &[3840, 64]), ("control_layers.0.attention.to_q.weight", &[3840, 3840])])),
        ("controlnet", "krea2-canny-control.safetensors", none(), one(&[("first.weight", &[6144, 128]), ("blocks.0.attn.wq.lora_A.weight", &[16, 6144])])),
        ("controlnet", "krea2-lllite.safetensors", none(), one(&[("lllite_condition1.conv1.weight", &[64, 3, 4, 4]), ("lllite_blocks_0.down.weight", &[64, 6144])])),
        ("controlnet", "anima-lllite-inpaint.safetensors", none(), one(&[("lllite_condition1.conv1.weight", &[64, 4, 4, 4]), ("lllite_blocks_0.down.weight", &[64, 2048])])),
        ("controlnet", "anima-pose.safetensors", none(), one(&[("control_embedder.proj.weight", &[2048, 64])])),
        ("controlnet", "anima-branch.safetensors", none(), one(&[("control_embedder.proj.1.weight", &[2048, 68]), ("control_blocks.0.before_proj.weight", &[2048, 2048])])),
        ("controlnet", "moss-lllite.safetensors", none(), one(&[("lllite_condition1.conv1.weight", &[64, 3, 4, 4]), ("lllite_blocks_0.down.weight", &[64, 3072])])),
        ("controlnet", "ideogram-qr.safetensors", none(), one(&[("input.weight", &[4608, 129]), ("outputs.0.weight", &[4608, 4608]), ("blocks.0.attention.qkv.weight", &[13824, 4608])])),
        ("controlnet", "minimax_h3_fun_controlnet.safetensors", none(), one(&[("control_proj_in.weight", &[5376, 196]), ("control_blocks.0.after_proj.weight", &[5376, 5376])])),
        ("controlnet", "minimax_h3_pose_controlnet.safetensors", none(), one(&[("control_proj_in.weight", &[5376, 96]), ("control_blocks.0.after_proj.weight", &[5376, 5376])])),
        // ---- latents made larger
        ("latent_upscale_models", "steppe-flux2.safetensors", steppe("", "flux_2"), one(&[("blocks.0.weight", &[8, 8])])),
        ("latent_upscale_models", "steppe-wan21-base.safetensors", steppe("", "wan_2_1"), one(&[("blocks.0.weight", &[8, 8])])),
        ("latent_upscale_models", "steppe-h3-to-flux2.safetensors", steppe("h3_image", "flux_2"), one(&[("blocks.0.weight", &[8, 8])])),
        ("latent_upscale_models", "steppe-h3-video.safetensors", steppe("", "h3_video"), one(&[("blocks.0.weight", &[8, 8])])),
        ("latent_upscale_models", "minimax_h3_latent_upscaler_2d.safetensors", none(), one(&[("resizer.conv_in.weight", &[256, 24, 3, 3]), ("resizer.in_blocks.0.emb_layers.1.weight", &[512, 256])])),
        ("latent_upscale_models", "ltx-2.5-latent-temporal-upscaler-x2.safetensors", none(), one(&[("initial_conv.weight", &[512, 128, 3, 3, 3]), ("post_upsample_res_blocks.0.conv1.weight", &[512, 512, 3, 3, 3]), ("upsampler.0.weight", &[1024, 512, 3, 3, 3])])),
        ("text_encoders", "ltx-2.5-duration-head.safetensors", none(), one(&[("duration_head.video_input_proj.weight", &[256, 4096]), ("duration_head.audio_input_proj.weight", &[256, 2048])])),
        ("embeddings", "h3-look.safetensors", none(), one(&[("qwen3vl_32b", &[4, 5120])])),
    ]
}

fn fake(dir: &Path, name: &str, meta: &Value, tensors: &Value) {
    let mut h: Map<String, Value> = tensors.as_object().unwrap().iter().map(|(k, v)| (k.clone(), json!({"dtype": v[0], "shape": v[1], "data_offsets": [0, 0]}))).collect();
    h.insert("__metadata__".into(), meta.clone());
    let t = Value::Object(h).to_string();
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(name), [&(t.len() as u64).to_le_bytes()[..], t.as_bytes()].concat()).unwrap();
}

/// The small tokenizers: byte-level BPE with a few merges and the marks the templates have, and letters by themselves for the others.
pub(crate) fn tokenizers(data: &Path) {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let mut next = 0x100;
    let letters: Vec<String> = (0..256u32).map(|b| if printable(b) { char::from_u32(b).unwrap() } else { next += 1; char::from_u32(next - 1).unwrap() }.to_string()).collect();
    let merges = [("a", "n"), ("t", "h"), ("th", "e"), ("Ġ", "a"), ("c", "a"), ("ca", "t"), ("Ġ", "cat"), ("i", "n"), ("in", "g"), ("Ġa", "n"), ("o", "g"), ("e", "r")];
    let mut vocab: Map<String, Value> = letters.iter().enumerate().map(|(i, l)| (l.clone(), json!(i))).collect();
    for (a, b) in merges {
        let n = vocab.len();
        vocab.insert(format!("{a}{b}"), json!(n));
    }
    let of = |marks: &[(u32, &str)]| {
        let added: Vec<Value> = marks.iter().map(|(i, m)| json!({"id": i, "content": m, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": !m.contains("think")})).collect();
        json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}]},
            "post_processor": null, "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges.iter().map(|m| [m.0, m.1]).collect::<Vec<_>>()}})
    };
    let next = vocab.len() as u32;
    let marks = |at: u32| ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>", "</think>"].iter().enumerate().map(|(i, m)| (at + i as u32, *m)).collect::<Vec<_>>();
    std::fs::write(data.join("qwen3vl_tokenizer.json"), of(&marks(next)).to_string()).unwrap();
    std::fs::write(data.join("qwen35_tokenizer.json"), of(&marks(next)).to_string()).unwrap();
    // (likelier the longer: a word is cut into the fewest pieces there are)
    let pieces = |unk: &str| {
        let mut l: Vec<Value> = vec![json!(["<pad>", 0.0]), json!(["</s>", 0.0]), json!([unk, 0.0])];
        l.extend(["▁", "▁a", "▁cat", "▁the", "cat", "the", "ing", "an", "er", "▁(", ")", ":"].iter().enumerate().map(|(i, p)| json!([p, -2.0 - 0.25 * i as f64])));
        l.extend((b'a'..=b'z').map(|c| json!([(c as char).to_string(), -8.0 - f64::from(c - b'a') / 16.0])));
        l
    };
    let unigram = |normalizer: Value| {
        json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": normalizer, "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 2, "vocab": pieces("<unk>"), "byte_fallback": false}})
    };
    std::fs::write(data.join("t5_tokenizer.json"), unigram(json!({"type": "Sequence", "normalizers": [{"type": "Strip", "strip_left": false, "strip_right": true}, {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "▁"}]})).to_string()).unwrap();
    std::fs::write(data.join("umt5_tokenizer.json"), unigram(Value::Null).to_string()).unwrap();
}

/// Gemma's, as its folders have it: BPE over letters.
fn gemma() -> Value {
    let vocab: Map<String, Value> = ["<pad>", "<eos>", "<bos>", "<unk>", "▁"].iter().map(|s| (*s).to_owned()).chain((b'a'..=b'z').map(|c| (c as char).to_string())).chain(["an".into(), "cat".into(), "▁a".into(), "ca".into()]).enumerate().map(|(i, t)| (t, json!(i))).collect();
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}, "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false}, "post_processor": null, "decoder": null,
        "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false, "vocab": vocab, "merges": [["▁", "a"], ["a", "n"], ["c", "a"], ["ca", "t"]]}})
}

// ------------------------------------------------------------------ what is run

struct Rig {
    dir: PathBuf,
    app: Arc<App>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = std::fs::remove_dir_all(self.app.inst().scratch());
    }
}

/// Which program ran where the pictures of a video come from: what a file holds then is another version's.
fn ffmpeg_version() -> Option<String> {
    let o = Command::new("ffmpeg").arg("-version").output().ok().filter(|o| o.status.success())?;
    String::from_utf8_lossy(&o.stdout).lines().next().map(|l| l.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
}

fn rig(n: usize) -> Rig {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("korat-pictures-record-{n}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models = dir.join("models");
    for (folder, name, meta, tensors) in files() {
        fake(&models.join(folder), name, &meta, &tensors);
    }
    let headers: Value = serde_json::from_str(include_str!("../../plugins/official/picture-and-video/testdata/ltx_headers.json")).unwrap();
    for (folder, name) in [
        ("diffusion_models", "ltx-2.5-22b-distilled-transformer-bf16.safetensors"), ("diffusion_models", "ltx-2.5-22b-dev-transformer-bf16.safetensors"), ("text_encoders/ltx", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
        ("vae", "ltx-2.5-video-vae-conv-bf16.safetensors"), ("vae", "ltx-2.5-audio-vae-bf16.safetensors"), ("latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    ] {
        let h = headers.as_object().unwrap().iter().find(|(k, _)| k.rsplit('/').next() == Some(name)).unwrap_or_else(|| panic!("no header of {name}")).1;
        fake(&models.join(folder), name, &h["meta"], &h["tensors"]);
    }
    let numbers = models.join("loras/ComfyUI-Ideogram46-FastUpscale");
    std::fs::create_dir_all(&numbers).unwrap();
    std::fs::write(numbers.join("weights.json"), r#"{"6": {}, "5": {}, "4": {}, "auto": {}}"#).unwrap();
    std::fs::write(models.join("text_encoders/ltx/tokenizer.json"), gemma().to_string()).unwrap();
    let scail: Value = serde_json::from_str(include_str!("../../plugins/official/picture-and-video/testdata/wan_headers.json")).unwrap();
    let scail = scail.as_object().unwrap().iter().find(|(k, _)| k.to_lowercase().contains("scail_2") || k.to_lowercase().contains("scail-2")).unwrap_or_else(|| panic!("no header of SCAIL-2")).1;
    fake(&models.join("diffusion_models"), "wan2.1_14B_SCAIL_2_int8_convrot.safetensors", &json!({}), &if scail["tensors"].is_object() { scail["tensors"].clone() } else { scail.clone() });
    let data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    tokenizers(&data);
    if let Some(own) = std::env::var_os("KORAT_TEST_DATA").map(PathBuf::from) {
        for f in ["qwen3vl_tokenizer.json", "qwen35_tokenizer.json", "t5_tokenizer.json", "umt5_tokenizer.json"] {
            let _ = std::fs::copy(own.join(f), data.join(f));
        }
    }
    let engine = dir.join("korat-engine");
    std::fs::write(&engine, format!("#!/usr/bin/env python3\n{ENGINE}")).unwrap();
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
    let inst = crate::instance::Instance { name: format!("record-{n}"), engine, data_dir: data, model_dirs: Some(crate::models::ModelDirs { roots: vec![models], yaml: vec![] }), ..Default::default() };
    let app = Arc::new(App {
        config_path: dir.join("x.toml"),
        engine: crate::engine::Engine::new(crate::engine::EngineSpec { libs: vec![], gpu_module: None, device: -1, configure: json!({}), path: inst.engine.clone() }),
        inst: std::sync::RwLock::new(inst),
        sets: Default::default(),
        queue: Default::default(),
        jobs: Default::default(),
        stats: Default::default(),
        graph: Default::default(),
        serving: None,
        services: Default::default(),
        root_path: String::new(),
    });
    Rig { dir, app }
}

fn short(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b).iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// One graph, or one request of the inference API.
#[derive(Clone)]
struct Case {
    name: String,
    graph: Value,
    api: Option<(Value, Value)>,
}

impl Rig {
    /// Without the places of this run.
    fn anywhere(&self, text: &str) -> String {
        text.replace(&*self.dir.to_string_lossy(), "DIR").replace(&*self.app.inst().scratch().to_string_lossy(), "SCRATCH").replace(&self.app.inst().name, "record")
    }

    /// The part of the record about one job: the commands, what it told, what it made.
    fn told(&self, id: &str, made: &[Arc<crate::jobs::Output>]) -> String {
        let mut out = String::new();
        let mut names: HashMap<String, usize> = HashMap::new();
        let mut count: HashMap<String, usize> = HashMap::new();
        // `<job>.<node>.<what><n>`: the n-th of its kind
        let mut plain = |text: &str| -> String {
            let (mut o, mut rest) = (String::new(), text);
            while let Some(at) = rest.find(id) {
                o.push_str(&rest[..at]);
                rest = &rest[at + id.len()..];
                let Some(r) = rest.strip_prefix('.') else { o.push_str("JOB"); continue };
                let end = r.find('"').unwrap_or(r.len());
                let whole = &r[..end];
                let kind = whole.trim_end_matches(|c: char| c.is_ascii_digit()).to_owned();
                let k = *names.entry(whole.to_owned()).or_insert_with(|| { let c = count.entry(kind.clone()).or_default(); *c += 1; *c });
                let _ = write!(o, "{kind}#{k}");
                rest = &r[end..];
            }
            o + rest
        };
        let log = std::fs::read_to_string(self.dir.join("log")).unwrap_or_default();
        for l in log.lines().filter(|l| !l.starts_with("{\"free\"")) {
            out += &plain(l);
            out.push('\n');
        }
        let events = self.app.jobs.lock().unwrap()[id].events.clone();
        for mut ev in events {
            let o = ev.as_object_mut().unwrap();
            for k in ["id", "ms", "total_ms", "timings"] {
                o.remove(k);
            }
            if let Some(p) = o.get("preview").and_then(Value::as_str) {
                let p = short(p.as_bytes());
                o.insert("preview".into(), json!(p));
            }
            if let Some(p) = o.get_mut("params").and_then(Value::as_object_mut) {
                p.remove("total_ms");
                p.remove("timings");
            }
            for k in ["images", "video_b64", "image", "b64", "data"] {
                if let Some(v) = o.get(k).filter(|v| v.to_string().len() > 400) {
                    let v = v.to_string().len();
                    o.insert(k.into(), json!(format!("{v} bytes")));
                }
            }
            let _ = writeln!(out, "  {}", self.anywhere(&plain(&ev.to_string())));
        }
        for o in made {
            let mut params = o.params.clone();
            if let Some(p) = params.as_object_mut() {
                p.remove("total_ms");
                p.remove("timings");
            }
            // (a picture by its pixels: what else a PNG holds is in `params`)
            // (which rig it was stands in a film made for a request; x265 makes another file of the same frames every time)
            let (name, mut bytes) = (self.app.inst().name.into_bytes(), o.bytes.clone());
            for i in (0..bytes.len().saturating_sub(name.len())).filter(|i| o.bytes[*i..].starts_with(&name)) {
                bytes[i..i + name.len()].fill(b'x');
            }
            let hevc = o.bytes.windows(4).any(|w| w == b"hvc1");
            let what = if o.mime == "image/png" { image::load_from_memory(&o.bytes).map(|i| short(i.to_rgba8().as_raw())).unwrap_or_default() } else if hevc { "hvc1".into() } else { short(&bytes) };
            let _ = writeln!(out, "  = {} {}x{} seed {} <{}@{what}:{}> {}", o.mime, o.width, o.height, o.seed, crate::jobs::ending(o.mime), if o.mime == "image/png" || hevc { 0 } else { o.bytes.len() }, self.anywhere(&params.to_string()));
        }
        out
    }

    async fn run(&self, c: &Case) -> String {
        let _ = std::fs::write(self.dir.join("log"), "");
        self.app.graph.clear();
        let mut out = format!("== {}\n", c.name);
        if let Some((setup, req)) = &c.api {
            let setup: crate::studio::Setup = serde_json::from_value(setup.clone()).unwrap();
            let (id, _) = self.app.new_job("gen");
            match crate::studio::active_for(&self.app, &setup).await {
                Ok(a) => {
                    crate::api::run_generation(&self.app, a, &id, serde_json::from_value(req.clone()).unwrap()).await;
                    let made: Vec<_> = { let g = self.app.jobs.lock().unwrap(); g[&id].output.iter().chain(&g[&id].files).cloned().collect() };
                    out += &self.told(&id, &made);
                }
                Err(e) => { let _ = writeln!(out, "  no setup: {}", self.anywhere(&format!("{e:#}"))); }
            }
            self.app.jobs.lock().unwrap().remove(&id);
            return out;
        }
        let p: crate::graph::Prompt = serde_json::from_value(c.graph.clone()).unwrap();
        let (p, names) = if p.protocol == 0 { (p, Default::default()) } else {
            match crate::nodes::engine::expand(p) {
                Ok(x) => x,
                Err(r) => return out + &format!("  refused {}: {}\n", r.node, r.why),
            }
        };
        let (id, _) = self.app.new_job("graph");
        self.app.jobs.lock().unwrap().get_mut(&id).unwrap().names = names;
        crate::graph::run_job(&self.app, &id, p).await;
        let made = self.app.jobs.lock().unwrap()[&id].files.clone();
        out += &self.told(&id, &made);
        self.app.jobs.lock().unwrap().remove(&id);
        // (nothing is left in the engine once nobody has it)
        self.app.graph.clear();
        out
    }
}

/// The app's dump_requests_4 writes these public workflows under KORAT_DUMP_REQUESTS.
/// Read them as the endpoint does, including protocol, family, loader options and wires.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn app_requests() {
    let dir = PathBuf::from(std::env::var_os("KORAT_DUMP_REQUESTS").expect("KORAT_DUMP_REQUESTS"));
    let rig = rig(6);
    // The app's demo has different filenames for these two families.
    let models = rig.dir.join("models/diffusion_models");
    for (here, demo) in [("krea2_turbo_bf16", "krea2_turbo_int8_convrot"), ("anima_base_bf16", "anima_base_v1")] {
        std::fs::copy(models.join(format!("{here}.safetensors")), models.join(format!("{demo}.safetensors"))).unwrap();
    }
    for (family, sampler) in [("zimage", "official"), ("krea", "euler"), ("anima", "er_sde")] {
        for what in ["t2i", "edit", "inpaint"] {
            if (family, what) == ("anima", "edit") { continue; }
            let name = format!("{family}-{what}");
            let bytes = std::fs::read(dir.join(format!("{name}.json"))).unwrap_or_else(|e| panic!("{name}: {e}"));
            let graph: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(graph["protocol"], 1);
            let log = rig.run(&Case { name: name.clone(), graph, api: None }).await;
            let sample = log.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|v| v["cmd"] == "sample").unwrap_or_else(|| panic!("{log}"));
            assert_eq!((&sample["model"], &sample["steps"], &sample["sampler"], sample["init"].is_object()), (&json!(family), &json!(4), &json!(sampler), what == "inpaint"), "{name}");
            assert!(log.contains("  = image/png ") && log.contains("\"event\":\"done\""), "{log}");
        }
    }
}

// ------------------------------------------------------------------ what is given

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

fn png(im: &image::RgbaImage) -> String {
    b64(&crate::images::encode_png(im, &[]).unwrap())
}

/// A picture with something at every place of it; `k`: which.
fn picture(w: u32, h: u32, k: u32) -> String {
    png(&image::RgbaImage::from_fn(w, h, |x, y| image::Rgba([(x * 255 / w) as u8, (y * 255 / h) as u8, ((x * 7 + y * 5 + k * 40) % 256) as u8, if k == 3 && x < w / 4 { 0 } else { 255 }])))
}

/// White where a part of it is.
fn mask(w: u32, h: u32, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> String {
    png(&image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(if (x0..x1).contains(&x) && (y0..y1).contains(&y) { [255; 4] } else { [0, 0, 0, 255] })))
}

/// Films and sounds, made once.
struct Media {
    film: String,
    film2: String,
    masks: String,
    sound: String,
    long: String,
}

fn media() -> Media {
    let dir = std::env::temp_dir().join(format!("korat-pictures-media-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let make = |name: &str, args: &[&str]| -> String {
        let to = dir.join(name);
        assert!(Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).args(["-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-threads", "1"]).arg(&to).status().unwrap().success(), "{name}");
        b64(&std::fs::read(&to).unwrap())
    };
    let film = |s: &str| ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"].map(str::to_owned).into_iter().chain([s.to_owned()]).filter(|s| !s.is_empty()).collect::<Vec<_>>();
    let with = |a: &[&str]| -> Vec<String> { a.iter().map(|s| (*s).to_owned()).chain(film("")).collect() };
    let run = |name: &str, a: Vec<String>| make(name, &a.iter().map(String::as_str).collect::<Vec<_>>());
    let m = Media {
        film: run("a.mp4", with(&["-f", "lavfi", "-i", "testsrc=size=256x192:rate=24:duration=1.7", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.7", "-c:a", "aac"])),
        film2: run("b.mp4", with(&["-f", "lavfi", "-i", "testsrc2=size=320x192:rate=30:duration=1.2"])),
        masks: run("m.mp4", with(&["-f", "lavfi", "-i", "color=black:size=256x192:rate=24:duration=1.7", "-f", "lavfi", "-i", "color=white:size=64x96:rate=24:duration=1.7", "-filter_complex", "[0][1]overlay=x=64+t*20:y=48"])),
        sound: make("s.wav", &["-f", "lavfi", "-i", "sine=frequency=330:duration=1.5:sample_rate=44100"]),
        long: make("l.wav", &["-f", "lavfi", "-i", "sine=frequency=220:duration=2.6:sample_rate=48000", "-ac", "2"]),
    };
    let _ = std::fs::remove_dir_all(&dir);
    m
}


/// The text of the record in fewer lines: a line that was there is its number.
fn packed(all: &str) -> String {
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut out = String::new();
    for l in all.lines() {
        let n = seen.len();
        match seen.get(l) {
            _ if l.len() < 60 => out += l,
            Some(k) => out += &format!("^{k}"),
            None => {
                seen.insert(l, n);
                out += l;
            }
        }
        out.push('\n');
    }
    out
}

/// The program of the videos, and each case's part, by its name.
fn unpacked(all: &str) -> (&str, HashMap<&str, String>) {
    let (mut seen, mut known, mut out, mut name) = (Vec::new(), std::collections::HashSet::new(), HashMap::<&str, String>::new(), "");
    let mut lines = all.lines();
    let by = lines.next().unwrap_or_default();
    for l in lines {
        let l = match l.strip_prefix('^') {
            Some(k) => seen[k.parse::<usize>().unwrap()],
            None => l,
        };
        if l.len() >= 60 && known.insert(l) {
            seen.push(l);
        }
        if let Some(n) = l.strip_prefix("== ") {
            name = n;
        }
        let o = out.entry(name).or_default();
        // A PNG embeds total_ms and timings in its parameters. The base64 length of this
        // event thus varies with the clock. Compare the PNG's pixel hash below, and all
        // other event fields (including the parameters), independently of those timings.
        if l.starts_with("  = image/png ") {
            const DATA: &str = "  {\"data\":\"";
            if let Some(at) = o.rfind(DATA).map(|p| p + DATA.len()) {
                if let Some((length, _)) = o[at..].split_once(" bytes\",\"event\":\"done\",\"model\":\"record\",\"object\":\"generation\"") {
                    if length.parse::<usize>().is_ok() {
                        o.replace_range(at..at + length.len(), "PNG");
                    }
                }
            }
        }
        *o += l;
        o.push('\n');
    }
    (by, out)
}

/// Without the hashes of what a file holds.
fn unhashed(all: &str) -> String {
    let mut out = String::new();
    let mut rest = all;
    while let Some(at) = rest.find('@') {
        out.push_str(&rest[..at]);
        let r = &rest[at + 1..];
        let hash = r.len() > 13 && r.is_char_boundary(12) && r[..12].bytes().all(|b| b.is_ascii_hexdigit()) && r.as_bytes()[12] == b':';
        rest = if hash { &r[13..] } else { out.push('@'); r };
        if hash {
            rest = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        }
    }
    out + rest
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn what_the_engine_is_asked() {
    asked(false).await;
}

/// ... all of it: some minutes.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn everything_the_engine_is_asked() {
    asked(true).await;
}

async fn asked(all: bool) {
    let (Some(ffmpeg), true) = (ffmpeg_version(), Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success())) else {
        eprintln!("pictures_record: skipped (no ffmpeg, or no python3)");
        return;
    };
    let given = media();
    let mut cases = cases::cases(&given);
    if std::env::var_os("KORAT_RECORD_ALL").is_some() {
        cases.extend(cases::every_option(&given));
    }
    // (a build without optimisation takes a second for one)
    let mut nth = 0;
    cases.retain(|c| {
        nth += 1;
        all || nth % 13 == 0 || c.name.starts_with("workflow")
    });
    if let Ok(only) = std::env::var("KORAT_RECORD_ONLY") {
        cases.retain(|c| only.split('|').any(|o| c.name.contains(o)));
    }
    let cases = Arc::new(cases);
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done: Arc<std::sync::Mutex<BTreeMap<usize, String>>> = Default::default();
    let hands: Vec<_> = (0..6)
        .map(|n| {
            let (cases, next, done) = (cases.clone(), next.clone(), done.clone());
            tokio::spawn(async move {
                let rig = rig(n);
                if n == 0 {
                    let l = cases::lists(&rig);
                    done.lock().unwrap().insert(usize::MAX, l);
                }
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some(c) = cases.get(k) else { break };
                    let from = std::time::Instant::now();
                    let r = tokio::time::timeout(std::time::Duration::from_secs(120), rig.run(c)).await.unwrap_or_else(|_| format!("== {}\n  it does not end\n", c.name));
                    if std::env::var_os("KORAT_RECORD").is_some() && from.elapsed().as_secs_f64() > 3.0 {
                        eprintln!("{:.1} s: {}", from.elapsed().as_secs_f64(), c.name);
                    }
                    done.lock().unwrap().insert(k, r);
                }
            })
        })
        .collect();
    for h in hands {
        h.await.unwrap();
    }
    let now = format!("{ffmpeg}\n{}", done.lock().unwrap().values().cloned().collect::<String>());
    if let Some(to) = std::env::var_os("KORAT_RECORD") {
        std::fs::write(to, packed(&now)).unwrap();
        return;
    }
    if std::env::var_os("KORAT_TEST_DATA").is_some() || std::env::var_os("KORAT_RECORD_ALL").is_some() {
        return;
    }
    let ((by, was), (_, now)) = (unpacked(include_str!("../testdata/pictures/record.txt")), unpacked(&now));
    let same = by == ffmpeg;
    let mut other: Vec<String> = Vec::new();
    for (name, now) in &now {
        let was = was.get(name).map(String::as_str).unwrap_or_default();
        let (was, now) = if same { (was.to_owned(), now.clone()) } else { (unhashed(was), unhashed(now)) };
        if was != now {
            let (x, y) = was.lines().chain([""]).zip(now.lines().chain([""])).find(|(x, y)| x != y).unwrap_or(("(it is longer or shorter)", ""));
            other.push(format!("{name}:\nthe record has\n{x}\nand now it is\n{y}"));
        }
    }
    other.sort();
    assert!(other.is_empty(), "{} of {} are not as they were (KORAT_RECORD=FILE writes all of it down)\n{}", other.len(), now.len(), other[..other.len().min(5)].join("\n\n"));
}
