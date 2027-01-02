//! Checkpoints that hold a diffusion model, its text encoder and its VAE in one file (ComfyUI's Save Checkpoint; "all in one" files). Each network of such a file is a model of its own to
//! everything here, named FILE#PREFIX; the engine opens those names as well (core/safetensors.h). FILE alone is the diffusion model.

use crate::models;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub const DIT: &str = "model.diffusion_model.";

/// FILE#PREFIX -> FILE, PREFIX
pub fn split(p: &Path) -> Option<(PathBuf, &str)> {
    let (file, part) = p.to_str()?.rsplit_once('#')?;
    let ours = part == DIT || part == "vae." || part == "first_stage_model." || part.starts_with("text_encoders.") && part.ends_with(".transformer.");
    (ours && !file.is_empty()).then(|| (PathBuf::from(file), part))
}

/// the file a model's name stands for
pub fn file(p: &Path) -> PathBuf {
    split(p).map(|s| s.0).unwrap_or_else(|| p.to_owned())
}

/// Of a checkpoint with a whole model in it, the diffusion model; any other path as it is.
pub fn dit_of(p: PathBuf) -> PathBuf {
    if split(&p).is_none() && !models::classify(&p).parts.is_empty() { part(&p, DIT) } else { p }
}

pub fn part(p: &Path, prefix: &str) -> PathBuf {
    PathBuf::from(format!("{}#{prefix}", p.display()))
}

/// The other networks of a file by its tensors' names: a VAE's, text encoders'.
pub fn parts(keys: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for k in keys {
        let p = if k.starts_with("vae.") {
            "vae."
        } else if k.starts_with("first_stage_model.") {
            "first_stage_model."
        } else if let Some(n) = k.strip_prefix("text_encoders.").and_then(|r| r.find(".transformer.")) {
            &k[.."text_encoders.".len() + n + ".transformer.".len()]
        } else {
            continue;
        };
        if !out.iter().any(|o| o == p) {
            out.push(p.to_owned());
        }
    }
    out.sort();
    out
}

/// A header's tensors of one part, under their names without its prefix.
pub fn header_of(h: Map<String, Value>, prefix: &str) -> Map<String, Value> {
    h.into_iter().filter_map(|(k, v)| if k == "__metadata__" { Some((k, v)) } else { k.strip_prefix(prefix).map(|n| (n.to_owned(), v)) }).collect()
}

/// Bytes of a header's tensors.
pub fn bytes_of(h: &Map<String, Value>) -> u64 {
    h.values().filter_map(|t| { let o = t["data_offsets"].as_array()?; o.get(1)?.as_u64()?.checked_sub(o.first()?.as_u64()?) }).sum()
}

/// What a file's own networks are to a picker of `kind` (text_encoders | vae): their names.
pub fn names(dir: &Path, name: &str, kind: &str) -> Vec<String> {
    let want = |p: &str| (kind == "vae") != p.starts_with("text_encoders.");
    models::classify(&dir.join(name)).parts.iter().filter(|p| want(p)).map(|p| format!("{name}#{p}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write(p: &Path, t: &[(&str, &[u64])]) {
        let mut at = 0;
        let h: Map<String, Value> = t.iter().map(|(k, s)| {
            let n = s.iter().product::<u64>() * 2;
            at += n;
            (k.to_string(), json!({"dtype": "BF16", "shape": s, "data_offsets": [at - n, at]}))
        }).collect();
        let j = serde_json::to_vec(&h).unwrap();
        std::fs::write(p, [&(j.len() as u64).to_le_bytes()[..], &j].concat()).unwrap();
    }

    /// The names of SeeSee21's Z-Image-Turbo-AIO, Quiho's Krea 2 All-in-One and Winnougan's Qwen-2.1-ComfyUI-AIO (a layer of each network).
    #[test]
    fn three_networks_of_one_file() {
        let te = |n: &str, d: u64, sight: bool| -> Vec<(String, Vec<u64>)> {
            let p = format!("text_encoders.{n}.transformer.");
            let mut v = vec![(format!("{p}model.embed_tokens.weight"), vec![151936, d]), (format!("{p}model.layers.0.input_layernorm.weight"), vec![d]), (format!("{p}model.layers.0.self_attn.q_norm.weight"), vec![128]),
                             (format!("{p}model.layers.0.self_attn.q_proj.weight"), vec![d, d]), (format!("{p}model.layers.0.self_attn.k_proj.weight"), vec![1024, d]), (format!("{p}model.layers.0.mlp.gate_proj.weight"), vec![4 * d, d]),
                             (format!("{p}model.layers.35.input_layernorm.weight"), vec![d])];
            if sight {
                v.push((format!("{p}visual.blocks.0.attn.qkv.weight"), vec![3072, 1024]));
                v.push((format!("{p}visual.deepstack_merger_list.0.norm.weight"), vec![4096]));
                v.push((format!("{p}visual.patch_embed.proj.weight"), vec![1024, 3, 2, 16, 16]));
            }
            v
        };
        let s = |v: &[(&str, &[u64])]| v.iter().map(|(k, s)| (k.to_string(), s.to_vec())).collect::<Vec<_>>();
        let flux = s(&[("vae.encoder.conv_in.weight", &[128, 3, 3, 3]), ("vae.decoder.conv_in.weight", &[512, 16, 3, 3]), ("vae.decoder.up.0.block.0.conv1.weight", &[128, 256, 3, 3]), ("vae.decoder.mid.block_1.conv1.weight", &[512, 512, 3, 3])]);
        let wan = s(&[("vae.conv1.weight", &[32, 32, 1, 1, 1]), ("vae.conv2.weight", &[16, 16, 1, 1, 1]), ("vae.encoder.conv1.weight", &[96, 3, 3, 3, 3]), ("vae.decoder.conv1.weight", &[384, 16, 3, 3, 3]), ("vae.encoder.downsamples.0.residual.0.gamma", &[96, 1, 1, 1]),
                      ("vae.decoder.upsamples.0.residual.0.gamma", &[384, 1, 1, 1]), ("vae.decoder.middle.0.residual.0.gamma", &[384, 1, 1, 1]), ("vae.decoder.head.0.gamma", &[96, 1, 1, 1])]);
        let z = s(&[("model.diffusion_model.x_embedder.weight", &[3840, 64]), ("model.diffusion_model.cap_embedder.0.weight", &[2560]), ("model.diffusion_model.x_pad_token", &[1, 3840]), ("model.diffusion_model.cap_embedder.1.weight", &[3840, 2560]), ("model.diffusion_model.noise_refiner.0.attention.qkv.weight", &[11520, 3840]),
                    ("model.diffusion_model.context_refiner.0.attention.qkv.weight", &[11520, 3840]), ("model.diffusion_model.layers.0.attention.qkv.weight", &[11520, 3840]), ("model.diffusion_model.layers.29.attention.qkv.weight", &[11520, 3840]), ("model.diffusion_model.final_layer.linear.weight", &[64, 3840]),
                    ("model.diffusion_model.t_embedder.mlp.0.weight", &[1024, 256]), ("model.diffusion_model.layers.0.adaLN_modulation.0.weight", &[15360, 256]), ("model.diffusion_model.context_refiner.0.attention_norm1.weight", &[3840])]);
        let k = s(&[("model.diffusion_model.txtfusion.projector.weight", &[1, 12]), ("model.diffusion_model.blocks.0.attn.wq.weight", &[6144, 6144]), ("model.diffusion_model.blocks.27.attn.wq.weight", &[6144, 6144]), ("model.diffusion_model.first.weight", &[6144, 64]),
                    ("model.diffusion_model.txtmlp.0.scale", &[2560])]);
        for (name, dit, te, vae, fam, tefam) in [("z.safetensors", z, te("qwen3_4b", 2560, false), flux, "zimage", "zimage"), ("a/k.safetensors", k, te("qwen3vl_4b", 2560, true), wan, "krea", "krea")] {
            let all: Vec<(String, Vec<u64>)> = [dit, te, vae].concat();
            // (a folder each: listings are kept for some seconds)
            let root = std::env::temp_dir().join(format!("korat-onefile-{}-{fam}", std::process::id()));
            std::fs::create_dir_all(root.join("checkpoints/a")).unwrap();
            write(&root.join("checkpoints").join(name), &all.iter().map(|(k, s)| (k.as_str(), s.as_slice())).collect::<Vec<_>>());
            let dirs = models::ModelDirs { roots: vec![root.clone()], yaml: vec![] };
            let dit = dirs.resolve("diffusion_models", name).unwrap();
            assert!(dit.to_str().unwrap().ends_with("#model.diffusion_model."), "{dit:?}");
            let i = models::classify(&dit);
            assert_eq!((i.role, i.family), ("dit", fam));
            assert_eq!(models::classify(&file(&dit)).parts.len(), 2);
            let (n, p) = models::te_first(&dirs, fam).unwrap_or_else(|| panic!("no text encoder in {name}: {:?}", models::te_caps(&part(&file(&dit), "text_encoders.qwen3vl_4b.transformer."))));
            assert!(n.starts_with(name) && korat_pictures::models::te_fits(tefam, &models::te_caps(&p)), "{n}");
            assert_eq!(dirs.resolve("text_encoders", &n), Some(p.clone()));
            assert_eq!(models::classify(&p).role, "te");
            let (n, p) = models::vae_first(&dirs, fam).unwrap();
            assert!(n.ends_with("#vae.") && models::classify(&p).role == "vae" && models::model_bytes(&p) < models::model_bytes(&dit));
            let listed: Vec<(String, &str)> = models::catalog(&dirs).into_iter().map(|e| (e.name, e.info.role)).collect();
            assert_eq!(listed.iter().filter(|(n, _)| n.starts_with(name)).count(), 3, "{listed:?}");
            let _ = std::fs::remove_dir_all(root);
        }
        assert!(split(Path::new("/x/a#b.safetensors")).is_none());
    }
}
