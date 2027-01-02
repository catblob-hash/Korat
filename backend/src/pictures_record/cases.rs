//! The graphs and requests of the record.

use super::*;

/// A family with the files it runs with.
struct Kit {
    name: &'static str,
    family: &'static str,
    kind: &'static str,
    dit: &'static str,
    te: &'static str,
    vae: &'static str,
    lora: &'static str,
    size: (u32, u32),
}

const KITS: &[Kit] = &[
    Kit { name: "qwen-turbo", family: "qwen", kind: "", dit: "qwen_image_2.1_turbo_int8_convrot.safetensors", te: "qwen3vl_8b_int8_convrot.safetensors", vae: "qwen_image_2.1_vae_bf16.safetensors", lora: "qwen-style.safetensors", size: (256, 192) },
    Kit { name: "qwen", family: "qwen", kind: "", dit: "qwen_image_2.1_bf16.safetensors", te: "", vae: "qwen_image_2.1_vae_bf16.safetensors", lora: "qwen-style.safetensors", size: (256, 192) },
    Kit { name: "moss", family: "moss", kind: "", dit: "moss_image_base_bf16.safetensors", te: "qwen35_9b_bf16.safetensors", vae: "flux2-vae.safetensors", lora: "moss-style.safetensors", size: (256, 192) },
    Kit { name: "krea-turbo", family: "krea", kind: "", dit: "krea2_turbo_bf16.safetensors", te: "qwen3vl_4b_bf16.safetensors", vae: "qwen_image_vae.safetensors", lora: "krea-style.safetensors", size: (256, 192) },
    Kit { name: "krea-raw", family: "krea", kind: "", dit: "krea2_raw_bf16.safetensors", te: "", vae: "", lora: "krea-style.safetensors", size: (256, 192) },
    Kit { name: "anima", family: "anima", kind: "", dit: "anima_base_bf16.safetensors", te: "qwen3_0.6b_bf16.safetensors", vae: "qwen_image_vae.safetensors", lora: "anima-style.safetensors", size: (256, 192) },
    Kit { name: "anima-turbo", family: "anima", kind: "", dit: "anima_turbo_bf16.safetensors", te: "", vae: "", lora: "anima-style.safetensors", size: (256, 192) },
    Kit { name: "anima-3.8b", family: "anima", kind: "second", dit: "anima_3.8b_bf16.safetensors", te: "", vae: "", lora: "anima-style.safetensors", size: (256, 192) },
    Kit { name: "ideogram", family: "ideogram", kind: "", dit: "ideogram_4.6_int8.safetensors", te: "qwen3vl_8b_int8_convrot.safetensors", vae: "flux2-vae.safetensors", lora: "ideogram-style.safetensors", size: (320, 256) },
    Kit { name: "z-turbo", family: "zimage", kind: "turbo", dit: "z_image_turbo_bf16.safetensors", te: "qwen3_4b_bf16.safetensors", vae: "ae.safetensors", lora: "z-style.safetensors", size: (256, 192) },
    Kit { name: "z-base", family: "zimage", kind: "base", dit: "z_image_bf16.safetensors", te: "", vae: "", lora: "z-style.safetensors", size: (256, 192) },
    Kit { name: "h3-image", family: "h3", kind: "", dit: "minimax_h3_image_bf16.safetensors", te: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", vae: "minimax_h3_image_vae.safetensors", lora: "h3-style.safetensors", size: (256, 192) },
    Kit { name: "h3-video", family: "h3v", kind: "first", dit: "minimax_h3_fl2va_pruned_int8_convrot.safetensors", te: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", vae: "minimax_h3_video_vae_fp16.safetensors", lora: "h3-style.safetensors", size: (128, 96) },
    Kit { name: "h3-ref", family: "h3v", kind: "ref", dit: "minimax_h3_ref2va_int8.safetensors", te: "", vae: "", lora: "h3-style.safetensors", size: (128, 96) },
    Kit { name: "ltx", family: "ltx25", kind: "distilled", dit: "ltx-2.5-22b-distilled-transformer-bf16.safetensors", te: "ltx/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", vae: "ltx-2.5-video-vae-conv-bf16.safetensors", lora: "ltx-style.safetensors", size: (256, 192) },
    Kit { name: "ltx-dev", family: "ltx25", kind: "", dit: "ltx-2.5-22b-dev-transformer-bf16.safetensors", te: "", vae: "", lora: "ltx-style.safetensors", size: (256, 192) },
];

const WORDS: &str = "a cat, the (red:1.3) hat and (dog:-1) in the an evening";
const UPSCALER: &str = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";

fn kit(name: &str) -> &'static Kit {
    KITS.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("no kit {name}"))
}

fn put(to: &mut Value, more: Value) {
    let (Value::Object(a), Value::Object(b)) = (to, more) else { panic!("objects") };
    a.extend(b);
}

impl Kit {
    fn film(&self) -> bool {
        matches!(self.family, "h3v" | "ltx25")
    }

    /// A node as the app sends it: with the family of the model it goes by.
    fn node(&self, ty: &str, inputs: Value) -> Value {
        json!({"type": ty, "family": self.family, "kind": self.kind, "inputs": inputs})
    }

    /// The loaders, what is given, an encoder, a sampler and a decoder. (What nothing leads to does not run.)
    fn chain(&self, m: &Media) -> Value {
        let (w, h) = self.size;
        let mut n = json!({
            "m": self.node("load-model", json!({"dit": self.dit})), "t": self.node("load-te", json!({"te": self.te})), "v": self.node("load-vae", json!({"vae": self.vae})),
            "e": self.node(match self.family { "h3v" | "h3" => "text-encode-h3", "ltx25" => "text-encode-ltx", _ => "text-encode" }, json!({"te": ["t", 0], "prompt": WORDS})),
            "l": self.node("empty-latent", json!({"width": w, "height": h})),
            "s": self.node("sample", json!({"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 7})),
            "d": self.node(if self.film() { "vae-decode-video" } else { "vae-decode" }, json!({"latent": ["s", 0], "vae": ["v", 0]})),
        });
        if self.film() {
            n["a"] = self.node("load-vae", json!({"vae": if self.family == "h3v" { "minimax_h3_audio_vae_fp32.safetensors" } else { "ltx-2.5-audio-vae-bf16.safetensors" }}));
            n["d"]["inputs"]["audio_vae"] = json!(["a", 0]);
            n["l"]["inputs"]["length"] = json!(if self.family == "h3v" { 22 } else { 25 });
        }
        put(&mut n, given(m));
        n
    }

    fn case(&self, what: &str, m: &Media, edit: impl FnOnce(&mut Value)) -> Case {
        let mut n = self.chain(m);
        edit(&mut n);
        Case { name: format!("{}: {what}", self.name), graph: json!({"protocol": 1, "nodes": n, "outputs": [["d", 0]], "preview": true}), api: None }
    }
}

/// What a front end hands in, each under its own name.
fn given(m: &Media) -> Value {
    let image = |d: String| json!({"type": "image", "inputs": {"data": [d]}});
    let media = |kind: &str, mime: &str, d: &str| json!({"type": "media", "inputs": {"kind": kind, "data": format!("data:{mime};base64,{d}")}});
    json!({
        "p1": image(picture(200, 150, 1)), "p2": image(picture(96, 160, 2)), "p3": image(picture(128, 128, 3)), "p256": image(picture(256, 192, 4)), "p320": image(picture(320, 256, 5)), "p128": image(picture(128, 96, 6)), "p400": image(picture(400, 300, 7)), "p450": image(picture(450, 330, 8)),
        "k256": image(mask(256, 192, (64, 48, 192, 160))), "k320": image(mask(320, 256, (64, 48, 192, 160))), "k128": image(mask(128, 96, (32, 16, 96, 80))), "k3": image(mask(128, 128, (0, 0, 64, 128))),
        "film": media("video", "video/mp4", &m.film), "film2": media("video", "video/mp4", &m.film2), "masks": media("video", "video/mp4", &m.masks), "sound": media("audio", "audio/wav", &m.sound), "long": media("audio", "audio/wav", &m.long),
    })
}

fn set(n: &mut Value, id: &str, more: Value) {
    put(&mut n[id]["inputs"], more);
}

/// Something between a condition and the sampler.
fn onto(n: &mut Value, k: &Kit, id: &str, ty: &str, mut inputs: Value) {
    inputs["positive"] = n["s"]["inputs"]["positive"].clone();
    n[id] = k.node(ty, inputs);
    n["s"]["inputs"]["positive"] = json!([id, 0]);
}

pub(super) fn cases(m: &Media) -> Vec<Case> {
    let mut l = workflows(m);
    for k in KITS {
        every_family(k, m, &mut l);
    }
    qwen(m, &mut l);
    moss(m, &mut l);
    krea(m, &mut l);
    anima(m, &mut l);
    ideogram(m, &mut l);
    zimage(m, &mut l);
    h3_image(m, &mut l);
    h3_video(m, &mut l);
    ltx(m, &mut l);
    others(m, &mut l);
    figures(m, &mut l);
    runners(m, &mut l);
    refused(m, &mut l);
    requests(m, &mut l);
    l
}

/// The library's own workflows, as the app would send them.
fn workflows(m: &Media) -> Vec<Case> {
    let lib: Value = serde_json::from_str(&crate::nodes::library(true).text).unwrap();
    let mut out = Vec::new();
    for w in lib["workflows"].as_array().unwrap() {
        let f = &w["workflow"];
        let ops: BTreeMap<u64, &Value> = f["nodes"].as_array().unwrap().iter().map(|n| (n["id"].as_u64().unwrap(), n)).collect();
        if ops.values().any(|n| n["op"] == "load-llm") {
            continue; // (a language model's)
        }
        let dit = ops.values().find(|n| n["op"] == "load-model").and_then(|n| n["params"]["dit"].as_str()).unwrap();
        let (family, kind) = KITS.iter().find(|k| k.dit == dit).map_or((if dit.contains("SCAIL") { "scail2" } else { "ksr" }, ""), |k| (k.family, k.kind));
        let mut nodes = given(m);
        let mut outputs = Vec::new();
        let source = |id: u64| ops[&id];
        for (id, n) in &ops {
            let op = n["op"].as_str().unwrap();
            let mut inputs = n["params"].as_object().cloned().unwrap_or_default();
            for x in f["wires"].as_array().unwrap().iter().filter(|x| x["to"] == *id) {
                let port = n["ins"][x["port"].as_u64().unwrap() as usize].as_str().unwrap();
                let mut from = x["from"].as_u64().unwrap();
                let mut out = x["out"].as_u64().unwrap();
                // (a node of the app's own is what it gives)
                while matches!(source(from)["op"].as_str(), Some("resize")) {
                    let up = f["wires"].as_array().unwrap().iter().find(|x| x["to"] == from).unwrap();
                    (from, out) = (up["from"].as_u64().unwrap(), up["out"].as_u64().unwrap());
                }
                let size = if family == "h3v" { "128" } else { "256" };
                let at = match source(from)["op"].as_str().unwrap() {
                    "load-image" if out == 1 => json!([format!("k{size}"), 0]),
                    "load-image" => json!([format!("p{size}"), 0]),
                    "load-video" => json!(["film", 0]),
                    _ => json!([from.to_string(), out]),
                };
                if op == "save-any" || op == "preview" {
                    outputs.push(at);
                } else {
                    inputs.insert(port.to_owned(), at);
                }
            }
            if !matches!(op, "save-any" | "preview" | "load-image" | "load-video" | "resize") {
                // (small and short)
                for (k, v) in [("width", json!(if family == "h3v" { 128 } else { 256 })), ("height", json!(if family == "h3v" { 96 } else { 192 })), ("length", json!(22))] {
                    if op == "empty-latent" && inputs.contains_key(k) {
                        inputs.insert(k.into(), v);
                    }
                }
                if op.starts_with("text-encode") {
                    inputs.insert("prompt".into(), json!("a cat"));
                }
                nodes[id.to_string()] = json!({"type": op, "family": family, "kind": kind, "inputs": inputs});
            }
        }
        out.push(Case { name: format!("workflow {}", w["title"].as_str().unwrap()), graph: json!({"protocol": 1, "nodes": nodes, "outputs": outputs, "preview": true}), api: None });
    }
    out
}

/// What every family is asked for the same way.
fn every_family(k: &'static Kit, m: &Media, l: &mut Vec<Case>) {
    // (MiniMax-H3-Image makes everything at 2048 x 2048: what is alike for all is left to the others)
    let slow = ["steps, sampler, scheduler", "zero star", "a language model asks for it", "two of them", "pictures it is given, and their size", "a part made anew, nothing laid back", "a region by its mask", "no size said"];
    let mut case = |what: &str, edit: &dyn Fn(&mut Value)| if k.family != "h3" || !slow.contains(&what) { l.push(k.case(what, m, edit)) };
    let guided = |n: &mut Value, cfg: f64| {
        set(n, "e", json!({"negative": "an ugly thing"}));
        set(n, "s", json!({"negative": ["e", 1], "cfg": cfg}));
    };
    case("as it is", &|_| {});
    case("no size said", &|n| { n["s"]["inputs"].as_object_mut().unwrap().remove("latent"); });
    case("guided", &|n| guided(n, 4.0));
    case("steps, sampler, scheduler", &|n| set(n, "s", json!({"steps": 12, "sampler": "dpmpp_2m", "scheduler": "karras", "eta": 0.5})));
    case("sigmas and scales of its own", &|n| {
        guided(n, 3.0);
        set(n, "s", json!({"sigmas": "0.98, 0.7, 0.4", "cfgs": "4, 3, 1"}));
    });
    case("guidance", &|n| {
        guided(n, 5.0);
        set(n, "s", json!({"guidance": "APG", "apg_eta": 0.2, "apg_momentum": -0.5, "apg_threshold": 10, "rescale": 0.4, "norm": true}));
    });
    case("zero star", &|n| {
        guided(n, 5.0);
        set(n, "s", json!({"guidance": "CFG-Zero*", "zero_steps": 2}));
    });
    case("words with weights", &|n| {
        guided(n, 4.0);
        set(n, "e", json!({"negpip": true}));
    });
    case("a LoRA for a part of it, block by block", &|n| set(n, "m", json!({"loras": [{"file": k.lora, "strength": 0.8, "start": 0.2, "end": 0.7, "blocks": "0-3: 0.5, 7: 0"}, {"file": k.lora, "strength": 0.3}]})));
    case("caches and what it computes in", &|n| {
        set(n, "m", json!({"args": "--act int8 --free-rounding"}));
        set(n, "t", json!({"args": "--act fp16"}));
        set(n, "v", json!({"args": "--free-rounding"}));
        set(n, "s", json!({"cache_blocks": "0, 0.1, 0.2", "cache_steps": "0, 0.3"}));
    });
    case("two of them", &|n| set(n, "l", json!({"batch_size": 2})));
    case("shifts", &|n| set(n, "s", json!({"shift": 4.5, "audio_shift": 2.0})));
    case("a language model asks for it", &|n| {
        n["x"] = json!({"type": "text", "inputs": {"value": ["a cat", "the dog in an evening"]}});
        set(n, "e", json!({"prompt": ["x", 0]}));
    });
    let film = k.film();
    let size = match k.size { (320, _) => "320", (128, _) => "128", _ => "256" };
    if !film {
        case("over a picture", &|n| {
            n["i"] = k.node("vae-encode", json!({"image": ["p1", 0], "vae": ["v", 0]}));
            match k.family { "ideogram" => set(n, "i", json!({"image": ["p450", 0]})), "h3" => set(n, "i", json!({"image": ["p256", 0]})), _ => {} }
            set(n, "s", json!({"latent": ["i", 0], "denoise": 0.6}));
        });
        case("a part made anew", &|n| {
            n["i"] = k.node("vae-encode", json!({"image": [format!("p{size}"), 0], "vae": ["v", 0]}));
            n["w"] = k.node("latent-mask", json!({"latent": ["i", 0], "mask": [format!("k{size}"), 0], "mask_grow": 6, "mask_blur": 4}));
            set(n, "s", json!({"latent": ["w", 0], "denoise": 0.8}));
        });
        case("a part made anew, nothing laid back", &|n| {
            n["i"] = k.node("vae-encode", json!({"image": [format!("p{size}"), 0], "vae": ["v", 0]}));
            n["w"] = k.node("latent-mask", json!({"latent": ["i", 0], "mask": [format!("k{size}"), 0], "mask_composite": false}));
            set(n, "s", json!({"latent": ["w", 0]}));
        });
        case("pictures it is given", &|n| set(n, "e", json!({"vae": ["v", 0], "image_1": [if k.family == "ideogram" { "p320" } else { "p128" }, 0], "image_2": [if k.family == "ideogram" { "p450" } else { "p3" }, 0]})));
        case("pictures it is given, and their size", &|n| {
            set(n, "e", json!({"vae": ["v", 0], "image_1": ["p320", 0]}));
            n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
        });
        case("regions", &|n| {
            guided(n, 4.0);
            onto(n, k, "r", "region-prompt", json!({"regions": [{"caption": "a dog", "x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 1.0}, {"caption": "the hat", "x0": 0.5, "y0": 0.25, "x1": 1.0, "y1": 0.75}], "strength": 0.9, "feather": 10, "start": 0.1, "end": 0.9, "base_strength": 0.4}));
        });
        case("a region by its mask", &|n| onto(n, k, "r", "region-prompt", json!({"mask": [format!("k{size}"), 0], "prompt": "a dog"})));
        case("made larger, and once more over it", &|n| {
            n["u"] = k.node("latent-upscale", json!({"latent": ["s", 0], "scale": 2, "sharpness": 0.3, "seed": 5}));
            n["s2"] = k.node("sample", json!({"model": ["m", 0], "positive": ["e", 0], "latent": ["u", 0], "seed": 8, "denoise": 0.4}));
            set(n, "d", json!({"latent": ["u", 0]}));
            n["d2"] = k.node("vae-decode", json!({"latent": ["s2", 0], "vae": ["v", 0]}));
        });
        let c = l.last_mut().unwrap();
        c.graph["outputs"] = json!([["d", 0], ["d2", 0]]);
    }
}

fn qwen(m: &Media, l: &mut Vec<Case>) {
    let k = kit("qwen");
    for lora in ["qwen-image-2.1-viggle.safetensors", "qwen-image-2.1-lightning-4steps.safetensors", "p_q_image_2.1_5_steps_v0.1.safetensors"] {
        l.push(k.case(&format!("few steps by {lora}"), m, |n| set(n, "m", json!({"loras": [[lora, 1.0]]}))));
    }
    l.push(k.case("nine steps, the LoRA off at the end", m, |n| {
        set(n, "m", json!({"loras": [["qwen-image-2.1-viggle.safetensors", 1.0]]}));
        set(n, "s", json!({"steps": 9}));
    }));
    l.push(k.case("few steps over a picture", m, |n| {
        set(n, "m", json!({"loras": [["qwen-image-2.1-viggle.safetensors", 1.0]]}));
        n["i"] = k.node("vae-encode", json!({"image": ["p1", 0], "vae": ["v", 0]}));
        set(n, "s", json!({"latent": ["i", 0], "denoise": 0.5}));
    }));
    l.push(k.case("a control network with a mask", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "qwen-image-2.1-fun-controlnet.safetensors", "image": ["p256", 0], "inpaint_image": ["p256", 0], "mask": ["k256", 0], "strength": 0.7, "start": 0.1, "end": 0.8}))));
}

fn moss(m: &Media, l: &mut Vec<Case>) {
    let k = kit("moss");
    for f in ["moss_edit", "aitk", "aitk_joint"] {
        l.push(k.case(&format!("pictures as {f}"), m, |n| {
            set(n, "e", json!({"vae": ["v", 0], "image_1": ["p128", 0], "image_2": ["p3", 0], "edit_format": f, "image_strength": 0.7, "negative": "x"}));
            set(n, "s", json!({"negative": ["e", 1]}));
        }));
    }
    for mode in ["自动", "角色", "mix"] {
        l.push(k.case(&format!("pictures by SnapRef, {mode}"), m, |n| {
            set(n, "m", json!({"loras": [["moss-snapref.safetensors", 0.9]]}));
            set(n, "e", json!({"vae": ["v", 0], "image_1": ["p256", 0], "image_2": ["p3", 0], "edit_format": "snapref", "ref_mode": mode, "image_strength": 0.7, "fidelity": 0.6, "negative": "x"}));
            set(n, "s", json!({"negative": ["e", 1]}));
        }));
    }
    let boxes = json!([{"label": "object", "caption": "a dog", "x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.8, "palette": "#1d3557, #f1faee"}, {"label": "text", "caption": "a sign", "text": "OPEN \"24\"", "x0": 0.5, "y0": 0.1, "x1": 0.9, "y1": 0.3}]);
    l.push(k.case("boxes", m, |n| set(n, "e", json!({"layout": boxes.clone(), "layout_meta": "poster, flat", "negpip": true}))));
    l.push(k.case("boxes and pictures", m, |n| set(n, "e", json!({"layout": boxes, "vae": ["v", 0], "image_1": ["p3", 0], "edit_format": "aitk"}))));
    l.push(k.case("maps", m, |n| {
        set(n, "m", json!({"loras": [["moss-control.safetensors", 1.0]]}));
        onto(n, k, "c", "map-control", json!({"color": ["p256", 0], "depth": ["p256", 0], "strength": 0.8, "start": 0.1, "end": 0.6}));
    }));
    l.push(k.case("maps without their LoRA", m, |n| onto(n, k, "c", "map-control", json!({"color": ["p256", 0]}))));
    l.push(k.case("a small control network", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "moss-lllite.safetensors", "image": ["p256", 0], "strength": 0.7}))));
    l.push(k.case("few steps", m, |n| set(n, "m", json!({"loras": [["moss_image_base_turbo_v1.1_fast.safetensors", 1.0]]}))));
    l.push(k.case("into Ideogram", m, |n| {
        let o = kit("ideogram");
        set(n, "l", json!({"width": 320, "height": 256}));
        n["m2"] = o.node("load-model", json!({"dit": o.dit}));
        n["t2"] = o.node("load-te", json!({}));
        n["e2"] = o.node("text-encode", json!({"te": ["t2", 0], "prompt": "the cat"}));
        n["s2"] = o.node("sample", json!({"model": ["m2", 0], "positive": ["e2", 0], "latent": ["s", 0], "seed": 9, "denoise": 0.5}));
        n["d"] = o.node("vae-decode", json!({"latent": ["s2", 0], "vae": ["v", 0]}));
    }));
}

fn krea(m: &Media, l: &mut Vec<Case>) {
    let k = kit("krea-turbo");
    let refs = |n: &mut Value, mode: &str| set(n, "e", json!({"vae": ["v", 0], "image_1": ["p128", 0], "image_2": ["p256", 0], "ref_mode": mode}));
    for mode in ["自动", "编辑", "编辑（缓存）", "ReID", "身份编辑", "仅文本编码器"] {
        l.push(k.case(&format!("pictures, {mode}"), m, |n| refs(n, mode)));
    }
    for lora in ["krea-style.safetensors", "krea2-reid.safetensors", "krea2-identity-edit.safetensors", "krea2-openpose.safetensors"] {
        l.push(k.case(&format!("pictures as {lora} has them"), m, |n| {
            refs(n, "自动");
            set(n, "m", json!({"loras": [[lora, 1.0]]}));
        }));
    }
    for (place, before) in [("旁边", "对齐画面"), ("仅内容", "旁边"), ("对齐画面", "仅内容")] {
        l.push(k.case(&format!("who it is, {place} and {before}"), m, |n| {
            refs(n, "身份编辑");
            set(n, "e", json!({"ref_position": place, "ref_position_before": before, "ref_boost": 2.0, "ref_boost_before": 0.5, "negative": "x"}));
            set(n, "s", json!({"negative": ["e", 1], "cfg": 3}));
        }));
    }
    l.push(k.case("the part of a picture that counts", m, |n| {
        refs(n, "身份编辑");
        onto(n, k, "q", "reference-mask", json!({"mask": ["k256", 0]}));
        set(n, "e", json!({"ref_boost": 3.0}));
    }));
    let over = |n: &mut Value, mode: &str, picture: &str, mask: &str| {
        n["i"] = k.node("vae-encode", json!({"image": [picture, 0], "vae": ["v", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["i", 0], "mask": [mask, 0], "mask_blur": 0}));
        set(n, "s", json!({"latent": ["w", 0]}));
        set(n, "e", json!({"vae": ["v", 0], "ref_mode": mode}));
    };
    l.push(k.case("a part painted", m, |n| over(n, "AnyPaint", "p256", "k256")));
    l.push(k.case("a part painted, by the LoRA", m, |n| {
        over(n, "自动", "p256", "k256");
        set(n, "m", json!({"loras": [["krea2-anypaint.safetensors", 1.0]]}));
    }));
    // (white all around, or on one side)
    let around = |x0: u32, y0: u32| image::RgbaImage::from_fn(256, 192, |x, y| image::Rgba(if (x0..x0 + 128).contains(&x) && (y0..y0 + 112).contains(&y) { [0, 0, 0, 255] } else { [255; 4] }));
    for (what, x0, y0) in [("around it, in two passes", 64, 48), ("on one side", 0, 80)] {
        let w = png(&around(x0, y0));
        l.push(k.case(what, m, |n| {
            n["white"] = json!({"type": "image", "inputs": {"data": w}});
            over(n, "扩图", "p256", "white");
            onto(n, k, "c", "control-net", json!({"control_net": "krea2-canny-control.safetensors", "image": ["p256", 0]}));
        }));
    }
    for net in ["krea2-canny-control.safetensors", "krea2-lllite.safetensors"] {
        l.push(k.case(&format!("a control network, {net}"), m, |n| onto(n, k, "c", "control-net", json!({"control_net": net, "image": ["p256", 0], "strength": 0.6, "end": 0.5}))));
    }
    l.push(k.case("few steps", m, |n| set(n, "m", json!({"loras": [["krea2_turbo_4step_rank_64_lora.safetensors", 1.0]]}))));
}

fn anima(m: &Media, l: &mut Vec<Case>) {
    let k = kit("anima");
    let refs = |n: &mut Value, more: Value| {
        set(n, "m", json!({"loras": [["anima-snapref.safetensors", 0.9], ["anima-style.safetensors", 0.5]]}));
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p256", 0], "image_2": ["p3", 0], "image_strength": 0.8, "fidelity": 0.5, "negative": "x"}));
        set(n, "e", more);
        set(n, "s", json!({"negative": ["e", 1]}));
    };
    for mode in ["角色和画风", "角色", "画风", "每张一个角色"] {
        l.push(k.case(&format!("pictures, {mode}"), m, |n| refs(n, json!({"ref_mode": mode}))));
    }
    l.push(k.case("pictures, each its own way", m, |n| refs(n, json!({"ref_mode": "每张不同", "ref_roles": "角色, 画风*0.5", "two_characters": false}))));
    l.push(k.case("pictures, each its own way, by name", m, |n| refs(n, json!({"ref_mode": "mix", "ref_roles": "角色, 画风*0.5"}))));
    l.push(k.case("pictures without their LoRA", m, |n| {
        refs(n, json!({}));
        set(n, "m", json!({"loras": []}));
    }));
    l.push(k.case("the connector as a LoRA", m, |n| {
        set(n, "m", json!({"loras": [["anima-connector.safetensors", 0.7], ["anima-style.safetensors", 0.5]]}));
        n["t2"] = k.node("load-te", json!({"te": "qwen35_4b.safetensors"}));
        set(n, "e", json!({"te2": ["t2", 0]}));
    }));
    l.push(k.case("few steps", m, |n| set(n, "m", json!({"loras": [["anima-turbo-lora.safetensors", 1.0]]}))));
    l.push(k.case("a control network with a mask", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "anima-lllite-inpaint.safetensors", "inpaint_image": ["p256", 0], "mask": ["k256", 0]}))));
    for net in ["anima-pose.safetensors", "anima-branch.safetensors"] {
        l.push(k.case(&format!("a control network, {net}"), m, |n| onto(n, k, "c", "control-net", json!({"control_net": net, "image": ["p256", 0], "strength": 0.6, "end": 0.5}))));
    }
    l.push(k.case("a VAE that makes transparency", m, |n| set(n, "v", json!({"vae": "qwen_image_layered_vae.safetensors"}))));
}

fn ideogram(m: &Media, l: &mut Vec<Case>) {
    let k = kit("ideogram");
    let boxes = json!([{"label": "object", "caption": "a dog", "x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.8}, {"label": "text", "caption": "a sign", "text": "OPEN", "palette": "#ff0000", "x0": 0.5, "y0": 0.1, "x1": 0.9, "y1": 0.3}]);
    l.push(k.case("boxes and colours", m, |n| set(n, "e", json!({"layout": boxes.clone(), "layout_meta": "poster", "layout_palette": "#1d3557, #f1faee"}))));
    l.push(k.case("a caption in JSON", m, |n| set(n, "e", json!({"prompt": "{\"objects\": [{\"name\": \"cat\"}], \"caption\": \"a cat\", \"style\": \"photo\"}"}))));
    l.push(k.case("an edit at its picture's size, nothing brought back", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p320", 0], "snapback": false}));
        n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
    }));
    l.push(k.case("what an edit left as it was", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p320", 0]}));
        n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
        n["d1"] = n["d"].take();
        n["d"] = k.node("keep-unedited", json!({"image": ["d1", 0], "reference": ["p320", 0], "mask": ["k320", 0], "change_threshold": 20, "feather": 10, "blur": 2, "shade_match": false}));
    }));
    l.push(k.case("boxes in an edit", m, |n| set(n, "e", json!({"vae": ["v", 0], "image_1": ["p320", 0], "layout": boxes}))));
    l.push(k.case("a pattern to read", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "ideogram-qr.safetensors", "image": ["p3", 0], "invert": true, "fade": true}))));
    l.push(k.case("a pattern to read, of its size", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "ideogram-qr.safetensors", "image": ["p320", 0], "invert": true, "fade": true}))));
    l.push(k.case("few steps", m, |n| set(n, "m", json!({"loras": [["ideogram46_turbo_4steps.safetensors", 1.0]]}))));
    l.push(k.case("fitted steps", m, |n| set(n, "s", json!({"sampler": "fitted_auto"}))));
}

fn zimage(m: &Media, l: &mut Vec<Case>) {
    let k = kit("z-base");
    l.push(k.case("few steps", m, |n| set(n, "m", json!({"loras": [["Z-Image-Fun-Lora-Distill-8-Steps-2603.safetensors", 1.0]]}))));
    l.push(k.case("a control network with a mask", m, |n| onto(n, k, "c", "control-net", json!({"control_net": "z-image-fun-controlnet.safetensors", "image": ["p256", 0], "inpaint_image": ["p256", 0], "mask": ["k256", 0]}))));
    l.push(k.case("two control networks", m, |n| {
        onto(n, k, "c", "control-net", json!({"control_net": "z-image-pose.safetensors", "image": ["p256", 0], "strength": 0.5}));
        onto(n, k, "c2", "control-net", json!({"control_net": "z-image-fun-controlnet.safetensors", "image": ["p256", 0], "start": 0.5}));
    }));
}

fn h3_image(m: &Media, l: &mut Vec<Case>) {
    let k = kit("h3-image");
    l.push(k.case("another number of steps", m, |n| set(n, "s", json!({"steps": 12, "shift": 9.0}))));
    l.push(k.case("a LoRA that says its steps", m, |n| set(n, "m", json!({"loras": [["h3_pdd.safetensors", 1.0]]}))));
    l.push(k.case("an embedding in the words", m, |n| set(n, "e", json!({"prompt": "a cat embedding:h3-look in the hat"}))));
    l.push(k.case("an edit, guided", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p256", 0], "negative": "x", "negpip": true}));
        set(n, "s", json!({"negative": ["e", 1], "cfg": 2}));
    }));
    l.push(k.case("larger than 2048 needs nothing", m, |n| set(n, "l", json!({"width": 2304, "height": 2048}))));
}

fn h3_video(m: &Media, l: &mut Vec<Case>) {
    let k = kit("h3-video");
    let r = kit("h3-ref");
    let guided = |n: &mut Value| {
        set(n, "e", json!({"negative": "x"}));
        set(n, "s", json!({"negative": ["e", 1], "cfg": 2.5}));
    };
    l.push(k.case("a first picture", m, |n| set(n, "e", json!({"vae": ["v", 0], "first_image": ["p128", 0]}))));
    l.push(k.case("a first and a last picture, guided", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p128", 0], "last_image": ["p128", 0]}));
        guided(n);
    }));
    l.push(k.case("a first picture and nothing of the size", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "first_image": ["p128", 0]}));
        n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
        set(n, "s", json!({"steps": 4}));
    }));
    l.push(r.case("references of every kind", m, |n| set(n, "e", json!({"vae": ["v", 0], "audio_vae": ["a", 0], "image_1": ["p128", 0], "image_2": ["p3", 0], "video_1": ["film", 0], "audio_1": ["sound", 0]}))));
    l.push(r.case("a picture and a sound, guided", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "image_1": ["p128", 0], "audio_1": ["long", 0]}));
        guided(n);
    }));
    l.push(k.case("a sound it follows", m, |n| set(n, "e", json!({"audio": ["sound", 0], "audio_vae": ["a", 0], "audio_strength": 0.3}))));
    l.push(k.case("as long as a sound", m, |n| {
        n["l2"] = k.node("empty-latent", json!({"width": 128, "height": 96, "length": 0}));
        n["y"] = k.node("vae-encode-audio", json!({"audio": ["long", 0], "audio_vae": ["a", 0], "latent": ["l2", 0]}));
        set(n, "s", json!({"latent": ["y", 0]}));
    }));
    l.push(k.case("moments", m, |n| {
        onto(n, k, "g", "key-frame", json!({"image": ["p128", 0], "time": 0.4}));
        onto(n, k, "g2", "key-frame", json!({"audio": ["sound", 0], "time": -0.5}));
    }));
    l.push(k.case("over a video", m, |n| {
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0]}));
        set(n, "s", json!({"latent": ["y", 0], "denoise": 0.5, "steps": 10}));
    }));
    l.push(k.case("a part of a video", m, |n| {
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "audio": ["sound", 0], "vae": ["v", 0], "audio_vae": ["a", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["y", 0], "mask": ["masks", 0]}));
        set(n, "s", json!({"latent": ["w", 0], "start_step": 2}));
    }));
    l.push(k.case("control networks", m, |n| {
        onto(n, k, "c", "control-net", json!({"control_net": "minimax_h3_pose_controlnet.safetensors", "image": ["p128", 0], "strength": 0.6}));
        onto(n, k, "c2", "control-net", json!({"control_net": "minimax_h3_fun_controlnet.safetensors", "mask": ["k128", 0], "inpaint_image": ["p128", 0], "end": 0.7}));
        set(n, "e", json!({"vae": ["v", 0]}));
    }));
    l.push(k.case("windows", m, |n| {
        set(n, "l", json!({"length": 56, "width": 288, "height": 256}));
        set(n, "s", json!({"window_frames": 39, "window_overlap": 17, "window_noise": false, "window_tile": 256, "window_tile_overlap": 32, "window_fuse": "linear"}));
    }));
    for lora in ["h3_hyperflow_lora.safetensors", "h3_fasth3_8step_lora.safetensors", "h3_pdd.safetensors"] {
        l.push(k.case(&format!("the schedule of {lora}"), m, |n| set(n, "m", json!({"loras": [[lora, 1.0]]}))));
    }
    l.push(k.case("a draft made larger by its model", m, |n| {
        n["u"] = k.node("latent-upscale", json!({"latent": ["s", 0], "upscaler": "minimax_h3_latent_upscaler_2d.safetensors", "sharpness": 2, "scale": 2}));
        n["s2"] = k.node("sample", json!({"model": ["m", 0], "positive": ["e", 0], "latent": ["u", 0], "seed": 8, "denoise": 0.4, "steps": 10}));
        set(n, "d", json!({"latent": ["s2", 0]}));
    }));
    l.push(k.case("made larger for the VAE", m, |n| {
        n["u"] = k.node("latent-upscale", json!({"latent": ["s", 0], "upscaler": "steppe-h3-video.safetensors", "frames": true, "window_frames": 56, "steps": 4}));
        set(n, "d", json!({"latent": ["u", 0]}));
    }));
    l.push(k.case("a video made larger for the VAE", m, |n| {
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0]}));
        n["u"] = k.node("latent-upscale", json!({"latent": ["y", 0], "upscaler": "steppe-h3-video.safetensors"}));
        set(n, "d", json!({"latent": ["u", 0]}));
    }));
    l.push(k.case("without its sound", m, |n| { n["d"]["inputs"].as_object_mut().unwrap().remove("audio_vae"); }));
    l.push(k.case("at another rate", m, |n| set(n, "d", json!({"fps": 12, "keep_pitch": false}))));
    l.push(k.case("its sound alone", m, |n| n["d"] = k.node("vae-decode-audio", json!({"latent": ["s", 0], "audio_vae": ["a", 0]}))));
}

fn ltx(m: &Media, l: &mut Vec<Case>) {
    let (k, dev) = (kit("ltx"), kit("ltx-dev"));
    let guided = |n: &mut Value| {
        set(n, "e", json!({"negative": "x"}));
        set(n, "s", json!({"negative": ["e", 1], "cfg": 3, "audio_cfg": 5}));
    };
    let large = |n: &mut Value| {
        set(n, "l", json!({"width": 256, "height": 256}));
        set(n, "s", json!({"latent_upscaler": UPSCALER}));
    };
    l.push(k.case("a first and a last picture", m, |n| set(n, "e", json!({"vae": ["v", 0], "first_image": ["p256", 0], "last_image": ["p256", 0]}))));
    l.push(k.case("a first picture and nothing of the size", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "first_image": ["p256", 0]}));
        n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
        set(n, "s", json!({"window": 2.5}));
    }));
    l.push(k.case("on from a video", m, |n| {
        set(n, "e", json!({"vae": ["v", 0], "audio_vae": ["a", 0], "video": ["film", 0]}));
        set(n, "l", json!({"length": 49}));
    }));
    l.push(k.case("a sound it follows", m, |n| {
        set(n, "e", json!({"audio": ["sound", 0], "audio_vae": ["a", 0]}));
        set(n, "s", json!({"streams": "仅画面"}));
    }));
    l.push(k.case("as long as the sound", m, |n| {
        set(n, "e", json!({"audio": ["long", 0], "audio_vae": ["a", 0], "vae": ["v", 0], "first_image": ["p256", 0]}));
        set(n, "l", json!({"length": 49}));
    }));
    l.push(k.case("references of a LoRA, half as large", m, |n| {
        set(n, "m", json!({"loras": [["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors", 1.0]]}));
        set(n, "e", json!({"vae": ["v", 0]}));
        n["ref"] = json!({"type": "image", "inputs": {"data": picture(128, 96, 9)}});
        onto(n, k, "g", "add-reference", json!({"reference": ["ref", 0], "strength": 0.8, "attention": 0.5, "twice": true}));
    }));
    l.push(k.case("people and a voice", m, |n| {
        set(n, "m", json!({"loras": [["msr-v2.safetensors", 1.0]]}));
        set(n, "e", json!({"vae": ["v", 0], "audio_vae": ["a", 0], "image_1": ["p256", 0], "image_2": ["p256", 0], "audio_1": ["sound", 0]}));
    }));
    l.push(k.case("a guide video", m, |n| {
        set(n, "m", json!({"loras": [["ltx-style.safetensors", 1.0]]}));
        set(n, "e", json!({"vae": ["v", 0], "video_1": ["film", 0]}));
    }));
    l.push(dev.case("who is heard", m, |n| {
        set(n, "e", json!({"audio_vae": ["a", 0]}));
        onto(n, dev, "g", "add-reference", json!({"reference": ["sound", 0], "identity": 3, "identity_start": 0.1, "identity_end": 0.8}));
        guided(n);
    }));
    l.push(k.case("moments", m, |n| {
        set(n, "e", json!({"vae": ["v", 0]}));
        for (id, more) in [("g", json!({"image": ["p256", 0], "time": 0.5, "strength": 0.7})), ("g2", json!({"image": ["film", 0], "time": 0.3, "place": "引导"})), ("g3", json!({"image": ["p256", 0], "time": -0.3, "place": "替换"}))] {
            onto(n, k, id, "key-frame", more);
        }
    }));
    for (what, more) in [("a video made anew", json!({})), ("its picture alone", json!({"part": "画面"})), ("its sound alone", json!({"part": "声音", "start": 0.3, "seconds": 0.5}))] {
        l.push(k.case(what, m, |n| {
            n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0], "part": "画面和声音"}));
            set(n, "y", more);
            set(n, "s", json!({"latent": ["y", 0], "denoise": 0.7}));
        }));
    }
    l.push(k.case("a part of a video, its sound another", m, |n| {
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0], "audio": ["long", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["y", 0], "mask": ["masks", 0]}));
        set(n, "s", json!({"latent": ["w", 0]}));
    }));
    l.push(k.case("a part of a video, the same in every frame", m, |n| {
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0], "audio": ["long", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["y", 0], "mask": ["k256", 0]}));
        set(n, "s", json!({"latent": ["w", 0]}));
    }));
    l.push(k.case("a part of a video painted by its LoRA, a mask that moves", m, |n| {
        set(n, "m", json!({"loras": [["ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", 1.0]]}));
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["y", 0], "mask": ["masks", 0]}));
        set(n, "s", json!({"latent": ["w", 0]}));
    }));
    l.push(k.case("a part of a video painted by its LoRA", m, |n| {
        set(n, "m", json!({"loras": [["ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", 1.0]]}));
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "audio_vae": ["a", 0]}));
        n["w"] = k.node("latent-mask", json!({"latent": ["y", 0], "mask": ["k256", 0]}));
        set(n, "s", json!({"latent": ["w", 0]}));
    }));
    l.push(k.case("around a video", m, |n| {
        set(n, "m", json!({"loras": [["ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", 1.0]]}));
        n["y"] = k.node("vae-encode-video", json!({"video": ["film", 0], "vae": ["v", 0], "wider": true, "width": 384, "height": 256}));
        set(n, "s", json!({"latent": ["y", 0]}));
    }));
    l.push(k.case("two stages", m, large));
    l.push(k.case("two stages and a first picture", m, |n| {
        large(n);
        n["l"]["inputs"].as_object_mut().unwrap().insert("height".into(), json!(192));
        set(n, "e", json!({"vae": ["v", 0], "first_image": ["p256", 0]}));
    }));
    l.push(dev.case("two stages, guided", m, |n| { large(n); guided(n); set(n, "s", json!({"refine_audio": true})); }));
    l.push(dev.case("two stages of the distillation LoRA", m, |n| { large(n); set(n, "s", json!({"cfg": 1})); }));
    l.push(k.case("all the detail there is", m, |n| { large(n); set(n, "s", json!({"fine_detail": true, "frame_rate_scale": "2"})); }));
    l.push(k.case("twice the size twice", m, |n| { large(n); set(n, "s", json!({"size_doublings": "2"})); }));
    l.push(k.case("tiles, slots", m, |n| { set(n, "s", json!({"tile": 256, "slots": 2, "decode_slots": true})); }));
    l.push(k.case("windows", m, |n| { set(n, "l", json!({"length": 121})); set(n, "s", json!({"window": 2.5})); }));
    l.push(k.case("as long as the words say", m, |n| { set(n, "l", json!({"length": 0})); }));
    l.push(k.case("sound alone", m, |n| {
        set(n, "s", json!({"streams": "仅声音"}));
        n["d"] = k.node("vae-decode-audio", json!({"latent": ["s", 0], "audio_vae": ["a", 0]}));
    }));
    l.push(k.case("at another rate", m, |n| { set(n, "e", json!({"fps": 30})); }));
    let hdr = |n: &mut Value| {
        set(n, "m", json!({"loras": [["ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors", 1.0]]}));
        set(n, "e", json!({"vae": ["v", 0], "video_1": ["film", 0]}));
    };
    l.push(k.case("HDR, and its frames", m, hdr));
    l.last_mut().unwrap().graph["outputs"] = json!([["d", 0], ["d", 1]]);
    l.push(k.case("HDR, steadier", m, |n| { hdr(n); set(n, "s", json!({"fine_detail": true, "hold_seams": true})); }));
    l.push(k.case("without its sound", m, |n| { n["d"]["inputs"].as_object_mut().unwrap().remove("audio_vae"); }));
    l.push(k.case("a LoRA whose sound is another", m, |n| set(n, "m", json!({"loras": [{"file": "ltx-style.safetensors", "strength": 1.0, "strength_sound": 0.4}]}))));
}

fn others(m: &Media, l: &mut Vec<Case>) {
    let mut up = |what: &str, inputs: Value, vae: &str| {
        let mut n = given(m);
        put(&mut n, json!({"m": {"type": "load-model", "family": "ksr", "inputs": {"dit": "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors"}}, "v": {"type": "load-vae", "family": "ksr", "inputs": {"vae": vae}},
            "u": {"type": "upscale", "family": "ksr", "inputs": {"model": ["m", 0], "vae": ["v", 0], "image": ["p3", 0]}}}));
        set(&mut n, "u", inputs);
        l.push(Case { name: format!("upscale: {what}"), graph: json!({"protocol": 1, "nodes": n, "outputs": [["u", 0]], "preview": true}), api: None });
    };
    up("as it is", json!({}), "ae.safetensors");
    up("four times, level 7", json!({"scale": "4", "creativity": 7, "seed": 3}), "");
    up("the same size, by its table", json!({"scale": "1", "t": 0.3, "overlap": 0.5}), "ae.safetensors");
    let k = kit("qwen");
    l.push(k.case("a picture through H.264", m, |n| {
        n["d1"] = n["d"].take();
        n["d"] = k.node("compress-image", json!({"image": ["d1", 0], "crf": 30}));
    }));
    let mut seg = |what: &str, inputs: Value, outputs: Value| {
        let mut n = given(m);
        put(&mut n, json!({"m": {"type": "load-vision", "inputs": {"model": "sam3.1_multiplex_fp16.safetensors"}}, "x": {"type": "segmentation", "inputs": {"model": ["m", 0]}}}));
        set(&mut n, "x", inputs);
        l.push(Case { name: format!("segmentation: {what}"), graph: json!({"protocol": 1, "nodes": n, "outputs": outputs, "preview": true}), api: None });
    };
    seg("words", json!({"image": ["p1", 0], "words": "cat, the dog"}), json!([["x", 0], ["x", 1], ["x", 2]]));
    seg("each its own", json!({"image": ["p1", 0], "words": "cat, the dog", "merge": false, "score": 0.3}), json!([["x", 0]]));
    seg("marks", json!({"image": ["p1", 0], "marks": [{"box": [0.1, 0.1, 0.6, 0.7], "object": 1}, {"x": 0.5, "y": 0.5, "object": 2}]}), json!([["x", 0]]));
    seg("examples", json!({"image": ["p1", 0], "marks": [{"box": [0.1, 0.1, 0.6, 0.7]}], "like": true}), json!([["x", 0]]));
    seg("a video", json!({"image": ["film", 0], "words": "cat"}), json!([["x", 0], ["x", 1], ["x", 2]]));
}

fn figures(m: &Media, l: &mut Vec<Case>) {
    let chain = |m: &Media| {
        let mut n = given(m);
        put(&mut n, json!({"m": {"type": "load-model", "family": "scail2", "inputs": {"dit": "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"}}, "t": {"type": "load-te", "family": "scail2", "inputs": {"te": "umt5_xxl_int8_convrot.safetensors"}},
            "v": {"type": "load-vae", "family": "scail2", "inputs": {"vae": "wan_2.1_vae.safetensors"}},
            "f": {"type": "move-figure", "family": "scail2", "inputs": {"model": ["m", 0], "te": ["t", 0], "vae": ["v", 0], "image": ["p256", 0], "video": ["film", 0], "mask": ["k256", 0], "mask_video": ["masks", 0], "prompt": "a cat walks", "seed": 5, "seconds": 0.9}}}));
        n
    };
    let mut case = |what: &str, protocol: u32, edit: &dyn Fn(&mut Value)| {
        let mut n = chain(m);
        edit(&mut n);
        if protocol == 0 {
            // (the runner's own: what it is given is looked for, cut and sized by itself)
            for id in ["film", "film2", "masks", "sound", "long"] {
                n[id]["inputs"].as_object_mut().unwrap().remove("kind");
            }
        }
        l.push(Case { name: format!("figure: {what}"), graph: json!({"protocol": protocol, "nodes": n, "outputs": [["f", 0]], "preview": true}), api: None });
    };
    let few = json!({"loras": [["Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors", 1.0]]});
    case("as it is", 1, &|_| {});
    case("few steps", 1, &|n| set(n, "m", few.clone()));
    case("in the figure's place", 1, &|n| set(n, "f", json!({"replace": true, "keep_background": false})));
    case("further pictures", 1, &|n| set(n, "f", json!({"image_2": ["p256", 0], "mask_2": ["k256", 0], "image_3": ["p256", 0], "mask_3": ["k256", 0], "figures": "1, 1"})));
    case("on from a video", 1, &|n| set(n, "f", json!({"before": ["film", 0]})));
    case("guided, its own schedule", 1, &|n| set(n, "f", json!({"cfg": 4, "negative": "x", "steps": 10, "shift": 5, "sampler": "euler", "scheduler": "karras", "guidance": "CFG-Zero*", "motion_strength": 0.8, "cfgs": "4, 4, 4, 1, 1, 1, 1, 1, 1, 1"})));
    case("windows", 1, &|n| set(n, "f", json!({"long": "上下文窗口", "overlap_frames": 20, "start": 0.2, "fps": 12})));
    case("segments joined", 1, &|n| set(n, "f", json!({"overlap_frames": 9, "join": "Lab", "cache_blocks": "0.1", "cache_steps": "0.2"})));
    case("faces once more", 1, &|n| set(n, "f", json!({"face_pass": true, "face_denoise": 0.4})));
    case("a LoRA for a part of it", 1, &|n| set(n, "m", json!({"loras": [{"file": "wan-style.safetensors", "strength": 0.7, "end": 0.5, "blocks": "0-9: 0.5"}]})));
    let bare = |n: &mut Value| {
        let o = n["f"]["inputs"].as_object_mut().unwrap();
        o.remove("mask");
        o.remove("mask_video");
    };
    case("found by itself", 0, &|n| bare(n));
    case("found by itself, two of them, larger", 0, &|n| { bare(n); set(n, "f", json!({"who": "cat, dog", "size": "720p", "image": ["p1", 0], "image_2": ["p2", 0]})); });
    case("found by itself, in its place", 0, &|n| { bare(n); set(n, "f", json!({"replace": true, "image": ["p1", 0]})); });
    case("another background", 0, &|n| { bare(n); set(n, "f", json!({"background": ["p3", 0]})); });
    case("faces found by itself", 0, &|n| { bare(n); set(n, "f", json!({"face_pass": true, "width": 256, "height": 192})); });
}

/// The runner's own nodes, for what the library's do not say: pictures that are sized, words that wait for the sampler, one condition for two samplers.
fn runners(m: &Media, l: &mut Vec<Case>) {
    let mut case = |what: &str, nodes: Value, outputs: Value| {
        let mut n = given(m);
        for id in ["film", "film2", "masks", "sound", "long"] {
            n[id]["inputs"].as_object_mut().unwrap().remove("kind");
        }
        put(&mut n, nodes);
        l.push(Case { name: format!("runner: {what}"), graph: json!({"nodes": n, "outputs": outputs, "preview": false}), api: None });
    };
    let loads = |k: &Kit| json!({"m": {"type": "load-model", "inputs": {"dit": k.dit}}, "t": {"type": "load-te", "inputs": {"te": k.te}}, "v": {"type": "load-vae", "inputs": {"vae": k.vae}}, "d": {"type": "vae-decode", "inputs": {"latent": ["s", 0], "vae": ["v", 0]}}});
    let with = |k: &Kit, more: Value| { let mut n = loads(k); put(&mut n, more); n };
    for (name, enc, more) in [
        ("qwen", "encode-qwen", json!({"image_1": ["p1", 0], "image_2": ["p2", 0], "resolution": 512})), ("qwen", "encode-qwen", json!({"image_1": ["p1", 0], "resolution": 0})),
        ("moss", "encode-moss", json!({"image_1": ["p1", 0], "image_2": ["p2", 0]})), ("moss", "encode-moss", json!({"image_1": ["p1", 0], "edit_format": "aitk", "color": ["p1", 0], "depth": ["p2", 0]})),
        ("ideogram", "encode-ideogram", json!({"image_1": ["p400", 0], "image_2": ["p450", 0]})), ("ideogram", "encode-ideogram", json!({"image_1": ["p400", 0], "resolution": 512})),
        ("krea-turbo", "encode-krea", json!({"image_1": ["p1", 0], "ref_mode": "identity", "ref_mask": ["k3", 0]})), ("krea-turbo", "encode-krea", json!({"image_1": ["p1", 0], "ref_mode": "reid", "resolution": 512})),
        ("z-turbo", "encode-zimage", json!({"image_1": ["p1", 0], "image_2": ["p2", 0], "resolution": 256})), ("h3-image", "encode-h3", json!({"image_1": ["p1", 0], "image_2": ["p2", 0]})),
    ] {
        let k = kit(name);
        let mut e = json!({"te": ["t", 0], "vae": ["v", 0], "prompt": "the cat", "negative": "x"});
        put(&mut e, more.clone());
        let mut n = with(k, json!({"e": {"type": enc, "inputs": e}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["e", 2], "seed": 1}}}));
        if enc == "encode-moss" {
            n["s"]["inputs"].as_object_mut().unwrap().remove("latent");
            set(&mut n, "m", json!({"loras": [["moss-control.safetensors", 1.0]]}));
        }
        if enc == "encode-zimage" {
            n["l"] = json!({"type": "empty-latent", "inputs": {"width": 256, "height": 256}});
            n["s"]["inputs"]["latent"] = json!(["l", 0]);
        }
        case(&format!("{enc} sizes what it is given: {}", more), n, json!([["d", 0]]));
    }
    // words alone, for whichever model samples; two samplers go by one condition
    for name in ["qwen", "moss", "krea-turbo", "anima", "anima-3.8b", "ideogram", "z-turbo", "h3-image"] {
        let k = kit(name);
        case(&format!("words alone, {name}, twice"), with(k, json!({
            "e": {"type": "clip-text", "inputs": {"te": ["t", 0], "prompt": WORDS, "negpip": true}}, "l": {"type": "empty-latent", "inputs": {"width": k.size.0, "height": k.size.1}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 1, "count": 2}}, "s2": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["s", 0], "seed": 2, "denoise": 0.5}},
            "d2": {"type": "vae-decode", "inputs": {"latent": ["s2", 0], "vae": ["v", 0]}},
        })), json!([["d", 0], ["d2", 0]]));
    }
    let k = kit("moss");
    case("settings on the model, a LoRA more, copies", with(k, json!({
        "a": {"type": "model-accel", "inputs": {"model": ["m", 0], "preset": "medium"}}, "b": {"type": "model-params", "inputs": {"model": ["a", 0], "slg_layers": [3, 4, 5], "slg_scale": 2.0, "slg_start": 0.1, "slg_end": 0.5, "shift": 4.0}},
        "c": {"type": "lora", "inputs": {"model": ["b", 0], "lora": "moss-style.safetensors", "strength": 0.5, "start": 0.1, "end": 0.5, "blocks": "1-2: 0.5"}},
        "e": {"type": "encode-moss", "inputs": {"te": ["t", 0], "prompt": "a cat", "negative": ""}}, "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192}}, "l2": {"type": "repeat-latent", "inputs": {"latent": ["l", 0], "amount": 3}},
        "s": {"type": "sample", "inputs": {"model": ["c", 0], "positive": ["e", 0], "negative": ["e", 1], "latent": ["l2", 0], "seed": 1, "cfg": 3.0}},
    })), json!([["d", 0]]));
    let k = kit("qwen");
    case("a picture through a VAE and back", with(k, json!({"s": {"type": "vae-encode", "inputs": {"image": ["p1", 0], "vae": ["v", 0]}}})), json!([["d", 0]]));
    case("a control picture of another size", with(k, json!({
        "e": {"type": "encode-qwen", "inputs": {"te": ["t", 0], "prompt": "a cat"}}, "c": {"type": "control-net", "inputs": {"positive": ["e", 0], "vae": ["v", 0], "control_net": "qwen-image-2.1-fun-controlnet.safetensors", "image": ["p1", 0], "inpaint_image": ["p2", 0], "mask": ["k3", 0]}},
        "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["c", 0], "latent": ["l", 0], "seed": 1}},
    })), json!([["d", 0]]));
    case("a mask of another size", with(k, json!({
        "e": {"type": "encode-qwen", "inputs": {"te": ["t", 0], "prompt": "a cat"}}, "i": {"type": "vae-encode", "inputs": {"image": ["p1", 0], "vae": ["v", 0]}}, "l": {"type": "latent-mask", "inputs": {"latent": ["i", 0], "mask": ["k3", 0]}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 1}},
    })), json!([["d", 0]]));
    let k = kit("h3-video");
    let film = |more: Value| { let mut n = with(k, json!({"e": {"type": "encode-h3", "inputs": {"te": ["t", 0], "prompt": "a cat"}}, "l": {"type": "empty-latent", "inputs": {"width": 128, "height": 96, "seconds": 1.0}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 1, "steps": 4}}})); put(&mut n, more); n };
    case("MiniMax H3, pictures of other sizes", film(json!({"e": {"type": "encode-h3", "inputs": {"te": ["t", 0], "prompt": "a cat", "first_image": ["p1", 0], "last_image": ["p2", 0]}}})), json!([["d", 1]]));
    case("MiniMax H3, references of other sizes", film(json!({"e": {"type": "encode-h3", "inputs": {"te": ["t", 0], "prompt": "a cat", "image_1": ["p1", 0], "video_1": ["film2", 0], "audio_1": ["sound", 0], "ref_size": "video"}}, "m": {"type": "load-model", "inputs": {"dit": "minimax_h3_ref2va_int8.safetensors"}}})), json!([["d", 1]]));
    case("MiniMax H3, a video of another size and a sound", film(json!({"l2": {"type": "start-h3", "inputs": {"video": ["film2", 0], "audio": ["sound", 0], "mask": ["k3", 0], "latent": ["l", 0], "audio_strength": 0.5}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["g", 0], "latent": ["l2", 0], "seed": 1, "steps": 4, "denoise": 0.6}},
        "g": {"type": "guide-h3", "inputs": {"positive": ["e", 0], "image": ["film2", 0], "time": 0.2}}})), json!([["d", 1]]));
    case("MiniMax H3 whole", with(k, json!({"d": {"type": "video-h3", "inputs": {"model": ["m", 0], "te": ["t", 0], "vae": ["v", 0], "prompt": "a cat", "width": 128, "height": 96, "seconds": 1, "steps": 4, "seed": 3}}})), json!([["d", 0]]));
    let k = kit("ltx");
    let film = |more: Value| { let mut n = with(k, json!({"e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a cat"}}, "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192, "seconds": 1.0}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 1}}})); put(&mut n, more); n };
    case("LTX, pictures of other sizes", film(json!({"e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a cat", "image_1": ["p1", 0], "last_image": ["p2", 0]}}})), json!([["d", 1]]));
    case("LTX, a clip and a guide of other sizes", film(json!({"g": {"type": "ltx-key", "inputs": {"conditioning": ["e", 0], "image": ["film2", 0], "start": 0.5}}, "g2": {"type": "ltx-reference", "inputs": {"conditioning": ["g", 0], "reference": ["film2", 0]}}, "g3": {"type": "ltx-reference", "inputs": {"conditioning": ["g2", 0], "reference": ["p1", 0]}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["g3", 0], "latent": ["l", 0], "seed": 1}}})), json!([["d", 1]]));
    case("LTX, a video of another size worked on", film(json!({"g": {"type": "ltx-edit", "inputs": {"conditioning": ["e", 0], "video": ["film2", 0], "mask": ["k3", 0], "start": 0.2, "seconds": 0.6}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["g", 0], "latent": ["l", 0], "seed": 1}}})), json!([["d", 1]]));
    case("LTX, nothing said but a guide", film(json!({"g2": {"type": "ltx-reference", "inputs": {"conditioning": ["e", 0], "reference": ["film2", 0]}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["g2", 0], "seed": 1}}})), json!([["d", 1]]));
    case("LTX, a sound that says how long", film(json!({"g": {"type": "ltx-sound", "inputs": {"conditioning": ["e", 0], "audio": ["long", 0]}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["g", 0], "seed": 1}}})), json!([["d", 1]]));
}

/// What cannot run says so, the same way.
fn refused(m: &Media, l: &mut Vec<Case>) {
    let k = kit("qwen");
    let mut case = |what: &str, k: &Kit, edit: &dyn Fn(&mut Value)| {
        let mut c = k.case(what, m, edit);
        c.name = format!("refused: {}", c.name);
        l.push(c);
    };
    case("no such model", k, &|n| set(n, "m", json!({"dit": "none.safetensors"})));
    case("a LoRA as a model", k, &|n| set(n, "m", json!({"dit": "qwen-style.safetensors"})));
    case("another family's text encoder", k, &|n| set(n, "t", json!({"te": "qwen3_4b_bf16.safetensors"})));
    case("another family's VAE", k, &|n| set(n, "v", json!({"vae": "ae.safetensors"})));
    case("another family's control network", k, &|n| onto(n, k, "c", "control-net", json!({"control_net": "z-image-fun-controlnet.safetensors", "image": ["p256", 0]})));
    case("a control network without its picture", k, &|n| onto(n, k, "c", "control-net", json!({"control_net": "qwen-image-2.1-fun-controlnet.safetensors"})));
    case("a control picture of another size", k, &|n| onto(n, k, "c", "control-net", json!({"control_net": "qwen-image-2.1-fun-controlnet.safetensors", "image": ["p1", 0]})));
    case("another family's LoRA", kit("h3-video"), &|n| set(n, "m", json!({"loras": [["krea-style.safetensors", 1.0]]})));
    case("another family's LoRA", kit("ltx"), &|n| set(n, "m", json!({"loras": [["krea-style.safetensors", 1.0]]})));
    case("a sampler there is not", k, &|n| set(n, "s", json!({"sampler": "nope"})));
    case("sigmas that go up", k, &|n| set(n, "s", json!({"sigmas": "0.5, 0.9"})));
    case("too large", k, &|n| set(n, "l", json!({"width": 9000})));
    case("too small for its sizes", kit("ideogram"), &|n| set(n, "l", json!({"width": 128, "height": 128})));
    case("nothing to say", kit("h3-video"), &|n| set(n, "e", json!({"prompt": " "})));
    case("a first picture for the model of references", kit("h3-ref"), &|n| set(n, "e", json!({"vae": ["v", 0], "first_image": ["p128", 0]})));
    case("nine steps of the distilled model", kit("ltx"), &|n| set(n, "s", json!({"steps": 9})));
    case("the latent of another model", k, &|n| {
        let o = kit("moss");
        n["m2"] = o.node("load-model", json!({"dit": o.dit}));
        n["t2"] = o.node("load-te", json!({}));
        n["e2"] = o.node("text-encode", json!({"te": ["t2", 0], "prompt": "the cat"}));
        n["s2"] = o.node("sample", json!({"model": ["m2", 0], "positive": ["e2", 0], "latent": ["s", 0], "seed": 9, "denoise": 0.5}));
        n["d"] = o.node("vae-decode", json!({"latent": ["s2", 0], "vae": ["v", 0]}));
    });
    case("the encoder of another model", k, &|n| n["e"] = json!({"type": "text-encode", "family": "moss", "inputs": {"te": ["t2", 0], "prompt": "x"}}));
    case("the condition of another model", k, &|n| {
        n["t2"] = json!({"type": "load-te", "family": "moss", "inputs": {}});
        n["e"] = json!({"type": "text-encode", "family": "moss", "inputs": {"te": ["t2", 0], "prompt": "x"}});
    });
    case("an empty latent decoded", k, &|n| set(n, "d", json!({"latent": ["l", 0]})));
    case("a mask on an empty latent", k, &|n| {
        n["w"] = k.node("latent-mask", json!({"latent": ["l", 0], "mask": ["k256", 0]}));
        set(n, "s", json!({"latent": ["w", 0]}));
    });
}

/// Requests of the inference API: (setup, request).
fn requests(m: &Media, l: &mut Vec<Case>) {
    // (`more`: LoRAs, which are on, or parts of the model besides)
    let mut case = |what: &str, k: &Kit, task: &str, more: Value, mut req: Value| {
        let mut set = json!({"dit": k.dit, "te": k.te, "vae": k.vae});
        let mut loras = Vec::new();
        match more {
            Value::Array(l) => loras = l,
            more => put(&mut set, more),
        }
        put(&mut req, json!({"seed": 7, "preview": true}));
        if req.get("loras").is_none() && !loras.is_empty() {
            req["loras"] = loras.iter().map(|f| (f.as_str().unwrap().to_owned(), json!(0.8))).collect::<Map<_, _>>().into();
        }
        l.push(Case { name: format!("API {}: {what}", k.name), graph: Value::Null, api: Some((json!({"task": task, "models": set, "loras": loras, "pe": ""}), req)) });
    };
    let (p1, p2, p256, p320, p400, p450, k256) = (picture(200, 150, 1), picture(96, 160, 2), picture(256, 192, 4), picture(320, 256, 5), picture(400, 300, 7), picture(450, 330, 8), mask(256, 192, (64, 48, 192, 160)));
    let own = |file: &str| json!([file]);
    for k in KITS.iter().filter(|k| !k.film()) {
        let mut case = |what: &str, k: &Kit, task: &str, models: Value, req: Value| if k.family != "h3" || !matches!(what, "pictures" | "sigmas" | "weights of words") { case(what, k, task, models, req) };
        let (w, h) = k.size;
        let words = json!({"prompt": WORDS});
        case("words", k, "text-to-image", json!({}), json!({"inputs": words, "width": w, "height": h}));
        case("words, all that can be said", k, "text-to-image", own(k.lora), json!({"inputs": {"prompt": WORDS, "negative_prompt": if matches!(k.family, "h3" | "ideogram") { "" } else { "x" }}, "aspect_ratio": "4:3", "resolution": 384, "steps": 6, "cfg": 3.5, "sampler": "euler", "scheduler": if matches!(k.family, "h3" | "ideogram") { "official" } else { "karras" }, "eta": 0.7,
            "guidance": "apg", "accel": "light", "precision": {"dit": {"a": "fp16"}}, "loras": {k.lora: {"strength": 0.5, "start": 0.1, "end": 0.6, "blocks": "0-3: 0.5"}}}));
        case("sigmas", k, "text-to-image", json!({}), json!({"inputs": words, "width": w, "height": h, "sigmas": [0.9, 0.5, 0.2]}));
        case("a part made anew", k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "init_image": p320, "mask": k256}, "width": w, "height": h, "denoise": 0.7, "params": if k.family == "h3" { json!({}) } else { json!({"mask_grow": 4, "mask_blur": 6}) }}));
        case("over a picture", k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "init_image": p450}, "denoise": 0.7, "resolution": 384}));
        case("pictures", k, "image-edit", json!({}), json!({"inputs": {"prompt": WORDS, "images": [p450, p400]}, "resolution": 256}));
        case("one picture, its size", k, "image-edit", json!({}), json!({"inputs": {"prompt": WORDS, "images": [p320]}, "resolution": 256}));
        case("regions, and larger", k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "regions": [{"prompt": "a dog", "box": [0.5, 0, 0.5, 1], "strength": 0.5, "feather": 0.1}]}, "width": w, "height": h, "upscale": {"scale": 2, "sharpness": 0.2}}));
        case("weights of words", k, "text-to-image", json!({}), json!({"inputs": words, "width": w, "height": h, "params": {"negpip": true}}));
    }
    for (name, net) in [("qwen", "qwen-image-2.1-fun-controlnet.safetensors"), ("z-base", "z-image-fun-controlnet.safetensors"), ("krea-turbo", "krea2-canny-control.safetensors"), ("anima", "anima-lllite-inpaint.safetensors"), ("anima", "anima-pose.safetensors"), ("moss", "moss-lllite.safetensors"), ("ideogram", "ideogram-qr.safetensors")] {
        let k = kit(name);
        case(&format!("control by {net}"), k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "controls": [{"control_net": net, "image": p1, "strength": 0.6, "end": 0.7}]}, "width": k.size.0, "height": k.size.1}));
        case(&format!("control and a mask by {net}"), k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "controls": [{"control_net": net, "image": p1, "inpaint_image": p256, "mask": k256}]}, "width": k.size.0, "height": k.size.1}));
    }
    let k = kit("moss");
    case("boxes", k, "layout", json!({}), json!({"inputs": {"prompt": "a poster", "layout": [{"label": "text", "caption": "a sign", "text": "OPEN", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.3}], "layout_meta": "flat"}, "width": 256, "height": 192}));
    case("maps", k, "control", own("moss-control.safetensors"), json!({"inputs": {"prompt": "x", "color_map": p1, "depth_map": p2}, "width": 256, "height": 192, "params": {"control_strength": 0.7, "slg_layers": [2, 3], "slg_scale": 1.5}}));
    for f in ["aitk", "aitk_joint"] {
        case(&format!("pictures as {f}"), k, "image-edit", json!({}), json!({"inputs": {"prompt": "x", "images": [p1, p2]}, "resolution": 256, "params": {"edit_format": f}}));
    }
    let k = kit("krea-turbo");
    for (mode, lora) in [("", "krea2-reid.safetensors"), ("identity", "krea-style.safetensors"), ("", "krea2-identity-edit.safetensors")] {
        case(&format!("pictures {mode} by {lora}"), k, "image-edit", own(lora), json!({"inputs": {"prompt": "x", "images": [p1, p256], "ref_mask": k256}, "resolution": 256, "params": {"ref_mode": mode, "ref_boost": if mode.is_empty() && lora.contains("reid") { 1.0 } else { 1.5 }}}));
    }
    let around = png(&image::RgbaImage::from_fn(256, 192, |x, y| image::Rgba(if (64..192).contains(&x) && (48..160).contains(&y) { [0, 0, 0, 255] } else { [255; 4] })));
    for lora in ["krea2-outpaint.safetensors", "krea2-anypaint.safetensors"] {
        case(&format!("a canvas by {lora}"), k, "text-to-image", own(lora), json!({"inputs": {"prompt": "x", "init_image": p256, "mask": if lora.contains("outpaint") { &around } else { &k256 }}, "width": 256, "height": 192}));
    }
    let k = kit("anima-3.8b");
    case("a second encoder", k, "text-to-image", json!({}), json!({"inputs": {"prompt": WORDS, "negative_prompt": "x"}, "width": 256, "height": 192, "cfg": 4}));
    let k = kit("anima");
    case("the connector as a LoRA", k, "text-to-image", own("anima-connector.safetensors"), json!({"inputs": {"prompt": WORDS}, "width": 256, "height": 192}));
    let k = kit("ideogram");
    case("an edit, nothing brought back", k, "image-edit", json!({}), json!({"inputs": {"prompt": "{\"caption\": \"a cat\"}", "images": [p320]}, "params": {"snapback": false}}));
    let k = kit("qwen");
    case("few steps by a LoRA", k, "text-to-image", own("qwen-image-2.1-viggle.safetensors"), json!({"inputs": {"prompt": "x"}, "width": 256, "height": 192, "steps": 9}));
    let (film, sound) = (&m.film, &m.sound);
    let k = kit("h3-video");
    case("words", k, "text-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "seconds": 1.0}, "width": 128, "height": 96}));
    case("words, its own shape", k, "text-to-video", own("h3_hyperflow_lora.safetensors"), json!({"inputs": {"prompt": "a cat", "seconds": 1.0}, "aspect_ratio": "1:1", "params": {"short_edge": 256}}));
    case("a first picture", k, "image-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "image": p256, "seconds": 1.0}, "width": 128, "height": 96}));
    case("moments, a control network, larger", k, "text-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "seconds": 1.0, "guides": [{"time": 0.5, "image": p256}], "controls": [{"control_net": "minimax_h3_pose_controlnet.safetensors", "image": p256}]}, "width": 128, "height": 96, "upscale": true}));
    case("references", kit("h3-ref"), "reference-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "images": [p1], "videos": [film], "audios": [sound], "seconds": 1.0}, "width": 128, "height": 96}));
    let k = kit("ltx");
    case("words", k, "text-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "seconds": 1.0}, "width": 256, "height": 192}));
    case("two stages, a first picture", k, "image-to-video", json!({"upscaler": UPSCALER}), json!({"inputs": {"prompt": "a cat", "image": p256, "seconds": 1.0}, "width": 256, "height": 256}));
    case("a video that is worked on", k, "text-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "video": film, "mask": k256, "seconds": 1.0}, "width": 256, "height": 192}));
    case("a sound, a last picture", k, "image-to-video", json!({}), json!({"inputs": {"prompt": "a cat", "image": p256, "last_image": p256, "audio": sound}, "width": 256, "height": 192}));
    case("guided", kit("ltx-dev"), "text-to-video", own("ltx-style.safetensors"), json!({"inputs": {"prompt": "a cat", "negative_prompt": "x", "seconds": 1.0}, "width": 256, "height": 192, "params": {"stg": 0.5}}));
    case("guided, two stages", kit("ltx-dev"), "text-to-video", json!({"upscaler": UPSCALER}), json!({"inputs": {"prompt": "a cat", "seconds": 1.0}, "width": 256, "height": 256, "params": {"refine_audio": true}}));
    let ksr = Kit { name: "ksr", family: "ksr", kind: "", dit: "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors", te: "", vae: "ae.safetensors", lora: "", size: (0, 0) };
    case("larger", &ksr, "upscale", json!({}), json!({"inputs": {"image": p1}, "params": {"scale": 2, "creativity": 3}}));
    case("larger by its table", &ksr, "upscale", json!({}), json!({"inputs": {"image": p1}, "params": {"scale": 4, "t": 0.2, "overlap": 0.4}}));
    let scail = Kit { name: "scail2", family: "scail2", kind: "", dit: "wan2.1_14B_SCAIL_2_int8_convrot.safetensors", te: "umt5_xxl_int8_convrot.safetensors", vae: "wan_2.1_vae.safetensors", lora: "wan-style.safetensors", size: (0, 0) };
    case("a figure", &scail, "figure-animation", own("wan-style.safetensors"), json!({"inputs": {"prompt": "a cat", "image": p256, "video": film, "masks": [k256], "mask_videos": [m.masks], "images": [p1], "seconds": 0.8}, "width": 256, "height": 192}));
    let q = kit("qwen");
    case("an upscaler that is none of its", q, "text-to-image", json!({}), json!({"inputs": {"prompt": "x"}, "width": 256, "height": 192, "upscale": true}));
    case("a parameter there is not", q, "text-to-image", json!({}), json!({"inputs": {"prompt": "x"}, "params": {"short_edge": 3}}));
    case("a negative prompt where there is none", kit("h3-image"), "text-to-image", json!({}), json!({"inputs": {"prompt": "x", "negative_prompt": "y"}}));
    case("a task it has not", q, "text-to-video", json!({}), json!({"inputs": {"prompt": "x"}}));
}

/// What is known of the files, and what a front end is told of the families.
pub(super) fn lists(rig: &Rig) -> String {
    let dirs = rig.app.inst().dirs();
    let mut out = String::from("== files\n");
    let kinds: Vec<String> = ["diffusion_models", "text_encoders", "vae", "loras", "vision_models", "latent_upscale_models", "controlnet"].map(str::to_owned).into();
    let all = crate::admin::models_json(&dirs, &kinds, None);
    for (kind, l) in all.as_object().unwrap().iter().filter(|(k, _)| kinds.contains(k)) {
        for e in l.as_array().unwrap() {
            let _ = writeln!(out, "{kind} {}", e.to_string().replace(&*rig.dir.to_string_lossy(), "DIR"));
        }
    }
    // Keep every field of the published picture nodes. Other installed plugins, their
    // module ids and their order in the library must not change a picture's record.
    let lib: Value = serde_json::from_str(&crate::nodes::library(true).text).unwrap();
    let mut nodes: Vec<_> = lib["nodes"].as_array().unwrap().iter().filter(|n| n["key"].as_str().is_some_and(crate::plugins::pictures::has)).collect();
    nodes.sort_by_key(|n| n["key"].as_str());
    let picture = json!({"nodes":nodes, "families":lib["families"]});
    let _ = writeln!(out, "== nodes\n{}", short(picture.to_string().as_bytes()));
    out += "== families\n";
    for f in crate::instance::FAMILIES {
        let _ = writeln!(out, "{f} {}", crate::instance::family_describe(f));
        for (what, first) in [("te", crate::models::te_first(&dirs, f)), ("vae", crate::models::vae_first(&dirs, f))] {
            let file = first.filter(|f| !f.0.is_empty()).map(|f| format!(" {}", f.0)).unwrap_or_default();
            let _ = writeln!(out, "  {what}{file}");
        }
    }
    for k in KITS {
        let mut i = rig.app.inst();
        i.models.dit = k.dit.into();
        i.task.kind = korat_pictures::instance::default_task(k.family).into();
        match crate::state::looked_at(&i) {
            Ok((s, r)) => { let _ = writeln!(out, "{} {}", k.name, crate::state::describe(&i, &s, &r, None).to_string().replace(&*rig.dir.to_string_lossy(), "DIR")); }
            Err(e) => { let _ = writeln!(out, "{} {e:#}", k.name); }
        }
    }
    out
}

/// Every option of every node of the library with every value that has a way of its own, one at a time, on every family.
pub(super) fn every_option(m: &Media) -> Vec<Case> {
    let lib: Value = serde_json::from_str(&crate::nodes::library(true).text).unwrap();
    let nodes: HashMap<&str, &Value> = lib["nodes"].as_array().unwrap().iter().filter_map(|n| Some((n["key"].as_str()?, n))).collect();
    let values = |o: &Value| -> Vec<Value> {
        let start = o.get("start").cloned().unwrap_or(Value::Null);
        match o["kind"].as_str().unwrap_or("") {
            "choice" => o["of"].as_array().cloned().unwrap_or_else(|| match o["key"].as_str().unwrap() {
                "sampler" => korat_pictures::instance::samplers("qwen").iter().map(|s| json!(s)).collect(),
                "scheduler" => korat_pictures::instance::schedulers("qwen").iter().map(|s| json!(s)).collect(),
                _ => Vec::new(),
            }).into_iter().filter(|v| *v != start).collect(),
            "toggle" => vec![json!(start != json!(true))],
            "int" | "float" => {
                let (a, b) = (o["min"].as_f64().unwrap_or(0.0), o["max"].as_f64().unwrap_or(1.0));
                let whole = o["kind"] == "int";
                [a, (a + b) / 2.0, b].into_iter().map(|v| if whole { json!(v as i64) } else { json!(v) }).filter(|v| v.as_f64() != start.as_f64()).collect()
            }
            _ => Vec::new(),
        }
    };
    let mut out = Vec::new();
    for k in KITS {
        for (id, more) in [("e", json!({})), ("e", json!({"vae": ["v", 0], "image_1": [if k.film() { "p128" } else { "p320" }, 0], "image_2": ["p3", 0], "negative": "x"})), ("s", json!({})), ("s", json!({"negative": ["e", 1], "cfg": 4})), ("d", json!({}))] {
            let ty = k.chain(m)[id]["type"].as_str().unwrap().to_owned();
            for o in nodes[ty.as_str()]["options"].as_array().into_iter().flatten() {
                let key = o["key"].as_str().unwrap();
                // (as large as a job may be: not what is looked at)
                for v in values(o).into_iter().filter(|v| !matches!(key, "width" | "height" | "length" | "batch_size") || v.as_f64().is_some_and(|v| v < 600.0)) {
                    out.push(k.case(&format!("{ty} {more} {key} = {v}"), m, |n| {
                        set(n, id, more.clone());
                        if id == "s" && more.get("negative").is_some() {
                            set(n, "e", json!({"negative": "x"}));
                        }
                        set(n, id, json!({key: v}));
                    }));
                }
            }
        }
        for (ty, base) in [("control-net", json!({"control_net": match k.family { "qwen" => "qwen-image-2.1-fun-controlnet.safetensors", "zimage" => "z-image-fun-controlnet.safetensors", "krea" => "krea2-lllite.safetensors", "anima" => "anima-pose.safetensors", "moss" => "moss-lllite.safetensors", "ideogram" => "ideogram-qr.safetensors", "h3v" => "minimax_h3_pose_controlnet.safetensors", _ => "none" }, "image": [match k.size { (320, _) => "p320", (128, _) => "p128", _ => "p256" }, 0]})),
            ("region-prompt", json!({"regions": [{"caption": "a dog", "x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 1.0}]})), ("key-frame", json!({"image": [match k.size { (128, _) => "p128", _ => "p256" }, 0]})), ("add-reference", json!({"reference": ["p256", 0]})), ("map-control", json!({"color": ["p256", 0]}))]
        {
            if ty == "map-control" && k.family != "moss" || matches!(ty, "key-frame") && !k.film() || ty == "add-reference" && k.family != "ltx25" || ty == "region-prompt" && k.film() || ty == "control-net" && k.family == "ltx25" {
                continue;
            }
            for o in nodes[ty]["options"].as_array().into_iter().flatten() {
                for v in values(o) {
                    out.push(k.case(&format!("{ty} {} = {v}", o["key"].as_str().unwrap()), m, |n| {
                        if ty == "map-control" { set(n, "m", json!({"loras": [["moss-control.safetensors", 1.0]]})); }
                        onto(n, k, "x", ty, base.clone());
                        set(n, "x", json!({o["key"].as_str().unwrap(): v}));
                    }));
                }
            }
        }
    }
    out
}
