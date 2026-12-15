"""End-to-end cases: the same files, size, steps, CFG and seed on ComfyUI and on korat-serve.

Graph settings follow ComfyUI's own templates (prompt enhancers off). Sampler: euler on both sides (the step cost
does not depend on it). korat runs at the precision ComfyUI runs the same files at (int8 files W8A8, 16-bit files
W16A16, GGUF dequantised to 16-bit activations); `prec` holds the per-stage overrides of korat's defaults.
"""
import os

PROMPTS = [
    "A red fox standing in fresh snow at the edge of a pine forest, early morning light, soft fog between the trees, "
    "detailed fur, shallow depth of field, photographed with a telephoto lens.",
    "A lighthouse on a rocky cliff at night during a storm, huge waves breaking below, the beam cutting through rain, "
    "dramatic clouds, cinematic wide shot.",
    "A bowl of ramen seen from above on a dark wooden table, soft-boiled egg, sliced pork, spring onions, nori, steam "
    "rising, studio lighting, food photography.",
    "Portrait of an old fisherman with a weathered face and a knitted cap, harbour in the background, warm late "
    "afternoon light, high detail, 85 mm lens.",
]
MOSS_NEG = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"

SHARED = "~/ComfyUI-Shared/models"
OWN = "~/MewfyUI-data/models"
GG = "~/ggd/dl"
# files kept elsewhere, linked into ComfyUI-style folders (env/setup_models.sh)
LINKS = "~/bench/models"
DIRS = {
    "diffusion_models": [f"{SHARED}/diffusion_models", f"{OWN}/diffusion_models", f"{LINKS}/diffusion_models", GG],
    "text_encoders": [f"{SHARED}/text_encoders", f"{OWN}/text_encoders", GG],
    "vae": [f"{SHARED}/vae", f"{OWN}/vae", GG],
    "upscale_models": [f"{OWN}/upscale_models"],
}

FAMILY = {  # family: (te, vae, size, steps, cfg)
    "qwen": ("qwen3vl_8b_int8_convrot.safetensors", "Qwen_Image_2.1_bf16-vae.safetensors", 1024, 25, 1.0),
    "moss": ("qwen3.5_9b_w4a8_gptq.safetensors", "flux2-vae_small.safetensors", 1024, 25, 2.5),
    "krea": ("qwen3vl_4b_bf16.safetensors", "qwen_image_vae.safetensors", 1024, 8, 1.0),
    "h3": ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax_h3_image_vae_fp16.safetensors", 2048, 6, 1.0),
    # text-to-video + audio: 832x480, 124 frames (~5 s at 24 fps), 8 steps (turbo merge, no CFG)
    "h3v": ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "Minimax_H3_fp16_VideoVae.safetensors", (832, 480), 8, 1.0),
    # ComfyUI's Ideogram 4.6 template: 12 steps, euler, no CFG (BasicGuider), magic prompt off (the text verbatim)
    "ideogram": ("qwen3vl_8b_int8_convrot.safetensors", "flux2-vae.safetensors", 1024, 12, 1.0),
}
IDEOGRAM_SCHEDULE = {"mu": 1.25, "std": 2.25, "alpha": 0.25}
H3V_AUDIO_VAE = "Minimax_H3_fp32_AudioVae.safetensors"
H3V_FRAMES = 124
A8 = {"a": "int8"}
CASES = [
    # id, family, dit, overrides
    ("qwen/int8", "qwen", "qwen_image_2.1_int8_convrot.safetensors", {"prec": {"te": A8}}),
    ("qwen/int4", "qwen", "qwen_image_2.1_int4_convrot.safetensors", {"prec": {"te": A8}}),
    ("qwen/bf16", "qwen", "Qwen_Image_2.1_bf16.safetensors", {"prec": {"te": A8}}),
    ("qwen/gguf-q4km", "qwen", "qwen-image-2.1-Q4_K_M.gguf", {"prec": {"te": A8}}),
    ("moss/int8", "moss", "moss_image_sft_int8_convrot.safetensors", {"prec": {"te": A8}}),
    ("moss/int4", "moss", "moss_image_sft_int4_convrot.safetensors", {"prec": {"te": A8}}),
    ("moss/bf16", "moss", "moss_image_sft_bf16.safetensors", {"prec": {"te": A8}}),
    ("krea/int8", "krea", "krea2_turbo_int8_convrot.safetensors", {"prec": {"te": {"w": "bf16", "a": "bf16"}}}),
    ("krea/bf16", "krea", "krea2_turbo_bf16.safetensors", {"prec": {"te": {"w": "bf16", "a": "bf16"}}}),
    ("krea/gguf-iq4xs", "krea", "krea2_turbo-iq4_xs.gguf", {"te": "qwen3vl_4b-iq4_xs.gguf", "prec": {}}),
    ("h3/int8-1024", "h3", "minimax_h3_image_pruned_int8_convrot.safetensors",
     {"size": 1024, "prec": {"te": A8, "dit": {"w": "int8", "a": "int8"}}}),
    ("h3/int8-2048", "h3", "minimax_h3_image_pruned_int8_convrot.safetensors",
     {"prec": {"te": A8, "dit": {"w": "int8", "a": "int8"}}}),
    ("h3/gguf-q3km-1024", "h3", "minimax_h3_image_pruned-Q3_K_M.gguf", {"size": 1024, "prec": {"te": A8}}),
    ("ideogram/int8", "ideogram", "ideogram_4.6_int8_convrot.safetensors", {"prec": {"te": A8}}),
    ("h3v/int8-480p-5s", "h3v",
     "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors",
     {"prec": {"te": A8, "dit": {"w": "int8", "a": "int8"}}}),
]
# not in ComfyUI: Kandinsky ImageSR 2.0 (Korat only)
SR_CASES = [
    ("ksr/int8-x4", "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", 4),
    ("ksr/int8-x2", "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", 2),
    ("ksr/bf16-x4", "Kandinsky-ImageSR-2.0-bf16.safetensors", 4),
]
SR_VAE = "kandinsky_imagesr2_flux1_vae.safetensors"


def spec(cid):
    for c in CASES:
        if c[0] == cid:
            cid, fam, dit, o = c
            te, vae, size, steps, cfg = FAMILY[fam]
            return dict(id=cid, family=fam, dit=dit, te=o.get("te", te), vae=vae, size=o.get("size", size),
                        steps=steps, cfg=cfg, prec=o.get("prec", {}))
    for cid2, dit, scale in SR_CASES:
        if cid2 == cid:
            return dict(id=cid, family="ksr", dit=dit, te=None, vae=SR_VAE, scale=scale, size=1024, prec={})
    raise KeyError(cid)


def all_ids(comfy=True):
    return [c[0] for c in CASES] + ([] if comfy else [c[0] for c in SR_CASES])


# ---- ComfyUI API graphs ----
def comfy_graph(s, prompt, seed, prefix):
    gguf = s["dit"].endswith(".gguf")
    g = {"1": ({"class_type": "LoaderGGUF", "inputs": {"gguf_name": s["dit"]}} if gguf else
               {"class_type": "UNETLoader", "inputs": {"unet_name": s["dit"], "weight_dtype": "default"}})}
    clip_type = {"qwen": "qwen_image", "moss": "moss_image", "krea": "krea2", "h3": "minimax", "h3v": "minimax",
                 "ideogram": "ideogram4"}[s["family"]]
    g["3"] = ({"class_type": "ClipLoaderGGUF", "inputs": {"clip_name": s["te"], "type": clip_type}}
              if s["te"].endswith(".gguf") else
              {"class_type": "CLIPLoader", "inputs": {"clip_name": s["te"], "type": clip_type, "device": "default"}})
    g["5"] = {"class_type": "VAELoader", "inputs": {"vae_name": s["vae"]}}
    w, h = s["size"] if isinstance(s["size"], tuple) else (s["size"], s["size"])
    model, pos, neg, lat = ["1", 0], None, None, None
    f = s["family"]
    if f == "qwen":
        g["2"] = {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}}
        model = ["2", 0]
        g["4"] = {"class_type": "TextEncodeQwenImage21",
                  "inputs": {"clip": ["3", 0], "prompt": prompt, "negative_prompt": "", "resolution": 1024}}
        pos, neg = ["4", 0], ["4", 1]
        g["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        lat = ["6", 0]
    elif f == "moss":
        g["4"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}}
        g["10"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": MOSS_NEG}}
        pos, neg = ["4", 0], ["10", 0]
        g["6"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        lat = ["6", 0]
    elif f == "krea":
        g["4"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}}
        g["10"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
        pos, neg = ["4", 0], ["10", 0]
        g["6"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        lat = ["6", 0]
    elif f == "h3":
        g["4"] = {"class_type": "MiniMaxH3ImageConditioning",
                  "inputs": {"clip": ["3", 0], "vae": ["5", 0], "prompt": prompt, "width": w, "height": h}}
        g["10"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
        pos, neg, lat = ["4", 0], ["10", 0], ["4", 1]
    elif f == "ideogram":  # the template's SamplerCustomAdvanced chain
        g["4"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}}
        g["6"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        g["20"] = {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["4", 0]}}
        g["21"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["22"] = {"class_type": "Ideogram4Scheduler", "inputs": {"steps": s["steps"], "width": w, "height": h,
                                                                 **IDEOGRAM_SCHEDULE}}
        g["23"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        g["7"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["23", 0], "guider": ["20", 0],
                                                                    "sampler": ["21", 0], "sigmas": ["22", 0],
                                                                    "latent_image": ["6", 0]}}
        g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["5", 0]}}
        g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
        return g
    elif f == "h3v":
        g["4"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["5", 0], "prompt": prompt,
                                                                   "width": w, "height": h, "length": H3V_FRAMES}}
        g["10"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
        pos, neg, lat = ["4", 0], ["10", 0], ["4", 1]
    g["7"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": s["steps"], "cfg": s["cfg"], "sampler_name": "euler",
        "scheduler": "simple", "positive": pos, "negative": neg, "latent_image": lat, "denoise": 1.0}}
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["5", 0]}}
    if f == "h3v":
        g["11"] = {"class_type": "VAELoader", "inputs": {"vae_name": H3V_AUDIO_VAE}}
        g["12"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["7", 0], "vae": ["11", 0]}}
        g["13"] = {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "audio": ["12", 0], "fps": 24}}
        g["9"] = {"class_type": "SaveVideo", "inputs": {"video": ["13", 0], "filename_prefix": prefix,
                                                        "format": "auto", "codec": "auto"}}
        return g
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return g


# ---- korat-serve serve (OpenAI images / videos API) ----
def korat_cmd(s, serve, port):
    """korat-serve serve <dit> with the case's text encoder and VAE as absolute paths (no folder lookup)."""
    def path(name, kind):
        p = resolve(name, kind)
        if not p:
            raise FileNotFoundError(f"{kind}/{name}")
        return p
    kind = "upscale_models" if s["family"] == "ksr" else "diffusion_models"
    cmd = [serve, "serve", path(s["dit"], kind), "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "bench",
           "--vae", path(s["vae"], "vae")]
    if s["te"]:
        cmd += ["--te", path(s["te"], "text_encoders")]
    if s["family"] == "h3v":
        cmd += ["--audio-vae", path(H3V_AUDIO_VAE, "vae")]
    for d in (SHARED, OWN):
        cmd += ["--model-dir", os.path.expanduser(d)]
    return cmd


def korat_request(s, prompt, seed, image_b64=None):
    """(endpoint, JSON body) of one generation."""
    if s["family"] == "ksr":
        return "/v1/images/edits", {"model": "bench", "image": "data:image/png;base64," + image_b64, "prompt": "",
                                    "params": {"scale": s["scale"]}, "seed": seed}
    w, h = s["size"] if isinstance(s["size"], tuple) else (s["size"], s["size"])
    r = {"model": "bench", "prompt": prompt, "size": f"{w}x{h}", "seed": seed, "accel": "off"}
    if s["family"] == "h3v":
        r.update(seconds=H3V_FRAMES / 24, steps=s["steps"])
        endpoint = "/v1/videos"
    else:
        endpoint = "/v1/images/generations"
    if s["family"] in ("qwen", "moss", "krea", "ideogram"):
        r.update(steps=s["steps"], cfg=s["cfg"], sampler="euler")
    if s["family"] == "moss":
        r["negative_prompt"] = MOSS_NEG
        r["params"] = {"uncond_skip": []}  # plain CFG, as the ComfyUI graph
    if s["family"] == "h3":
        r["params"] = {"min_area": s["size"]}  # generate at the requested size, as the ComfyUI graph
    if s["prec"]:
        r["precision"] = s["prec"]
    return endpoint, r


def resolve(name, kind):
    for d in DIRS[kind]:
        p = os.path.join(os.path.expanduser(d), name)
        if os.path.exists(p):
            return p
    return None
