"""Makes chat_seen.json: what the official processor (transformers) makes of conversations with pictures and videos, for
src/sight.rs.

    python chat_seen.py TEMPLATES OUT.json

TEMPLATES holds the chat templates of the repositories in SOURCES as <org>_<name>.jinja (all Apache-2.0), rendered on the day jinja.rs `wall` has in tests. The
tokenizer is made here: its tokens are bytes, then the special ones. Of the tokens of a prompt the runs of a picture's
are kept as one: korat-llm puts the rest in, `n` is the length with it."""
import datetime
import json
import os
import sys
import warnings

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")
import numpy as np
import transformers
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.utils import chat_template_utils as ctu
from transformers.video_utils import VideoMetadata

SOURCES = {  # huggingface.co repository: (revision, licence)
    "Qwen/Qwen3.5-9B": ("", "Apache-2.0"),
    "meta-models/Muse-Glimmer-1.5-30B": ("4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa", "Apache-2.0"),
    "meta-models/Muse-Glimmer-30B": ("1b461a261934254dc8f8a1cdce71687c72498b50", "Apache-2.0"),
}
QWEN = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
MUSE = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "<|image_start|>", "<|image_end|>", "<|patch|>", "<|video|>", "<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"]
SPECIAL = {"Qwen": QWEN, "meta-models": MUSE}
# what the processors and config.json name of them
NAMES = {
    "Qwen": {"image_token": "<|image_pad|>", "video_token": "<|video_pad|>", "vision_start_token": "<|vision_start|>", "vision_end_token": "<|vision_end|>"},
    "meta-models": {"image_token": "<|patch|>", "video_token": "<|video|>"},
}
TYPES = {  # model_type, the text model's, the vision encoder's; a tensor that says the encoder is there
    "Qwen/Qwen3.5-9B": ("qwen3_5", "qwen3_5_text", "qwen3_5", ["model.visual.patch_embed.proj.weight"]),
    "meta-models/Muse-Glimmer-1.5-30B": ("muse_glimmer", "muse_glimmer_text", "muse_glimmer_vision", ["model.vision_tower.patch_embedder.patch_embedding.weight"]),
    "meta-models/Muse-Glimmer-30B": ("muse_glimmer", "muse_glimmer_text", "muse_glimmer_vision", ["model.vision_tower.patch_embedder.patch_embedding.weight"]),
}

# (jinja.rs `wall` in tests)
class Clock(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.datetime(2026, 12, 24, 12, 0, 0)


ctu.datetime = Clock
TOOLS = [{"type": "function", "function": {"name": "look", "description": "Takes a picture", "parameters": {"type": "object", "properties": {"at": {"type": "string"}}, "required": ["at"]}}}]
I = lambda w, h: {"type": "image", "w": w, "h": h}
V = lambda w, h, n, fps: {"type": "video", "w": w, "h": h, "n": n, "fps": fps}
T = lambda t: {"type": "text", "text": t}
U = lambda *c: {"role": "user", "content": list(c)}
CALL = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "look", "arguments": {"at": "door"}}}]}
CONVERSATIONS = {
    "one": [U(I(300, 220), T("What is this?"))],
    "last": [U(T(" What is this? "), I(97, 410))],
    "turns": [{"role": "system", "content": " Be brief.\n"}, U(T("Compare "), I(1024, 768), T(" and\n"), I(1920, 1080), T(".  ")), {"role": "assistant", "content": "The first is smaller."}, U(T("And this?"), I(50, 64), I(1500, 90))],
    "texts": [U(T("One. "), T(" Two."), I(640, 480)), {"role": "assistant", "content": "Yes."}, {"role": "user", "content": "Sure?"}],
    "film": [U(T("A film "), V(120, 90, 5, 2.0), T(" what happens?"))],
    "films": [U(V(64, 48, 6, 24.0), I(200, 200), V(500, 300, 8, 0.75), T("Which one?"))],
    "mixed": [U(I(64, 64), I(600, 700), V(64, 48, 3, 1.0), T("and"), V(80, 48, 2, 30.0))],
    "words": [U(T("One."), T("Two."))],
    "called": [{"role": "user", "content": "Who is at the door?"}, CALL, {"role": "tool", "tool_call_id": "call_1", "name": "look", "content": [T("The door:"), I(320, 240)]}],
}
SAMPLES = [(1, 25.0), (3, 25.0), (20, 25.0), (40, 24.0), (77, 23.976), (100, 30.0), (240, 24.0), (301, 29.97), (750, 25.0), (751, 25.0), (1799, 59.94), (3000, 25.0), (4000, 30.0), (9001, 29.97), (30000, 24.0), (52000, 25.0), (90000, 25.0)]


def tokenizer(org):
    v = {c: i for i, c in enumerate(letters())}
    t = Tokenizer(models.BPE(v, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIAL[org]])
    bos, eos = SPECIAL[org][:2]
    return PreTrainedTokenizerFast(tokenizer_object=t, bos_token=bos, eos_token=eos, pad_token=bos, extra_special_tokens=NAMES[org])


def letters():
    own = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255]
    k, out = 256, []
    for b in range(256):
        out.append(chr(b) if b in own else chr(k))
        k += b not in own
    return out


def processor(repo, template):
    t = tokenizer(repo.split("/")[0])
    if "Muse" in repo:
        from transformers.models.muse_glimmer import image_processing_muse_glimmer as a, processing_muse_glimmer as d, video_processing_muse_glimmer as b
        own = files(repo)["processor_config.json"]
        # (transformers knows nothing of 1.5's `video_compression_ratio` 4: blocks of twice the side, one token each, which `merge_size` 4 comes to)
        film = {**own["video_processor"], "merge_size": 4 if "1.5" in repo else 2}
        film.pop("video_compression_ratio", None)
        return d.MuseGlimmerProcessor(image_processor=a.MuseGlimmerImageProcessor(**own["image_processor"]), video_processor=b.MuseGlimmerVideoProcessor(**film), tokenizer=t, chat_template=template)
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as a
    from transformers.models.qwen3_vl import processing_qwen3_vl as d, video_processing_qwen3_vl as b
    h = dict(patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    return d.Qwen3VLProcessor(a.Qwen2VLImageProcessor(size=dict(longest_edge=16777216, shortest_edge=65536), **h), t, b.Qwen3VLVideoProcessor(size=dict(longest_edge=25165824, shortest_edge=4096), **h), chat_template=template)


def files(repo):
    """the processor's numbers as the repositories have them (where they are not the classes' own)"""
    if "Muse" in repo:
        both = dict(patch_size=14, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=1)
        film = dict(max_video_frame_tokens=256, num_frames=600, video_compression_ratio=4) if "1.5" in repo else dict(max_video_frame_tokens=144, num_frames=96)
        return {"processor_config.json": {"image_processor": {**both, "max_image_tokens": 4096}, "video_processor": {**both, "fps": 2.0, "return_metadata": True, **film}}}
    return {"preprocessor_config.json": {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "merge_size": 2}, "video_preprocessor_config.json": {"size": {"longest_edge": 25165824, "shortest_edge": 4096}}}


def config(repo):
    org = repo.split("/")[0]
    mt, text, vision, names = TYPES[repo]
    ids = {s: 256 + i for i, s in enumerate(SPECIAL[org])}
    n = {k: ids[v] for k, v in NAMES[org].items()}
    c = {"model_type": mt, **{k + "_id": v for k, v in n.items()}, "eos_token_id": 257,
         "text_config": {"model_type": text, "hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 4096, "num_hidden_layers": 2, "vocab_size": 512, "max_position_embeddings": 32768, "hidden_act": "silu"},
         "vision_config": {"model_type": vision, "patch_size": 16}}
    if "Muse" in repo:
        c["vision_config"] = {"model_type": vision, "patch_size": 14, "merge_size": 2, "patch_temporal": 2, **({"use_ij_pos_encoding": True, "video_compression_ratio": 4} if "1.5" in repo else {})}
    return c, names


def one_each(ids, names, special):
    """runs of a placeholder as one token"""
    ph = {special.index(names[k]) + 256 for k in ("image_token", "video_token")}
    out, i = [], 0
    while i < len(ids):
        out.append(ids[i])
        i += 1
        while ids[i - 1] in ph and i < len(ids) and ids[i] == ids[i - 1]:
            i += 1
    return out


def main(folder, to):
    r = np.random.default_rng(1)
    all_ = {"made_by": f"chat_seen.py, transformers {transformers.__version__}", "tools": TOOLS, "conversations": CONVERSATIONS, "samples": SAMPLES, "models": []}
    for repo in SOURCES:
        org = repo.split("/")[0]
        template = open(os.path.join(folder, repo.replace("/", "_") + ".jinja"), encoding="utf-8").read()
        p = processor(repo, template)
        c, names = config(repo)
        m = {"name": repo, "special": SPECIAL[org], "template": template, "config": c, "names": names, "files": files(repo), "cases": [], "picks": []}
        for on, chat in CONVERSATIONS.items():
            bits = [b for x in chat if isinstance(x["content"], list) for b in x["content"]]
            pics = [r.integers(0, 256, (b["h"], b["w"], 3), np.uint8) for b in bits if b["type"] == "image"]
            films = [b for b in bits if b["type"] == "video"]
            kw = {}
            if pics:
                from PIL import Image
                kw["images"] = [Image.fromarray(x) for x in pics]
            if films:
                kw["videos"] = [r.integers(0, 256, (b["n"], b["h"], b["w"], 3), np.uint8) for b in films]
                kw["video_metadata"] = [VideoMetadata(total_num_frames=b["n"], fps=b["fps"], width=b["w"], height=b["h"], duration=b["n"] / b["fps"], frames_indices=list(range(b["n"]))) for b in films]
                kw["do_sample_frames"] = False
            try:
                text = p.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, tools=TOOLS if on == "called" else None)
                q = p(text=[text], **kw)
            except Exception as e:
                m["cases"].append({"on": on, "error": str(e)[:200]})
                print(repo, on, "refused:", str(e)[:100])
                continue
            ids = [int(x) for x in np.asarray(q["input_ids"][0]).tolist()]
            m["cases"].append({"on": on, "text": text, "ids": one_each(ids, NAMES[org], SPECIAL[org]), "n": len(ids)})
        for total, fps in SAMPLES:
            md = VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps)
            v = p.video_processor
            try:
                x = [int(i) for i in v.sample_frames(md, **({"temporal_patch_size": 2} if "Muse" in repo else {}))]
            except Exception as e:
                x = str(e)[:120]
            m["picks"].append(x)
        # how many tokens pictures and videos of many sizes come to (0: refused)
        one = lambda kw, tok: sum(int(x) for x in [np.asarray(p(text=[tok], **kw)["input_ids"][0]).size])
        tok = {"image": p.image_token, "video": p.video_token}
        g = np.random.default_rng(5)
        m["sizes"] = []
        # (Muse Glimmer: squares besides, where two grids are equally near)
        squares = [20 + 43 * k for k in range(60)] if "Muse" in repo else []
        for k in range(60 + len(squares)):
            film = k % 3 == 2
            w, h = (int(np.exp(g.uniform(np.log(12), np.log(700 if film else 2200)))) for _ in range(2)) if k < 60 else [squares[k - 60]] * 2
            n = int(g.integers(2, 8)) if film else 0
            try:
                if film:
                    md = VideoMetadata(total_num_frames=n, fps=1.0, width=w, height=h, duration=float(n), frames_indices=list(range(n)))
                    x = one(dict(videos=[np.zeros((n, h, w, 3), np.uint8)], video_metadata=[md], do_sample_frames=False), tok["video"])
                else:
                    from PIL import Image
                    x = one(dict(images=[Image.new("RGB", (w, h))]), tok["image"])
            except ValueError as e:
                x = 0
            m["sizes"].append([w, h, n, x])
        all_["models"].append(m)
        print(repo, len(m["cases"]), "conversations")
    with open(to, "w", encoding="utf-8") as f:
        json.dump(all_, f, ensure_ascii=False, separators=(",", ":"))


main(*sys.argv[1:3])
