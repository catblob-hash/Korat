# Service API (korat-serve)

Inference layer (the instance file's `listen`; also available on the loopback address): `GET /v1/models` (the front end's language model services first, then the DiTs and language models in the model folders), `POST /v1/generations`, `POST /v1/prompt-enhance`, `GET /v1/status` (queue, engine, batching statistics), and the OpenAI / Anthropic-compatible endpoints of [Serving](serving.md#instances). When the instance file sets `api_key`, requests on `listen` must carry `Authorization: Bearer <key>`. Without a key, web pages of other sites are refused (403): any page can send a request to an address its reader's machine reaches. Generation requests do not name a model. They run on the last switch queued before them. If there has been no switch yet (or that switch failed), they fail with an error.

Local layer (the instance file's `studio`; it listens only on the loopback address, is reached through an ssh tunnel, and has no key; requests must name it `localhost` or by a loopback address, and those of web pages are refused): `GET /studio/info` (the instance, each model family's parameters, model files, the id of its node library, whether files remember how they were made; `lacks`: `{"<plugin>": "<why>"}`, plugins a part of this backend waits for, `language` for everything to do with language models), `GET /studio/nodes` (the node library), `GET /studio/models`, `POST /studio/describe {setup}` (checks a set of models and describes what it accepts: the task's inputs, LoRAs, samplers / schedulers, precision options, parameter defaults and descriptions; does not switch), `POST /studio/switch {setup}` (queues a switch; the response is the switch result; `"async": true` returns an id immediately), `POST /studio/queue {"items": [{"switch": setup} | {"generate": request} | {"free": true}, …]}` (queues the whole batch in order with no other request in between, and returns each item's id; a front end that runs on another model sends `[switch, generate]`), `POST /studio/generations` (same as `/v1/generations`), `/studio/generations/{id}[/events|/content|/cancel]` (any item in the queue, switches included), `POST /studio/free` (queues "unload all models"), `POST /studio/compress {"kind", "name", "replace": false}` (queues compressing a model of the list `kind` of `/studio/models`, `"replace": true`: its original is deleted then; the answer is an id, whose events are `stage` with `"stage": "compress", "done", "all"` in bytes, then `done` with `files: [{"file", "bytes", "packed", "hash", "already"}]`; `/studio/info` says `"compress": true`; entries of `/studio/models` have `"compressible": true`, or `"compressed": true` and `"stored"`, the bytes on the drive), `POST /studio/prompt` (runs a workflow's generation nodes one by one, as ComfyUI does; `backend/src/graph.rs`; requires `"protocol": 1` and [library node keys](node-protocol.md); output files at `/studio/generations/{id}/files/{k}`), `GET` / `POST /studio/services` (below). `setup = {"task", "models": {"dit", "te", "vae", "audio_vae", "refiner", "lightvae", "wav2vec", "dit_low", "te_proj", "upscaler"}, "loras": [files…], "pe"}` (`dit_low`: the low-noise expert of a Wan 2.2 A14B pair, whose high-noise one is `dit`; LTX: `upscaler` = a latent upscaler, for a second stage, never filled in by itself; `te_proj` = the text projection's file). If the task or any model other than the DiT is missing, the backend fills it in for that family. A request's `loras` are referenced by file name. On the machine you can also run `korat-serve ctl <name> switch dit=<file> [task=…] [te=…] [vae=…] [lora=<file>]… [pe=<file>]`.

## Plugin updates

The plugin manager calls `GET /studio/plugins/index` for each instance. Its `versions` array lists compatible releases with their own `nodes`, `sources`, `bytes`, `sites` and `sha256`. Installed plugins provide `node_details` alongside the workflow keys in `nodes`. Send `{"do":"install","name":"pictures","version":"1.0.0"}` to `POST /studio/plugins` to select a particular compatible release. A selected version is checked again before installation. Omit `version` to get the newest compatible release.

`GET /studio/plugins/index?compact=1` omits repeated node data. Read `versions[].nodes` and fall back to the title for omitted English names. Add `&refresh=1` for a manual refresh. A stale catalog (`stale: true`) is available for browsing when the network fails. Install and update operations require a fresh catalog.

Where present, `preview` and `readme_sha256` identify a JPEG and a text excerpt under `catalog/<sha256>.jpg` and `catalog/<sha256>.txt`. Verify sizes and SHA-256 before use. `downloads` adds reported Wasm asset counters. If `downloads_partial` is true, at least one counter is unavailable. A missing total means no source reports a count.

`GET /studio/plugins/index` returns compatible releases, tags and source IDs. `GET /studio/plugins/updates` lists available upgrades. Submit `{"do":"update","name":"pictures","source":"github"}` to `POST /studio/plugins` for one plugin, or omit `name` to update all. Omit `source` for automatic selection. Track individual tasks through `GET /studio/downloads`.

<a id="store"></a>Every backend that reports `"store": true` in `/studio/info` can fetch plugins and model files (`backend/src/store.rs`). Instances without an engine can use plugin model files and skip engine compression.

- `GET /studio/plugins`: `{"folder", "plugins": [{"name", "file", "title", "version", "author", "licence", "home", "enabled", "sites", "module", "bytes", "nodes"}], "wrong": [{"file", "why"}], "nodes": the library's id, "off"}`. `GET /studio/plugins/index`: `{"plugins": [{"name", "title", "words", "author", "licence", "home", "official", "version", "bytes", "sites", "hashes"}]}`, the newest version of each that this backend runs (`needs`, the `api` it would take, where there is none).
- `GET /studio/plugins/updates`: `{"updates": [{"name", "version", "newer"}]}`, the plugins of which there is a newer version that runs with this backend and its kernel library. `POST /studio/plugins {"do": "update"}` without a `name` updates all of them: `{"tasks": [..]}`.
- `POST /studio/plugins {"do": "install" | "update" | "enable" | "disable" | "remove", "name"}`: a task. One that changes a plugin a job has nodes of waits until that job is over.
- `POST /studio/models/held {"sha256": ["…"]}`: `{"models": {"<sha256>": {"repo", "file", "bytes", "sha256", "licence", "noncommercial"}}}`, which of the models with these hashes (of the publishers' own files) can be fetched. `"original": true`: not a copy of Korat's but the publisher's own file (MiniMax H3, [why](node-protocol.md#the-models-it-knows)).
- `POST /studio/downloads {"model": {"name", "folder", "bytes", "sha256"}}`: a task that puts Korat's copy of that model into the model folder of that list, as `FILE.korat` (compressed models). The hash alone says which file comes; an address in the request counts for nothing, and a model Korat does not hold is refused (409). It goes on where it was after an interruption, and has its name once its own SHA-256 is right. A publisher's own file is compressed then: `"job"` in the task is the job of the queue that does it.
- `GET /studio/downloads`: `{"tasks": [{"id", "what": "model" | "install" | …, "name", "folder", "state", "got", "bytes", "error"}], "nodes": the library's id}`. `state` is `queued`, `running`, `waiting` (for a job to end), `done`, `stopped` or `failed`. Three files are fetched at once; how a task ended is told for ten minutes. `POST /studio/downloads/{id}/stop`.

Language model folders are the `llm` list of `/studio/models` (and of `/studio/info`'s `models`): `{"name", "folder", "dir", "bytes", "role": "llm", "format": the model_type}` and what the model can do, so that a front end offers no choice it does not have: `"thinks"` (it thinks before it answers), `"efforts"` (what `effort` can be: `["off", "low", "high", "xhigh"]`, `["low", "medium", "high", "xhigh"]` for Muse Glimmer, which always thinks, `["off", "high"]` for one that only thinks or not, only the steps the model's template knows, `[]` where there is nothing to choose), `"tools"` (it calls functions), `"ctx"` (the longest sequence it takes, in tokens), `"lossy"` (its speed-ups for `llm`), `"modalities"` (what it takes besides text: `[]`, or of `"image"`, `"video"`), `"tower"` (its pictures have an encoder of their own, whose precision is `vision.w` / `vision.a`), `"experts"` (it has routed experts, whose precision is `experts.w` / `experts.a`; `format` then ends in `(moe)` where the type's name does not say so), `"guesses"` (there where its next-token layer can guess ahead: so many tokens at most; `spec` of `llm`: `"off"`, `"mtp:2"`, left out: as many as pay) and `"kv_formats"` (there where there is a choice: what keys and values can be kept in, `kv.w` of `precision`, the default first: NemoChonk `["fp8", "bf16"]`, Muse Glimmer, Qwen3.5 to 3.8 and Qwen3-Next `["bf16", "int4", "nvfp4"]`), `"kv_places"` (there where they can lie elsewhere: `["vram", "ram"]`, `kv` of `llm`). A GGUF file has the pictures and videos of its `modalities` from an `mmproj-*.gguf` in its folder. A GGUF file (its folder is then the file itself in `dir`) also has `"w"` and `"a"`: the weight and activation types it can be loaded in beside the default, the file's own blocks with activations of 16 bits (`"w": []`: weights of one to two bits, no others). One `korat-llm` does not run has `"error"` with the reason in place of these; it is listed, and fails when used. The language model files of `text_encoders` (`"pe": true`) have `"thinks"` and `"efforts"` too. A backend of before 1.1 says none of it.

Text generation in the graph of `POST /studio/prompt`: `text-gen {te, prompt, system, image_1 .. image_4, images, video, args}`, `te` from `load-llm {model, loras, args}`; its outputs are the thinking and the reply. `args` is a line of options as on a command line (the table in `backend/src/llm_params.rs`): the loader's has all of them (`"--dense int8/bf16 --ctx 65536 --spec mtp:3 --temp 0.7"`), a text generation's those of an answer (`"--temp 0.7 --top-k 20"`), which go before the loader's; one that is not known, or that the model has nothing for, is an error. Without `--seed` a prompt sent again is answered anew, unless the temperature is 0. The model can come from a `load-te` too, and the options can be fields of `text-gen` as well, before which `args` goes: `effort, thinking_budget, max_tokens, temperature, top_p, top_k, seed, schema, regex, choices, precision, llm`. `schema` (a JSON schema), `regex` or `choices` (one a line) is what the reply is held to, `thinking_budget` the most tokens of thinking; adapters go into `llm.loras` by their files (`[[file, strength], ..]` or `{"file", "strength", "merged"}`): one that is not merged changes its strength without loading the model again. Item i of each of `image_1` .. `image_4` goes with prompt i (the shorter lists begin again); `images` goes whole with every prompt; one `video` with all of them. A model that does not take one of them is an error. `precision` has `dense`, `experts`, `head` and `vision` (`{"vision.w": "int8", "vision.a": "int8"}`).

Language model services (`/studio/info` says `"services": true`): what a front end offers under a name. `POST /studio/services {"services": [{"name", "model", "args", "llm", "rounding", "ctx", "precision", "effort", "max_tokens", "temperature", "top_p", "top_k"}]}` sets the whole set: `model` is a language model folder or a single file with its output head, as `/studio/models` lists them (missing: the first that runs); `args` is a line of options as a language model's loader has it: how the model is started, and what a request gets that does not say (`--ctx`: the longest conversation); it goes before the fields that say the same; `ctx` is the longest conversation in tokens (default 65536, and no more than the model takes); `precision` / `llm` are the same as a text generation node's, and `llm` takes more ([below](#options-of-a-language-model)); `rounding: true` lets its kernels round otherwise than by default (Precision); the rest are the defaults of requests that do not say. The answer (and `GET /studio/services`) lists them: `{"id", "root": model, "max_model_len", "vision", "input_modalities", "loaded", "busy": generations queued or running}`, or `{"id", "error"}` for one that does not go. The set is run-time state: an instance starts with none, and its front end sends its own when it connects. The [chat endpoints](serving.md#language-models) answer for a service when `model` is its name, or when the header `X-Korat-Service` names it (percent-encoded; whatever `model` says). Requests wait their turn in the instance's queue; the model loads with the first of them, and generations on the same model run together.

#### Options of a language model

Keys of `llm` beside the speed-ups, each an option of the engine that is given at load (another value loads the model again):

| Key | |
| --- | --- |
| `spec` | guesses at the next tokens: `auto` (the default: as many as pay, measured as it runs), `off`, `mtp:1` to `mtp:7`; `dflash`, `dflash:1` to `dflash:7` (Muse Glimmer's: `dflash:15`): a DFlash 2 drafter beside the model or named by `spec_file`; without effect on a model that has neither |
| `spec_file` | the layer in a file of its own (`mtp-*.gguf`), or a DFlash 2 drafter (folder or `dflash-*.gguf`). A language model's description lists the drafters found for it: `"drafters": [{"name", "path", "guesses"}]` (`guesses`: the most one of them guesses at a time) |
| `loras` | `[{"name", "path", "strength", "merged"}]`: PEFT folders or GGUF adapters; `{"file", "strength", "merged"}` or `[file, strength]` for one of the `loras` folder. `strength` is that of requests which say nothing (without `name`, or with `"merged": true`, the adapter is put into the weights at load; those that change routed experts or whole tensors, and DoRA, go only so); a request chooses by `model` or `lora` ([Serving](serving.md#adapters)) |
| `kv` | `vram` or `ram`: where the K / V of Qwen4 and Qwen3.8-Flash-Next lie (others ignore it) |

The endpoints of a language model: `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `GET` and `DELETE /v1/responses/{id}`; the last 64 are kept in memory), `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`, `/detokenize`, `/infill`. Fields and forms: [Serving](serving.md#language-models).

`POST /v1/generations`:

```json
{
  "model": "moss",
  "inputs": {"prompt": "…", "negative_prompt": "…", "images": ["data:image/png;base64,…"]},
  "width": 1024, "height": 1024,
  "steps": 30, "sampler": "euler", "scheduler": "official",
  "seed": 42, "cfg": 3.0,
  "precision": {"te": {"w": "int8", "a": "bf16"}, "dit": {"w": "auto", "a": "int8"}, "attn": "bf16"},
  "loras": {"edit": true, "dmd": {"enabled": true, "strength": 0.8}},
  "accel": "medium",
  "params": {"shift": 5.0, "uncond_skip": [22], "edit_format": "moss_edit"}
}
```

- `loras`: by the name the setup gives each: `true`, `false`, a strength, or `{"enabled", "strength", "start", "end", "blocks"}`: `start` and `end` the part of the schedule it works in (0 to 1; the picture models), `blocks` strengths a block (`"0-9: 0.5, 10: 0"`, or a number for every block).
- Without `width` / `height`, the size comes from the area `resolution`², from `aspect_ratio` ("16:9"), or from the aspect ratio of the last reference image. `scheduler` is one of the same list for every family that takes one: `official` (the default: the family's own official schedule — Qwen-Image's flow-match, MOSS-Image's training grid, Krea 2's, Ideogram 4.6's logit-normal, Z-Image's; LTX's is the distilled models' 8 fixed levels, whatever else asks for another number of steps is refused), or ComfyUI's `simple`, `normal`, `sgm_uniform`, `beta`, `karras`, `exponential`, `linear_quadratic`, `beta57`, `ddim_uniform`, `kl_optimal`, `bong_tangent` over the family's shift (Ideogram 4.6 has only `official`). `sampler` is one of the family's `samplers` in `/studio/describe`: `official` is the solver its own code runs. Ideogram 4.6 lists five of its own, `fitted_6`, `fitted_5`, `fitted_4`, `fitted_auto`, `fitted_edit`: so many of its 12 steps (steps, scheduler and sigmas are then the sampler's), with the numbers of `ComfyUI-Ideogram46-FastUpscale/weights.json` beside a LoRA or in `loras`. The per-family names of before (`flowmatch`, `moss`, `krea`, `ideogram`) are read as `official`. `sigmas` (a list decreasing from ≤1; a trailing 0 is added automatically) replaces `scheduler` + `steps`: each value is one step. The graph Sampler's `sigmas` input is text, written `0.9, 0.6, 0.3` (commas between the values). Omitting `seed` = random (the response carries the actual seed). `precision` can list only the stages to change. `accel` is lossy acceleration (a preset name or an object, see Lossy acceleration; off by default). LoRAs not mentioned in `loras` are off. `params` are model family parameters (the keys are in `params` of `/studio/describe`). Inputs that do not fit the task, unknown parameters and unknown LoRAs are rejected directly with 400.
- Image-to-image / inpainting (Qwen-Image, MOSS-Image, Krea 2, Ideogram 4.6, Anima, Z-Image; `features.img2img` / `features.inpaint` in `/studio/describe`): `inputs.init_image` is the start image. `inputs.mask` is the mask (white = repaint, black = keep; the RGB mean × alpha is used; `init_image` must be given too). The top-level `denoise` is in (0, 1] (default 1: start from pure noise; 0.3 changes only a little). Without a width / height / aspect ratio, the output follows the start image's aspect ratio (area `resolution`²). The start image and the mask are both scaled to the output size. With `denoise` < 1, the last `steps` steps of a `steps / denoise`-step schedule are run (ComfyUI's denoise). If `sigmas` is given, it is followed as is. The mask is averaged per latent block (16×16 pixels). At every step, the kept region enters the model as the start image noised to the current noise level, and leaves as the start image's latent (ComfyUI's KSamplerX0Inpaint). At the end of sampling, the kept region is the start image's latent. Family parameters: `mask_grow` (pixels, grows the mask, negative values shrink it, default 0), `mask_blur` (pixels, Gaussian feathering, σ = mask_blur / 2, default 8), `mask_composite` (default true: after decoding, the original pixels are pasted back into the kept region using the feathered mask, so the kept region is pixel-identical to the original). When inpainting with an image-editing model, the same image is also put into `images` as a reference image, so the model sees the context it is editing.
- ControlNets (Qwen-Image 2.1, Z-Image, MOSS-Image, Anima, Ideogram 4.6, `features.controlnet`; Krea 2's control LoRAs, one at a time; ControlNet-LLLite files, led by the picture alone, without a VAE): `inputs.controls = [{"control_net": file, "image", "inpaint_image", "mask", "strength": 1, "start": 0, "end": 1, "invert", "fade"}]`, up to three. `control_net` is a file of the `controlnet` or `model_patches` folder (kind `controlnet` in `/studio/models`; Krea 2's may lie in `loras`), `image` the control picture, `inpaint_image` with `mask` (white = made anew) the picture whose part is redrawn; at least one of the two. `start`, `end`: the part of the schedule it works in. `invert`, `fade` (Ideogram's QR net): dark and light change places; the strength falls over its steps. In a graph: `control-net {positive, vae, image, inpaint_image, mask, control_net, strength, start, end}`, a conditioning in and out; `lora {.., start, end, blocks}` (`blocks`: strengths a block, `"0-9: 0.5, 10: 0"`).
- Krea 2 with `inputs.images` (task `image-edit`): for LoRAs that read pictures, see Krea 2; `params.ref_mode`, `ref_boost`, `ref_boost_before`, `ref_position`, `ref_position_before`, and `inputs.ref_mask`.
- `guidance` (with `cfg` above 1; every picture model, MiniMax H3, SCAIL-2): `"zero_star"`, `"apg"`, or `{"kind": "cfg" | "zero_star" | "apg", "zero_steps": 1, "eta", "momentum", "threshold", "rescale": 0..1, "norm": true}`: CFG-Zero*, Adaptive Projected Guidance, the guided result at the conditional one's deviation or length. A graph's `sample` takes the same object.
- Steps and CFG left out follow the model file and the LoRAs that are on (few-step files: their own sigmas too, while `scheduler` is `official`).
- `inputs.regions`: `[{"prompt", "box": [x, y, width, height], "strength", "feather", "start", "end"}]` in parts of the picture, or `{"list", "base": 0.5, "mode": "attention" | "prediction"}`: prompts for parts of the picture (every picture model; `features.regions`).
- `upscale`: `true`, or `{"upscaler": file, "scale": 2 | 4, "sharpness", "steps", ...}`: the latent made larger before it is decoded; the answer has the larger picture. The setup's `models.upscaler` names the file (then every job does it, but where `upscale` is `false`); without a name the first that fits is taken. With MiniMax H3's videos (Steppe-H3-Video): `"frames": true` for 48 pictures a second (`"scale": 1`: that alone), `window_frames` for long ones. `params.negpip` (every picture model but Ideogram 4.6): words of negative weight are taken off the picture; but for Anima, whose `(word:1.3)` always counts, it makes the other weights count too.
- Response: `{"id", "data": [{"b64_json", "mime_type": "image/png" | "video/mp4", "width", "height"}], "seed", "params", "timings"}`. The `parameters` text chunk in the PNG holds the full actual parameters.
- `"stream": true`: SSE, with events `queued` / `started` / `stage` / `step` (with a latent preview PNG when `"preview": true`) / `done` (the same response as above) / `error` / `cancelled`.
- `"async": true`: returns `{"id"}` immediately. `GET /v1/generations/{id}` (status or result; kept for 10 minutes after completion), `/events` (SSE; replays the existing events first), `/content` (the raw image / video; `?index=1` and on: a request's further pictures), `POST …/cancel`. A dropped connection does not cancel the request. A cancel is answered with `"cancel": "done"` (it had not started, or is over) or `"requested"`: it ends wherever it is, while it reads its inputs, in the engine, while it writes the file. An engine that goes on after a cancel and says nothing for five minutes is ended; the next job starts a new one.
- `POST /v1/prompt-enhance` (when the switch included a `pe`; also queued): `{"prompt", "images", "system_prompt", "temperature", …, "stream"}`. Streaming events: `started` / `delta` / `done`.

### SCAIL-2

`POST /v1/generations` for SCAIL-2 (`plugins/official/picture-and-video/src/scail.rs`): `task` is `figure-animation`. `/studio/describe` lists the inputs and parameters; what it does not take is refused.

- `inputs` besides `prompt`: `image`, `video`; `images` (up to 5 more: further people, other views, the scene), `background`, `before` (a video that is gone on from), `negative_prompt`, `masks` and `mask_videos` (white on black, one a figure, or one in the model's colours). Pictures and videos are base64 (a data URL is fine).
- `params`: `size` (`480p` or `720p`, whose shape is the picture's), `replace`, `who`, `people`, `keep_background`, `fps`, `start`, `motion_strength`, `motion_start`, `motion_end`, `long` (`segments`, `windows`), `segment_frames`, `overlap_frames`, `join` (`none`, `mean`, `lab`), `anchor_steps`, `anchor_strength`, `face_pass`, `face_denoise` (the answer's `params.faces` says what was done with each figure); also `width` and `height`, `scheduler`, `accel`. `seconds` cuts the video short.
- In the graph of `POST /studio/prompt`: `move-figure {model, te, vae, image, video, mask, mask_video, image_2 … image_6, mask_2 … mask_6, background, before, prompt, negative, size, steps, cfg, sampler, scheduler, sigmas, seed, and the params above}` with one output, the video. `model` is a `load-model`'s; `te` and `vae` may be left out.

### MiniMax H3 with pictures, videos and sounds

Which file takes what (`plugins/official/picture-and-video/src/h3.rs`); base64 as above.

| `task` | `inputs` besides `prompt` and `seconds` |
| --- | --- |
| `image-to-video` | `image` (the first picture), `last_image`, or both |
| `reference-to-video` | `images` (up to 9), `videos` (3), `audios` (3), 12 in all |

With each of them, and with words alone:

| `inputs` | |
| --- | --- |
| `video` (`mask`: a picture or a `data:video/…`) | a video to start from; `denoise` says how much of it is made anew, with a mask its white part alone |
| `audio` | a sound the video follows; `params.audio_strength` 0 … 1: how much of it is made anew |
| `guides` | `[{time, image \| video, audio}]`: what stands at a second of the video, below 0 from its end |
| `controls` | `[{control_net, image \| video, mask \| mask_video, inpaint_image \| inpaint_video, strength, start, end}]` |
| `negative_prompt` | with `cfg` other than 1 |

`params`: `ref_size` `own` / `video`; `window_frames`, `window_overlap`, `window_fuse` (`pyramid`, `flat`, `linear`), `window_noise`, `window_tile`, `window_tile_overlap`. `sampler` other than `official` works for both models.

In a graph: `encode-h3 {te, prompt, vae, audio_vae, first_image, last_image, image_1 … image_9, video_1 … video_3, audio_1 … audio_3, ref_size}`; `vae` and `audio_vae` may be left out (the first in the folders). On its output `guide-h3 {positive, image, audio, time}` and `control-net {positive, control_net, image, mask, inpaint_image, strength, start, end}`, one behind the other. To start from: `vae-encode {vae, audio_vae, image, audio}` with a video, `latent-mask {latent, mask}`, `start-h3 {latent, video, audio, audio_vae, mask, upscaler, scale, sharpness, audio_strength, long}` (`long`: as long as the sound, where nothing else says how long). `sample` takes the window parameters, `denoise`, `start_step`, `negative` with `cfg`. `vae-decode {latent, vae, audio_vae, silent}` makes the video (`audio_vae` left out: the first in the folders; `silent`: without sound), `vae-decode-audio {latent, audio_vae}` a WAV of its sound alone. Both take LTX's latents, too; LTX follows a sound with `ltx-sound {conditioning, audio, audio_vae}`.

Every encoder (`encode-..`), `ltx-key`, `ltx-reference`, `ltx-edit`, `guide-h3`, `control-net`, `moss-control`, `move-figure`, `latent-mask`, `region`, `snapback` and `vae-encode` (a video) take `exact` (false; the app's nodes set it): pictures and videos are read as they are, whole cells of their own pixels, and one that has to be of the video's size and is not is refused, as is a mask that is not as large as what it is for; without it they are scaled, cut and limited as each model's makers do, which is what requests with a `task` get. `compress-image {image, crf}` (18) is a picture through one frame of H.264 and back.

MiniMax-H3-Image edits with `task` `image-edit` and `inputs.images` (up to 16; without a size: the first one's); in a graph `encode-h3 {te, prompt, vae, image_1 … image_16}`, whose third output is the latent of that size. `inputs.init_image` with `mask` and `denoise`, and `negative_prompt` with `cfg`, as for the other image models.

`steps` 0, the default, is automatic for both models: what a distilled LoRA or the file says, else the model's own number. `params.shift` for the image model: 0 is its own schedule. LoRAs as for the image models.

### LTX in two stages

`setup.models.upscaler` (in a graph the `sample` node's `latent_upscaler`) adds the second stage. `params.refine_audio` (the node's `refine_audio`): the undistilled model's second stage makes the sound anew, too. LoRAs go into `setup.loras` and a request's `loras` ({file: strength}), as for the image models; the distillation LoRA is found by itself.


## Vision

`POST /v1/vision` runs a vision model (on the instance's `listen` address, with its key). It waits in the same queue as everything else and needs no switch: the request names its model, which is loaded when its turn comes and stays until something needs the memory. The models and their limits are in Models.

```json
{"task": "segment", "model": "sam3/model.safetensors", "images": ["<base64 or data URL>"], "words": "a cat, a red car", "merge": false}
```

| Field | For | Meaning |
| --- | --- | --- |
| `task` | | `segment` |
| `model` | | a file of the `vision_models` folder as `GET /v1/vision/models` lists it; missing: the first that fits |
| `video` | all | base64 or a data URL, any file ffmpeg reads (one that holds its pictures and sound: no playlists) |
| `images` | all | base64 or data URLs, instead of a video. A picture may have 268 million pixels (16384 x 16384), those of a request together four times that |
| `words` | segment | what to find: a text (phrases with commas or line breaks between them) or a list of phrases, 8 at most |
| `marks` | segment | objects pointed at: `{"x", "y"}` or `{"box": [x0, y0, x1, y1]}`, places from 0 to 1 of the picture; `object`: which one it belongs to (1), `keep`: false = not this, `frame`: of a video, from 0 |
| `like` | segment | the boxes are examples: everything like them is found (pictures only) |
| `merge` | segment | true: one mask for all objects; false: one each |
| `overlay` | segment | the picture or the video with the masks on it too |
| `score` | segment | the least score of an object found by words (0.5) |
| `precision` | | `{"w", "a"}` of the model |
| `stream`, `async` | | server-sent events as for generations; or an id at once |

- Response: `{"id", "status", "data": [{"file", "mime_type", "ext", "bytes", "width", "height", "b64_json"}]}`. `segment` gives the masks as 8-bit grey PNGs (of a video: MP4s), then the overlays, and `found`, for each picture or the video `{"width", "height", "objects": [{"object", "score", "box": [x0, y0, x1, y1], "words" | "mark"}]}` (a video's: `first` and `last` frame instead of the box, and `boxes`, each object's on each frame). Nothing found is an empty mask, not an error.
- With `async` or `stream`, `GET /v1/generations/{id}` has the state and, when it is done, the same result without the bytes, `GET /v1/generations/{id}/events` the events, `GET /v1/vision/{id}/files/{file}` a file, and `POST /v1/generations/{id}/cancel` stops it.
- `GET /v1/vision/models`: `data`, the vision models in the model folders (`name`, `role`, `family`, `kind`, `format`, `bytes`), and `official`, the publishers' files with their addresses, sizes and licences. Nothing is downloaded.
- `POST /v1/vision/video` with a video as the body gives `{"id", "width", "height", "frames", "fps"}`, and `GET /v1/vision/video/{id}/{frame}` a frame of it as a PNG: to look at what `marks` are set on. The last two videos are kept.
- In the graph of `POST /studio/prompt` (`/studio/info` says `"vision": true`) the same is `load-vision {model, precision}`, `vision-segment {model, image, video, words, marks, like, merge, score}` (outputs: masks, mask videos, JSON, overlays). An `output` event of a file has its `mime_type` and `ext`.

## Speech

`POST /v1/audio/speech` reads a text aloud (on the instance's `listen` address, with its key). It is OpenAI's call, so its clients work, with what the models have beyond it as further fields. It waits in the same queue as everything else and needs no switch: the request names its model, which is loaded when its turn comes and stays until something needs the memory. The models and their limits are in Models: OmniVoice, Qwen3-TTS, VoxCPM, Drama 3, Kokoro and Chatterbox.

```json
{"model": "OmniVoice", "input": "The meeting is at three.", "ref_audio": "<base64 or data URL>", "ref_text": "The words said in it.", "language": "en", "response_format": "wav"}
```

```json
{"model": "VoxCPM2", "input": "Alice: Did you hear that?\nBob (whispering): Hear what? [pause 1]\nAlice: That.",
 "voices": ["Alice", {"name": "Bob", "voice": "an old man, hoarse"}], "normalize": true}
```

Fields every model takes:

| Field | Meaning |
| --- | --- |
| `model` | a file or a folder of `speech_models` as `GET /v1/audio/models` lists it; missing: the first |
| `input` | the text; `[pause 1.5]`, `<break time="500ms"/>` are silences |
| `voice` | a [kept voice's](#voices) name, or what the model knows: OmniVoice attributes, separated by commas (`"female, young adult, british accent"`); Qwen3-TTS CustomVoice one of its voices (`"Vivian"`); VoxCPM2, Drama 3 and Qwen3-TTS VoiceDesign a description. Kokoro: one of its voices, or OpenAI's names. Several put together: `"Vivian(2)+Serena(1)"` (Qwen3-TTS: named voices, kept recordings; Kokoro: its voices). `auto` or missing: the model's choice, where it has one |
| `instructions` | how it is to be spoken (`"very happy"`): Qwen3-TTS 1.7B CustomVoice, VoxCPM2, Drama 3; more attributes for OmniVoice; the voice for VoiceDesign |
| `ref_audio`, `ref_text` | a recording of the voice to follow (base64 or a data URL, anything ffmpeg reads, 60 seconds at most, 3 to 10 are best; for OmniVoice also a voice its own code saved, `.pt`, with its words in it) and the words said in it; or two lists: several recordings of one voice. OmniVoice and VoxCPM 1.5 / 0.5B need the words; Qwen3-TTS Base and VoxCPM2 can do without and follow more closely with them |
| `prompt_audio`, `prompt_text` | VoxCPM2: another recording, and its words, which the speech goes on from in its manner |
| `voices` | instead of the fields above: 1 to 32 voices for a script, each a name (of a kept voice, or one the model has) or an object of `name`, `voice`, `instructions`, `ref_audio`, `ref_text`, `language`, `prompt_audio`, `prompt_text`, and for Drama 3 `codes` in place of `ref_audio` (ten books by frames, or their base64). The text's lines begin with their names: `Alice: ..`, `[Alice] ..`, `Alice (sad): ..`; a voice without a name is `Speaker 1:` |
| `language` | a code or an English name (`en`, `Cantonese`); missing: the model finds out. VoxCPM only writes numbers by it |
| `speed`, `duration` | 1 = the model's pace; or how many seconds the speech shall take, which leaves the speed out |
| `normalize` | dates, money, units, telephone numbers and other numbers as words (false) |
| `piece`, `pause` | seconds of a piece of a long text (by the model; 0: never cut); of silence between lines and pieces (0.25) |
| `script` | false: names in the text are text |
| `sample_rate` | 8000 to 192000 (the model's: 24000, VoxCPM2 48000, 1.5 44100, 0.5B 16000, Drama 3 44100) |
| `seed` | random |
| `loras` | `[{"name", "strength"}]` of the folder `loras`, or names |
| `precision` | `{"w", "a"}` of the model |
| `response_format` | `mp3` (as OpenAI's), `opus`, `aac`, `flac`, `wav`, `pcm` (16-bit, mono) |
| `stream_format` | the sound while it is spoken: `sse`, events `speech.audio.delta` (`audio`: base64 of 16-bit samples, `sample_rate`) and `speech.audio.done` (`duration`, `segments`); `audio` with `response_format` `pcm`, the bare samples. For Qwen3-TTS, VoxCPM and Drama 3 they are the samples of the whole sound; OmniVoice makes pieces of some seconds. Not with a `duration` the model cannot be told |
| `stream`, `async` | server-sent events as for generations; or an id at once |

Fields of one model (`takes` in `GET /v1/audio/models` lists them; one a model does not take is refused):

| Model | Field | Meaning |
| --- | --- | --- |
| OmniVoice | `steps`, `guidance`, `t_shift`, `layer_penalty`, `position_temperature`, `class_temperature` | 32, 2, 0.1, 5, 5, 0 |
| | `clean`, `trim`, `denoise` | the reference's long silences cut and its text ended with a mark; long silences of the answer cut; the reference's noise not copied (all true) |
| | `fade`, `pad` | seconds at both ends (0.1, 0.1) |
| Qwen3-TTS | `temperature`, `top_k`, `top_p`, `repetition_penalty` | 0.9, 50, 1, 1.05 (the first three for all sixteen codes of a frame) |
| | `sub_temperature`, `sub_top_k`, `sub_top_p` | of the last fifteen codes, where they are to differ |
| | `text_first` | the whole text in front of the sound (true; false for Base) |
| VoxCPM | `steps`, `guidance` | 10, 2 |
| | `tries`, `ratio`, `min_seconds` | a sound `ratio` (6) times as long as its text suggests is made again, `tries` (3) in all; the least it takes |
| Qwen3-TTS, VoxCPM | `max_seconds`, `voice_only`, `denoise` | the most a line takes; the voice of a recording without its manner (its words left out); its noise taken out first by ZipEnhancer (all off) |
| Chatterbox | `exaggeration`, `guidance`, `min_p` | 0.5, 0.5, 0.05 (not Turbo and Nano) |
| | `temperature`, `top_p`, `top_k`, `repetition_penalty`, `steps` | 0.8, 1, 0, 1.2, 10 (Turbo and Nano 0.8, 0.95, 1000, 1.2, 2) |
| | `denoise` | the recording's noise taken out first by ZipEnhancer (false) |
| Drama 3 | `scene` | the scene in words; voices without a recording are its characters, `voice` says what each is like |
| | `lines` | every line a sound of its own (false; the answer is the first, with `async` all files) |
| | `look_ahead` | a long text in small pieces that each know the next one (false) |
| | `previous_takes` | takes before this one, `[{"input", "codes" \| "audio"}]`, the oldest first; `instructions` is then a note on them |
| | `mend` | `{"audio", "from", "to"}`: these seconds of a recording made anew; `input` is all it then says |
| | `sampling`, `temperature`, `top_p`, `top_k`, `epsilon_cutoff` | `omni` (default), `fish`, `reference`, `reference_ras`; each has numbers of its own (1, 0.9, 0; first codes less likely than the last do not come) |
| | `max_seconds` | the most a piece takes |

Names of other servers are understood: `cfg_weight` (Chatterbox), `x_vector_only_mode`, `non_streaming_mode`, `max_new_tokens` (Qwen3-TTS's frames, 12.5 a second), `cfg_value`, `inference_timesteps`, `num_step`, `guidance_scale`, `retry_badcase_max_times` ..; `task_type` is read off the model.

- Response: the sound itself, with its content type and `x-audio-sample-rate`, `x-audio-channels`, `x-audio-duration-seconds`; whole, but for `stream_format`.
- With `async` or `stream`, `GET /v1/generations/{id}` has the state and, when it is done, the files (`data`: `file`, `mime_type`, `ext`, `bytes`, `seconds`, `seed`, `segments`: `start`, `end`, `text`, `speaker` of every line, of Kokoro in English also `words` with `text`, `start`, `end`; of Drama 3 also `codes`, and `cut` where the sound came to its last frame without an end), `GET /v1/audio/speech/{id}/files/{file}` gives one, `POST /v1/generations/{id}/cancel` stops the job.
- `POST /v1/audio/speech/batch`: `items`, 1 to 64 texts or objects of the fields above, and beside them what holds for all (`model`, `precision`, `loras` only there; `response_format`: `wav`). The answer has them all: `results` (`index`, `status`, `audio_data` in base64, `media_type`, `duration`, `sample_rate`, `seed`, `segments`, or `error`), `total`, `succeeded`, `failed`. Items that differ in their text and voice alone are spoken side by side.
- `POST /v1/audio/speech/changes` (Chatterbox): what is said in `source` (a recording, base64 or a data URL, at most 300 seconds) in the voice of `ref_audio`, of a kept `voice`, or the one the model comes with. `model`, `steps`, `seed`, `denoise`, `response_format` as above. In the graph: `change-voice {model, source, audio | voice | voice_1, steps, seed, denoise}`.
- `GET /v1/audio/models`: `data`, what is in the model folders (`role`: `speech`, `speech_codec` or `denoiser`; `takes`); `official`, the publisher's files with their address, size and licence (nothing is downloaded); `languages` (`id`, `name`) and `voice_attributes`, by kind, in English and Chinese, are OmniVoice's. `/studio/models` says what each model can do (`can`: `reference`, `traits`, `describe`, `told`, `ahead` whether it goes on from another recording, `voices`, `languages`, `takes`, `streams`; of a model that hears `languages` it can be told, `auto` whether it finds out, `times`, `context`, `translate`, `live` whether it hears while the sound comes in, `delays` its choices in milliseconds).
- In the graph of `POST /studio/prompt` (`/studio/info` says `"speech": true`): `load-speech {model, loras, precision}` (`loras`: `[[file, strength], ..]`); `voice {name, audio, ref_text, voice, instructions, language, prompt_audio, prompt_text, kept}` (`audio` a list: recordings of one voice; `kept`: a kept voice, which the other fields change); `keep-voice {voice, name}` (its output: the name); `speak {model, text, voice_1 .. voice_32, or audio, ref_text, voice, instructions, language; speed, duration, normalize, script, piece, pause, sample_rate, seed, and what the model takes}` with two outputs, a WAV for each text and its lines' times as an SRT file (texts, references and voices are lists, the shorter goes round; Qwen3-TTS and VoxCPM speak them all at once); `sound-file {sound, format}`.

### Speech of a text that is still being written

`GET /v1/audio/speech/stream` is a WebSocket: text goes in as it comes, a language model's answer for instance, and sound comes back piece by piece. The messages are those of SGLang-Omni and vLLM-Omni, so their clients work.

| To the server | |
| --- | --- |
| `{"type": "session.config", ..}` | first; the fields of `POST /v1/audio/speech` without `input` (or below `session`), and `stream_audio` (true: the samples as they are made, with `response_format` `pcm`; else a file a piece), `split_granularity` (`sentence`, `clause`), `look_ahead` (Drama 3: a piece waits for the one behind it and knows it) |
| `{"type": "input.text", "text"}` | more of the text, in any portions |
| `{"type": "input.commit"}`, `{"type": "input.done"}` | what is there is a whole piece; the text ends (another may follow on the same socket) |
| `{"type": "session.ping"}`, `{"type": "session.close"}` | |

| From the server | |
| --- | --- |
| `session.configured`, `input.committed`, `session.done`, `session.pong` | answers |
| `audio.start` `{id, sentence_index, sentence_text, format, sample_rate}`, binary frames, `audio.done` `{total_bytes, error}` | a piece |
| `error` `{message, error_type}` | a piece that cannot be spoken does not end the session; a wrong first message does |

A piece is the first sentence, then all whole sentences that have come while the one before was spoken, up to 300 bytes. With Drama 3 each piece hears the first one and the one before it, so voice and tone go on; other models speak each piece by itself. Who leaves ends the work on his sound.

### Voices

As vLLM-Omni has them; they are files in `speech_models/voices` (Models). `/studio/models` has their names in the list `voices`.

- `GET /v1/audio/voices`: `voices`, the names of the models' voices and of the kept ones; `uploaded_voices`, the kept ones (`name`, `created_at`, `file_size`, `ref_text`, `speaker_description`, `instructions`, `language`, `recording`).
- `POST /v1/audio/voices` (`multipart/form-data`): `name`, `audio_sample` (a sound file) or `speaker_description` or both, `ref_text`, `instructions`, `language`. A voice of the same name is replaced. Whose voice it is, and that they agree, is the caller's to know (`consent` is read and not kept).
- `GET /v1/audio/voices/{name}` gives the recording, `DELETE /v1/audio/voices/{name}` removes the voice.

### Songs

`POST /v1/audio/generations` makes a song (YuE2, ACE-Music V1 Flash); it waits and answers with the files. What a request does not say is the model's own; what it cannot do is refused before anything is loaded.

| Field | Meaning |
| --- | --- |
| `prompt`, `lyrics` | the style (genre, instruments, voice, mood, tempo); the words to sing with their marks (`[Verse]`, `[Chorus]` ..; none: music without a voice) |
| `model`, `vae`, `loras` | files of the model folders (missing: the first that fit); `[{"name", "strength"}]` |
| `seconds` | at most so long: the song ends where the model ends it |
| `bpm`, `key`, `time_signature`, `language` | ACE-Music: what the song is to have (`120`, `"F# minor"`, `"3/4"`, `"en"`); missing: its planner's choice |
| `rounds`, `drafter` | ACE-Music: rounds of the planner's middle layers, 1 to 3 (2); whether a second network guesses ahead (false) |
| `master`, `sooner` | ACE-Music: whether the song is brought to -16 LUFS with a soft limit, as its makers' program does (true); whether the first sound comes sooner (false) |
| `mode`, `score` | whether it writes a score first: `full` (default), `melody`, `off`; the score to sing (`mode` then says itself what it is) |
| `task` | `text`; with a `source` (base64 or a data URL): `cover` (sung from the score heard in it), `continue` (from second `start` on, `more` seconds), `render` (its codes sung anew) |
| `steps`, `guidance`, `lyrics_guidance`, `solver` | how close it keeps to the style, to the lyrics; `midpoint`, `ab2`, `heun`, `euler` (YuE2); `midpoint`, `euler`, `ab3`, no guidance (ACE-Music) |
| `temperature`, `top_p`, `top_k`, `repetition`, and the same with `score_` | how the music's codes and the score are drawn |
| `hum`, `hum_at`, `hum_guidance` | with a hum adapter among `loras`: a hummed melody (base64), the second it begins at, how strongly it counts |
| `seed`, `n` | missing: a random one; so many takes (1, at most 16), their seeds one after the other |
| `response_format` | `flac` (the default), `wav`, `mp3`, `opus`, `aac`, `pcm`; 16 bits, 48 kHz, two channels |
| `precision` | `{"planner": {"w", "a"}, "dit": {"w", "a", "attn"}}`: the half that writes, the half that sounds |
| `stream`, `async` | server-sent events as for generations; or an id at once. ACE-Music sends the sound while it is written: events `sound` with `audio` (base64 of 16-bit samples), `channels` (2, a value of each in turn), `sample_rate`, `from` and `samples` (counted for one channel) |

- Response: `{"id", "status", "data": [{"file", "mime_type", "ext", "bytes", "seed", "seconds", "sample_rate", "channels", "song", "b64_json"}]}`. `song` has the caption, the lyrics and the score it was sung from; ACE-Music's also tempo, key, metre and language. With `async` or `stream`, `GET /v1/generations/{id}` has the state and, when it is done, the same without the bytes, `GET /v1/audio/generations/{id}/files/{file}` a file, `POST /v1/generations/{id}/cancel` stops the job.
- `GET /v1/audio/generations/models`: `data`, what is in the model folders (`role`: `music`, `music_vae`, `music_ear` (what hears a score or codes) or `music_part`; `can`: its tasks, lengths, steps, guidance and, as `takes`, the inputs it has); `official`, the publishers' files with their addresses, sizes and licences (nothing is downloaded).
- In the graph of `POST /studio/prompt` (`/studio/info` says `"music": true`) the same is `load-music {model, vae, loras, precision}` and `make-sound {model, text, lyrics, score, seconds, seed, takes, steps, guidance, task, source, start, more, …}` (outputs: a WAV for each take, the score each was sung from, ACE-Music's plan).

<a id="scores"></a>
### Scores

`POST /v1/audio/scores` writes, hears or changes the score of a song (YuE2's ABC: two voices, `Vocal` with the chords and `Ins`), alone or one behind the other:

| Field | Meaning |
| --- | --- |
| `prompt`, `lyrics`, `mode`, `seed`, `n`, `temperature`, `top_p`, `top_k`, `repetition`, `model`, `loras` | write one for a style and lyrics; with a `score` or a `source`: on from that beginning |
| `source`, `ear` | hear one in a recording (base64 or a data URL) by SheetSage2 |
| `score` | the one to change, to go on from, or only to check |
| `transpose`, `bpm`, `from`, `bars`, `cut`, `melody`, `chords` | semitones; the tempo; so many bars from this one on (the first is 1), or all but those; `both`, `vocal`, `instrument` or `played` (the sung melody goes to the instruments); whether chords stay |

It waits and answers `{"id", "data": [{"score", "bars", "bpm", "key", "meter", "seconds", "sections": [{"bar", "name"}], "chords", "notes": [vocal, instruments]}]}`. A score that YuE2 could not read is refused with the line, the bar and what is wrong there; one the model wrote that way comes back with a `problem`. In the graph: `write-score {model, text, lyrics, mode, score, seed, takes, score_temperature, ..}`, `hear-score {audio, chords, ear}`, `edit-score {score, transpose, bpm, from, bars, cut, melody, chords}`, each with the scores as texts; `make-sound` takes one as `score` and gives the one it sang from as its second output.

## Concurrency and batching

- **One batch per step**: each request runs its sampler in its own thread, and model evaluations go to one batching thread. Once every sampling request has submitted this step (or the earliest one has waited 30 ms), they are computed together. Requests with different sizes, step counts, timesteps, prompts, LoRA strengths and samplers can all be combined. Different activation types / int8 attention are computed in separate groups. The row limit is `max_batch_rows`; above it, the batch is split into several runs. H3 and PE run exclusively.
- **A stacked forward runs block by block**: each block's weights are read (or streamed in) once per forward and applied to every request in it. The rows are cut into chunks of whole evaluations of at most `pass_rows` rows (default 4096 on a 9070 XT; 128 × WGPs, at least 1024, elsewhere), so the working memory stays one chunk's and big images do not lose speed to oversized GEMMs. Consecutive evaluations that share a modulation and LoRA strengths (the cond halves of a batch at the same step, for example) run their norm / quantize / output GEMMs as one launch.
- **A Sampler with a batch** (the empty latent's batch size, or several latents) sends all its latents as one `samples` job. They all start together (the first step waits until each one has its conditioning, at most 10 s), so their steps line up and stack. Before, a 1024² batch ran one image at a time.
- **Results are byte-identical to running alone.** This relies on the following. GEMMs are row-independent (checked: Qwen / MOSS cond+uncond, SLG, reference images (isolated / in-sequence), color/depth control, int8 attention, LoRA merge / branch; the old and new engine outputs are byte-identical). Each request uses only its own rows as attention queries (in waves that contain out-of-range query rows, the attention kernel takes another softmax path with different rounding, so alignment padding rows are not used as queries, and the output of padding rows is zeroed so it stays finite). The LoRA low-rank tail changes the scaling order of the accumulator, so requests that use LoRA and requests that do not each run their own GEMM segment (the same path as running alone). LoRA strength multiplies the columns of x·Aᵀ (per-request strength), and strength 1 gives the same result as folding it into B, as before.
- **VRAM admission**: before a request takes VRAM (conditions, prefix / reference-image K/V), it checks that everything fits: its own reservation + the working memory of one stacked forward of all running requests (one chunk's scratch, measured about 75 KiB/row for MOSS and 144 KiB/row for Qwen, plus 24 KiB for every row beyond the chunk) or a VAE decode (about 2.0 KB/pixel for Qwen, about 1.2 KB/pixel for FLUX.2; the larger one is used; only one decode runs at a time). If it does not fit, the request waits for earlier requests to finish (it does not unload the text encoder for this). The DiT / VAE used by running requests is not unloaded to make room. If the text encoder does not fit, it is streamed from the file. If the estimate is wrong, there is a fallback: if a stacked forward runs out of VRAM, it is split and run one request at a time; if a VAE decode runs out, it waits for other requests to free memory (when it is the only request left, it unloads models to make room).
- **Measured** (9070 XT, the same batch of random requests arriving together, `bench.py`, images per minute):

  | Load | single | concurrent ×4 | concurrent ×8 |
  | --- | --- | --- | --- |
  | MOSS int8, 512 / 768 / 1024 px mixed, half 8-step DMD LoRA, half 12-step CFG 3, LoRA on/off random (16 requests) | 19.6 | 19.1 | 19.6 |
  | MOSS int8, all 512 px (16 requests) | 44.1 | 47.2 | 49.8 |
  | Qwen-Image bf16 (7–10/32 blocks streamed from RAM), 768 / 1024 px, 8 steps (8 requests) | 13.8 | 14.0 | |

  At these sizes the card is already compute-bound (a single 1024² request is 4k rows per forward, the GEMMs are already near peak, and attention is computed per request, so batching does not help it). So stacked forwards gain only 7–13% on small images, and moving streamed blocks already overlaps with compute. The real benefits of concurrent mode are: requests with different LoRA choices need no reload (in single mode, toggling LoRAs on an int8 model rebuilds the branches each time, 0.2–0.4 s; on a bf16 model with merged LoRAs, a toggle reloads the whole DiT); small requests do not wait behind large ones (lower median latency); and the result invariance above.
- **A Sampler's batch** (4 latents, 8 steps, whole batch vs one latent at a time, byte-identical): on a free card 512² gains 3–8% (MOSS / Qwen / Krea / Ideogram), an edit with a reference image 40% (Qwen, 512²), a LoRA 11–25%, 256² 36% (Krea); 1024² ±2%. With about 6 GB of VRAM free (blocks streamed from RAM), 512² gains 17% (Qwen int8), 39% (Qwen bf16) and 57% (Krea int8), 1024² 1–3%. Past one chunk of rows a pass is bound by the card's power limit: the GEMMs of a bigger pass are a little faster per row, but the card then clocks lower.
- In single-concurrency mode, when the DiT plans its streamed blocks, it also reserves the VAE decode's working memory. (Before, bf16 Qwen-Image text-to-image kept the whole model resident, then unloaded the DiT at decode time and reloaded it.)

## Engine protocol

`korat-engine` reads JSON lines from stdin and writes events to stdout (logs go to stderr). It is launched by korat-serve (`HIP_VISIBLE_DEVICES` selects the GPU). Commands: `configure` (`max_active`, `lora_mode`: `merge` | `dynamic`, `max_batch_rows`, `pass_rows`), `generate`, `pe`, `cancel`, `status`, `unload`, `ping`, and for the graph's nodes `text`, `vae_encode`, `sample`, `samples` (a Sampler's latents as one job), `vae_decode`, `latent_convert` and `free`, `vision` for the vision models and `speech` for speech, `song` for songs with their score and `song_hear` for the score or the codes of a recording (their fields are at the top of `engine/src/pipeline/engine_vision.cpp` and `engine_speech.cpp`). `generate` dispatches to the family's pipeline (`engine/src/pipeline/engine*.cpp`: Qwen-Image, MOSS-Image, Krea 2, Anima, Ideogram 4.6, Z-Image, Kandinsky ImageSR, MiniMax H3, LTX-2.5, SCAIL-2) by DiT file (or `"model"`). A `"sigmas"` list replaces `scheduler` + `steps`. `"accel": {"cache": {...}, "cfg": {...}}` is lossy acceleration (see Lossy acceleration; the backend only sends it when it has an effect). Image-to-image / inpainting: `"init": {path, w, h}` (raw RGBA at the output size), `"denoise"`, `"mask": {path, w, h}` (one u8 per latent block, 255 = repaint; w/h are block counts). In `dynamic` mode, `models.loras` is the instance's full list, and each item's `strength` is this request's strength (0 = off). MOSS-specific fields are described at the top of `engine/src/pipeline/engine_moss.cpp`. Images are exchanged as raw RGBA files (the backend puts them in `/dev/shm/korat-serve-<name>/`). When stdin closes, the engine finishes the tasks it has already received and then exits; `quit` cancels everything. Debugging: `KORAT_BATCH_MEM=1` logs the VRAM peak and the admission decision of each stacked forward / VAE decode. `KORAT_POISON=1|2` fills every newly allocated VRAM block with NaN / 0x3F first (to find reads of memory that was never written). See `engine/src/main.cpp` and `engine/src/pipeline/engine.cpp` for details.
