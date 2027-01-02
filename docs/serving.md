# Serving models over OpenAI-compatible APIs

`korat-serve serve <model>` runs one model behind the same HTTP API that vLLM and SGLang expose: OpenAI's chat, completions, images and videos endpoints, plus Anthropic's Messages API. Any OpenAI or Anthropic client library works against it. It can stand behind a reverse proxy with a domain and TLS. Serving people outside your own organisation needs a [separate license](../LICENSING.md).

```bash
korat-serve serve ~/models/Qwen4-35B-A3B --port 8000 --api-key "$KEY"
```

```bash
korat-serve serve qwen_image_2.1_fp8.safetensors --port 8001 --api-key "$KEY"
```

## What can be served

| Model | Runs on | Endpoints |
| --- | --- | --- |
| A Hugging Face folder of a Qwen language model: 27B and the other dense sizes (3.5, 3.6, 3.8), 35B-A3B (3.5, 3.6, 4), Next (Qwen3-Next-80B, Qwen3-Coder-Next, Qwen3.8-Flash-Next), or a `korat-llm` store of one (the list). Folders with a vision encoder see (which) | `korat-llm`: continuous batching, prefix cache, experts streamed from RAM / NVMe when VRAM is short | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` |
| The folder of NemoChonk Nano 95B as Mistral publishes it (`params.json`, `tekken.json`) | the same | the same |
| A folder of Muse Glimmer 1.5 30B as published (bf16, INT4, NVFP4) | the same | the same |
| A GGUF file, or a folder with one (a file in parts: any of them), of these models: `qwen35`, `qwen35moe`, `qwen4exp`, `nemochonk`, `muse-glimmer` (what of it). Pictures by the `mmproj-*` file beside it | the same | the same |
| One of the same Qwen models, or Muse Glimmer, in one safetensors file, as ComfyUI has it (what of it) | the same | the same |
| Qwen3-VL with its `lm_head`, a safetensors file or a GGUF one with its mmproj next to it | the image engine, one generation at a time | the same |
| A diffusion model file: Qwen-Image 2.1, MOSS-Image, Krea 2, Ideogram 4.6, Anima, Z-Image, MiniMax H3 image, Kandinsky ImageSR 2.0 | the image engine; with `--max-num-seqs N`, up to N requests are sampled in one batch | `/v1/images/generations`, `/v1/images/edits` |
| A video model file: MiniMax H3 audio-video, LTX-2.5, SCAIL-2 | the image engine | `/v1/videos` |

What a language model is a [plugin](plugins.md#language-models) says: `korat-serve plugins --plugins-directory ~/.korat/plugins/serve install language` puts the official one where `serve` looks for it. (As long as this version has its own code for the same models, it runs them without.)

The model is a path, or a name (a file's, a language model folder's) found in the model folders (`--model-dir`, default `$KORAT_HOME/models`). A diffusion model's text encoder, VAE and other parts are the first fitting files of the model folders unless named with `--te`, `--vae`, `--audio-vae`. `--upscaler` gives an LTX model its latent upscaler (a second stage at twice the size).

## Options

```
--host H                  address to listen on (default 0.0.0.0)
--port N                  (default 8000)
--api-key KEY             required of clients (Authorization: Bearer KEY, or x-api-key: KEY); also $KORAT_API_KEY
--served-model-name NAME  the name clients give as `model` (default: the model's file or folder name)
--model-dir DIR           a model folder (repeat)
--root-path PATH          serve under this path (for a proxy that forwards /PATH/... unchanged)
--allowed-origins LIST    CORS: comma-separated origins, or * (default: none, so browsers on other sites are refused)
--device N                GPU index (default 0)
--studio ADDR             also open the desktop app's studio interface on this loopback address
--data-dir DIR            the tokenizers' folder (default: the package's data/, $KORAT_HOME/data, ~/Korat-data)

language models:
--max-model-len N         context per sequence (default 8192, or what the model takes if that is less; no more than it takes)
--max-num-seqs N          sequences decoded at once
--tokenizer FILE          tokenizer.json (default: the model folder's)
--plugins-directory DIR   where the plugin that describes language models lies (default $KORAT_HOME/plugins/serve)
-- ...                    everything after -- goes to korat-llm, for example:
                            --dense i8/i8 --experts fp8/fp8 --head fp8   weight / activation precision per stage
                            --vision i8/i8          ... of the encoder of pictures (default bf16)
                            --vision-vram-gb 1      VRAM for its blocks, the rest is read from RAM (default: what the language model leaves)
                            --lossy rounding        opt-in: kernels that add and round in another order (docs/precision.md); also moe-bf16, gdn-fp16, gemm-split
                            --chunk N --decode-chunk N                   prefill chunk / prompt tokens per pass while decoding
                            --kv fp8 | bf16                              NemoChonk: keys and values (default fp8)
                            --kv bf16 | int4 | nvfp4                     Muse Glimmer: those of the layers that see the whole context; Qwen3.5, 3.6, 3.8 and Qwen3-Next: all (default bf16)
                            --spec off | mtp | mtp:N                     NemoChonk: tokens guessed ahead (default: as many as pay, up to 3)
                            --spec off | dflash | dflash:N               Muse Glimmer with a drafter: the same (default: where it pays; up to 15)

diffusion models:
--lora FILE[:STRENGTH]    a LoRA, on unless a request turns it off (repeat)
--max-num-seqs N          generations sampled together in one batch (default: one at a time)
--max-queue N             requests waiting beyond this are refused with 429 (default 64)
```

`korat-serve serve -h` prints the full list. `korat-serve serve <instance.toml>` still runs an instance file, as before.

## Language models

```bash
curl http://localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Explain WMMA in two sentences."}],
  "stream": true
}'
```

- The model's thinking comes back in `reasoning_content` (in each streamed delta, and in the final message), as vLLM's reasoning parser returns it; `usage.completion_tokens_details.reasoning_tokens` counts it. Turn thinking off with `"chat_template_kwargs": {"enable_thinking": false}`. `"reasoning_effort"` sets how much it thinks: `xhigh`, `high` (the default), `low` or `off` on Qwen4; `xhigh` (the default), `medium`, `low` or `off` on Qwen3.8; `xhigh` (the default), `high`, `medium` or `low` on Muse Glimmer 1.5, which always thinks (`off` is `low` there); Qwen3.5 and 3.6 only think or not, so anything but `off` thinks. Other models take the steps [their template has words for](#chat-templates). It is read leniently: any case, other APIs' names for the nearest the model has (`none` is `off`, `minimal` is `low`, `max` is `xhigh`, `medium` is `high` where there is none), `true` / `false` and numbers (0 is `off`). A value it does not know counts as not given.
- `"thinking_token_budget": N` ends the thinking after N tokens: the words of Qwen's own documentation for it follow (`Considering the limited time by the user, ..`), then `</think>` and the answer. (Muse Glimmer: its prompt then ends inside the thinking, so that its tokens can be told from the answer's.)
- Earlier thinking (`reasoning_content` of an assistant message) goes back into the prompt where the model's template has it: Qwen4 and Qwen3.8 keep all of it (`"chat_template_kwargs": {"preserve_thinking": false}`: that since the last question), Qwen3.6 with `true`, Qwen3.5 that since the last question; Muse Glimmer keeps all of it.
- Sampling: `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `seed`, `stop` (`include_stop_str_in_output`), `stop_token_ids`, `min_tokens`, `ignore_eos`; llama.cpp's `typical_p`, `top_n_sigma`, `xtc_probability` / `xtc_threshold`, `dry_multiplier` / `dry_base` / `dry_allowed_length` / `dry_penalty_last_n`, `dynatemp_range` / `dynatemp_exponent`, `mirostat` / `mirostat_tau` / `mirostat_eta`, `repeat_last_n`. Defaults for Qwen3.5 to Qwen4 follow the model cards: 1.0 / 0.95 with thinking, 0.7 / 0.8 and a presence penalty of 1.5 without (0 where the answer has a given form), top-k 20. The other models run at the values of their `generation_config.json`; what it leaves out is 1.0 / 1.0 with no top-k, as in vLLM. Models that write down pages answer greedily unless their file says otherwise.
- `n`: up to 16 answers to one prompt, which is read once. With a `seed` the k-th gets the seed + k.
- `logprobs` with `top_logprobs` (up to 100), for the thinking's tokens too; `prompt_logprobs` as in vLLM. They are the model's own, before any penalty or temperature. `/v1/completions` takes `logprobs: N` and `echo`; with `max_tokens: 0` it gives the prompt's alone, which is how benchmarks score answers.
- [The form of the answer](#the-form-of-an-answer): JSON of a schema, a regular expression, one of a list, a grammar.
- Pictures and videos go in as [content parts](#pictures-and-videos), for models that take them.
- `stream_options.include_usage` adds a usage chunk at the end. Usage reports `prompt_tokens_details.cached_tokens` from the prefix cache.
- Functions: `tools` go into the prompt as each family's own chat template writes them, and the model's calls come back in `tool_calls` (streamed as they are written, `finish_reason` `tool_calls`); send each result back as a `tool` message with its `tool_call_id`. The model chooses whether to call. `tool_choice` `none` offers it no functions; `required`, a named function and `allowed_tools` make it call: right behind its thinking the answer can be nothing but a call whose arguments fit the function's schema (Qwen's way of writing calls, Hermes' JSON between tags as Qwen3-Next has it, `[TOOL_CALLS]name[ARGS]` as NemoChonk has it, and Muse Glimmer's; an error for others). A function with `strict: true` is called with arguments that fit whenever the model calls it. `parallel_tool_calls: false`: one call a turn. Qwen3.5 to Qwen4 call functions, and so do the models whose [own chat template](#chat-templates) takes them; the others (Qwen3-VL files too) refuse a request with `tools`.
- [Adapters](#adapters): `model` names one, or `lora` several with their strengths.
- When a client disconnects, its generation is stopped.

### The form of an answer

| Field | |
| --- | --- |
| `response_format` | `{"type": "json_schema", "json_schema": {"schema": ..}}`, `{"type": "json_object"}`, `{"type": "structural_tag"}`; Anthropic's `output_config.format`, Responses' `text.format` |
| `structured_outputs` | vLLM's: `json`, `json_object`, `regex`, `choice`, `grammar`, `structural_tag`; the older `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` |
| `grammar`, `json_schema` | llama.cpp's (GBNF; `<[token id]>` is one token) |

Every token is checked against the form before it is drawn, so an answer that comes to its end fits; one cut off by `max_tokens` is the beginning of one that does. The model thinks freely: the form holds behind the thinking. It costs next to no time: the likeliest 256 tokens are looked at, and all of the vocabulary only where fewer than one of them fits.

A schema's properties come in its order, those not `required` may be missing, others only where `additionalProperties` allows them (or the schema names none). Known: `type` (one or several), `properties`, `required`, `additionalProperties`, `minProperties` / `maxProperties` (of objects without named ones), `items`, `prefixItems`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf` (as `anyOf`), `allOf`, `$ref` inside the schema (it may name itself), `minLength`, `maxLength`, `pattern`, `format` (`date`, `time`, `date-time`, `uuid`, `ipv4`, `email`; others say nothing), `minimum`, `maximum` and the exclusive ones (of a `number`: whole numbers). What cannot be kept is an error with its name (`uniqueItems`, `not`, `multipleOf`, `patternProperties`, `if`), never passed over. With `tools` beside a JSON form the answer is a call or JSON.

A structural tag (xgrammar's, as vLLM and SGLang take it) holds pieces of a free text to forms: `format` of the types `const_string`, `json_schema` (its `style` `json`, `qwen_xml`, `muse_xml`), `regex`, `grammar`, `any_text`, `token`, `sequence`, `or`, `optional`, `plus`, `star`, `repeat`, `tag`, `triggered_tags`, `token_triggered_tags`, `tags_with_separator` and `dispatch`, or the first form with `structures` and `triggers`. Others, and fields that could not be kept, are errors with their name. It says itself where calls may be, so `tools` beside it hold nothing.

### Pictures and videos

A message's `content` is a list of parts, in any order, in any message; the text between them stays where it is.

| Part | |
| --- | --- |
| `{"type": "text", "text": ".."}` | |
| `{"type": "image_url", "image_url": {"url": "data:image/png;base64,.."}}` | PNG, JPEG, WebP, BMP, GIF (its first picture), TIFF |
| `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,.."}}` | a video file, whatever ffmpeg reads (it has to be installed); `data:video/jpeg;base64,<frame>,<frame>,..`: its frames, as in vLLM |
| `{"type": "video", "video": ["data:image/png;base64,..", ..], "fps": 2}` | frames of one size, and how many of them a second has (1): all of them are shown |

- **Nothing is fetched**: an `http`, `https` or `file` address is refused. A server that opens the addresses it is sent opens those of its own network too, for whoever asks. Playlists and other files that name files are refused for the same reason.
- `GET /v1/models` says what a model takes: `"input_modalities": ["text", "image", "video"]` (and `"vision"`). A part a model does not take is an error, never left out.
- `mm_processor_kwargs`, as in vLLM, for all of a request's parts: `min_pixels`, `max_pixels` (or `size`), `fps`, `num_frames`; for Muse Glimmer `max_image_tokens` and `max_video_frame_tokens` too (it takes fewer than its makers' 4096 and 256, never more; `min_pixels` says nothing there). `detail` is not used.
- **Limits**, each said in the error before anything runs: the context (pictures count with all their tokens, which `usage.prompt_tokens` has too), one side of a picture at most 200 times the other, 1 GB of pixels a request, 256 MB a request. The frames of a video that would take more than 512 MB are read smaller than they are.
- **The prefix cache** knows pictures by their pixels: a later turn, or another conversation that begins with the same ones, takes them from it (`cached_tokens`), and their encoder does not run again.
- Anthropic's form: `image` blocks with a `base64` source, in messages and in `tool_result`.
- Qwen3-VL, on the image engine, takes pictures only, and sees them in front of the text.

### Adapters

LoRA adapters of the model, as PEFT writes them (a folder with `adapter_config.json` and `adapter_model.safetensors`) or as llama.cpp's GGUF adapters:

```bash
korat-serve serve Qwen3.8-27B --lora pi=~/adapters/Qwen3.8-27B-Pi --lora concise=~/adapters/concise.gguf@0.5
```

- `"model": "pi"` answers with that adapter alone at strength 1 (as vLLM), and `GET /v1/models` lists it. `"lora": [{"name": "pi", "strength": 0.8}, {"name": "concise", "strength": 0.3}]` mixes them (llama.cpp's `[{"id": 0, "scale": 0.8}]` too). `NAME=PATH@S`: its strength in requests that say nothing; without it they get the model as it is. Requests with different adapters run side by side in one batch; saved prefixes are kept apart. An adapter of rank 16 on every linear costs about 7 % of a step (Qwen3.5-9B, int8).
- `--lora PATH@S` without a name merges the adapter into the weights as they load, from the unquantised file: then it costs nothing, and cannot be turned off.
- Merging also takes what no branch beside the weights can carry: changes of the routed experts of an MoE model (as PEFT writes them, before and since its version 0.19, or an expert at a time), DoRA, whole tensors (`modules_to_save`), the embeddings, the encoder of pictures. Given a name, such an adapter is refused with that reason. An expert is changed whenever it is read from the disk (some milliseconds of one CPU thread each).
- Refused, with the reason: single trained tokens (`trainable_token_indices`), a bias on the adapter's own branch; merging into a GGUF file. A PEFT folder goes onto a GGUF model as well, unless the file has one of its matrices in two (the index of Qwen4, the projections of Qwen3-Next): llama.cpp's `convert_lora_to_gguf.py` makes the adapter for those.

### Guesses at the next tokens

The Qwen models have a small layer that guesses the tokens to come (`mtp.*` in the published folders, `nextn` in GGUF files). The model reads the guesses in the same pass as the last token and keeps those it would have drawn itself, so one request has the same answer as without, sampled or not, in fewer passes: 1.5 to 3.8 times as fast with Qwen3.5-9B (times). (Requests that share passes round differently with who else is in them, with guesses and without.) It is on by itself and guesses as many as pay; `--spec off` after `--` turns it off, `--spec mtp:K` fixes the number (1 to 7), a layer in a file of its own (`mtp-*.gguf`, in the model's folder or in `MTP/` there) is found by itself, `--spec-file FILE` names it. A DFlash 2 drafter in the same places is taken where it pays (where); `--spec dflash` or `dflash:K` takes it in any case, `--spec-file` may name its folder or file (Muse Glimmer's is found beside the model's folder as well, under its published name); a service has `"llm": {"spec": "off"}`.

### Chat templates

Qwen3.5 and Qwen4 have their chat formats built in. Every other model folder (Qwen3.6, Qwen3.8 and the Next models too) is spoken to with its own chat template, rendered as transformers' `apply_chat_template` renders it: a `.jinja` beside a model of one file, `chat_template.jinja` (with `additional_chat_templates/`), else the `chat_template` of `tokenizer_config.json`, which may be a list of named ones (`tool_use` is taken for requests with functions). A folder without one is a base model: `/v1/completions` goes on from a text, chat answers with an error. Put a `chat_template.jinja` into the folder to give it one, or to replace the one it has.

What a model can do is read from its template, not from its name:

- **Thinking.** A template with a switch (`enable_thinking`, or `thinking`) follows `reasoning_effort` and `chat_template_kwargs.enable_thinking`; the model thinks or not, there are no steps between. A template that takes `reasoning_effort` itself is given the nearest of its own words, and `GET /studio/models` lists what each has (`efforts`). Said nothing, the template decides. What stands between `<think>` and `</think>` (or `[THINK]` and `[/THINK]`) comes back in `reasoning_content`, also when the prompt already opens it.
- **`chat_template_kwargs`** go to the template as they are. `response_format` with a `json_schema` does too, as the variable `json_schema`, for a template with a place for it (NemoChonk's); any schema an answer is held to is there as `response_format` (Muse Glimmer's reads that); the answer is held to it as every model's.
- **Replies in messages.** Muse Glimmer addresses each part of a reply: to itself (its thinking), to the user, to a function. Each comes back where it belongs, however many there are of a kind, and only a message to a function is read as a call.
- **Functions.** These ways of writing calls are read: Qwen's `<function=name><parameter=key>`, `<tool_call>{"name", "arguments"}</tool_call>` (Hermes), `[TOOL_CALLS]` and Muse Glimmer's `<atem:invoke name="..">`. Values are given the types the function's parameters say. Which one a model writes is seen from what its template makes of an earlier call. Some templates want the arguments of earlier calls as a map, some as a text, some want ids of nine letters and digits: all of it is taken care of, ids from other servers are replaced. A template that raises an error (two calls in one turn, roles that do not alternate) has its words in the answer.
- **The end of a reply**: the `eos_token_id` of `generation_config.json` and `config.json`, the tokenizer's `eos_token`, and the token the template puts after an assistant's turn.
- **The prefix cache** keeps the system message (with the functions, where the template puts them there) and each conversation up to its last question, at places found by rendering a second conversation and comparing.

### What does not run

A folder `korat-llm` cannot run is refused before anything starts, with the reason: a kind of model it does not run, an activation other than SiLU, no `tokenizer.json`, missing files. Folders quantised by others are read (which forms); a form that is not known stops the load with the name of the matrix.

Anthropic's Messages API works on the same port:

```bash
curl http://localhost:8000/v1/messages -H "x-api-key: $KEY" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B", "max_tokens": 2048,
  "thinking": {"type": "enabled", "budget_tokens": 1024},
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

Thinking appears as `thinking` content blocks when `thinking.type` is `enabled` (or `adaptive`); `budget_tokens` is kept to, `output_config.effort` sets how much. `/v1/messages/count_tokens` says how long a request's prompt is. `tool_choice` `any` and `tool` make it call, `disable_parallel_tool_use` one function a turn. `tools` work as above: calls are `tool_use` blocks (`stop_reason` `tool_use`), results `tool_result` blocks. Streaming sends the usual `message_start` / `content_block_delta` / `message_stop` events.

OpenAI's Responses (`/v1/responses`): `input` as a text or items (messages, `function_call`, `function_call_output`, `reasoning`), `instructions`, `tools` (functions; OpenAI's own tools run on its servers and are refused), `tool_choice`, `text.format`, `reasoning.effort`, `max_output_tokens`, `previous_response_id` (the last 64 answers are kept in memory; `store: false`: not), streamed with the events OpenAI's clients know. The thinking comes as a `reasoning` item, its text in `reasoning_text`.

Completions and code: `/v1/completions` goes on from a text or a list of tokens, or from up to 256 of them at once; with `suffix` it fills the gap between the two, for the coder models (Qwen3-Coder-Next). `/infill` is llama.cpp's form of the same, with other files beside it (`input_prefix`, `input_suffix`, `input_extra`). `/tokenize` and `/detokenize` take vLLM's and llama.cpp's fields.

## Images

```bash
curl http://localhost:8001/v1/images/generations -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "model": "qwen_image_2.1_fp8", "prompt": "a red fox in the snow, film photo", "size": "1328x1328", "n": 2
}'
```

- `size` (`WxH`, or `auto`), `n` (1 to 16; each gets the next seed), `response_format` (`b64_json`, default, or `url`), `output_format` (`png`, `jpeg`, `webp`), `output_compression`.
- Fields OpenAI's API does not have go in the body as they are, as with vLLM's `extra_body`: `negative_prompt`, `seed`, `steps` (or `num_inference_steps`), `cfg` (or `guidance_scale`), `sampler`, `scheduler`, `denoise`, `precision`, `accel`, `loras`, `params`.
- `/v1/images/edits` takes OpenAI's multipart form (`image` / `image[]` files, `mask`, `prompt`) or JSON with data URLs. What it does depends on the model and the inputs: a multi-reference edit on models that edit (Qwen-Image, MOSS-Image, Ideogram, MiniMax-H3-Image), inpainting when a `mask` is given, image to image with `denoise` on the others, and super-resolution on Kandinsky ImageSR (`scale` 1, 2 or 4, `creativity` 0 to 8).
- With `response_format: url`, the URL points at this server (`/v1/generations/{id}/content`); behind a proxy it is built from the `X-Forwarded-Proto` and `X-Forwarded-Host` headers.

## Videos

OpenAI's Videos API, asynchronous:

```bash
curl http://localhost:8002/v1/videos -H "Authorization: Bearer $KEY" -F model=h3 -F prompt="waves on a rocky shore at dusk" -F seconds=5
```

```bash
curl http://localhost:8002/v1/videos/video_123 -H "Authorization: Bearer $KEY"
```

```bash
curl -L http://localhost:8002/v1/videos/video_123/content -H "Authorization: Bearer $KEY" -o out.mp4
```

The answer is a video object with `status` `queued`, `in_progress`, `completed` or `failed`; `GET /v1/videos` lists them and `DELETE /v1/videos/{id}` removes one. MiniMax H3 makes audio and video from text, from `input_reference` (the first picture) and `last_frame`, or, with its model for references, from `images`, `videos` and `audios`. LTX-2.5 makes video with sound, from text or on from `input_reference`.

SCAIL-2: `input_reference` is the figure, `video` what it does. `resolution` is `480p` or `720p`; it also takes `images` (more pictures), `background`, `before`, `masks`, `mask_videos` and its [parameters](backend-api.md) (`replace`, `who`, `people` ..). Without `seconds` the video is as long as the driving one.

## Behind a domain

The server speaks plain HTTP. Put a reverse proxy in front for the domain and TLS. Two things matter: pass the forwarded headers, and do not buffer responses (streams are Server-Sent Events). The server already sends `X-Accel-Buffering: no`, which nginx honours.

Caddy:

```
api.example.com {
    reverse_proxy 127.0.0.1:8000 {
        flush_interval -1
    }
}
```

nginx:

```
server {
    listen 443 ssl;
    server_name api.example.com;
    # ssl_certificate ...;

    client_max_body_size 64m;          # pictures and videos in requests

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-Host $host;
        proxy_buffering off;
        proxy_read_timeout 3600s;      # long generations
    }
}
```

To serve under a path (`https://example.com/korat/v1/...`), either strip the prefix in the proxy, or keep it and start the server with `--root-path /korat`.

Listen on `127.0.0.1` (`--host 127.0.0.1`) when the proxy is on the same machine, and always set `--api-key` for a public address. Browsers on other sites need `--allowed-origins`. Without a key every page of a website is refused unless named there, one of the server's own domain too (a name can be pointed at any address); programs, which send no `Origin`, are not concerned.

## As a service

A systemd user unit keeps it running:

```ini
# ~/.config/systemd/user/korat-api.service
[Unit]
Description=Korat API

[Service]
Environment=KORAT_API_KEY=change-me
ExecStart=/path/to/korat-serve serve %h/models/Qwen4-35B-A3B --host 127.0.0.1 --port 8000
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now korat-api
```

```bash
sudo loginctl enable-linger $USER
```

`/path/to/korat-serve` is a source build's (`cargo build --release`, then `target/release/korat-serve`; see [building](building.md)) or a backend the desktop app installed (`~/.korat/backends/<instance>/korat-serve`). The second command keeps user services running after you log out.

## Instances

An instance (the desktop app's, or one run from an instance file) serves the same endpoints on its `listen` address: pictures and videos on whatever models its queue last switched to, and chat on any language model of its model folders, by name. `GET /v1/models` lists them (`max_model_len`: the longest sequence a model takes; `input_modalities`: what it is shown besides text); folders that do not run are left out.

### Options an instance starts with

As ComfyUI's command line has them, with the same names where it has the same option. They follow the instance (`korat-serve <instance.toml> --listen`, `korat-serve start <name> --listen`), or are kept with it (`korat-serve args <name> --listen`, `--clear` forgets them; `args` in its toml). Those of the command line come after the kept ones. In the app they are Startup options (启动参数) on the instance's page.

| option | what it does |
| --- | --- |
| `--port N` | The studio interface's port on this machine (what the app connects to). |
| `--listen [IP[:PORT]]` | Also the inference API, for other machines (with no address: `0.0.0.0:8000`). |
| `--enable-cors-header [ORIGIN]` | Web pages of this origin may ask the inference API (with no origin: any). |
| `--max-upload-size MB` | The largest request taken (512; by the inference API 256). |
| `--disable-metadata` | Files do not say [how they were made](node-protocol.md#what-a-file-remembers). |
| `--disable-api-nodes` | No nodes that ask a provider's API for something. |
| `--models-directory DIR` | A ComfyUI `models` folder besides the instance's (repeat). |
| `--extra-model-paths-config FILE` | An `extra_model_paths.yaml` of ComfyUI's (repeat). |
| `--default-device N` | The GPU it runs on. |
| `--cache-lru N` | What the nodes of the last N runs made is kept (4). |
| `--cache-none` | Nothing is kept from one run to the next. |
| `--preview-method none \| auto` | `none`: no picture of each sampling step, whatever a node asks for. |
| `--verbose [LEVEL]` | How much is logged: `error`, `warn`, `info` (as it is), `debug` (with no level), `trace`. |
| `--log-stdout` | The log goes to the standard output. |
