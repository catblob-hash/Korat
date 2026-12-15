# Serving models over OpenAI-compatible APIs

`korat-serve serve <model>` runs one model behind the same HTTP API that vLLM and SGLang expose: OpenAI's chat, completions, images and videos endpoints, plus Anthropic's Messages API. Any OpenAI or Anthropic client library works against it. Put a reverse proxy with a domain and TLS in front of it and it serves the public.

```bash
korat-serve serve ~/models/Qwen4-35B-A3B --port 8000 --api-key "$KEY"
```

```bash
korat-serve serve qwen_image_2.1_fp8.safetensors --port 8001 --api-key "$KEY"
```

## What can be served

| Model | Runs on | Endpoints |
| --- | --- | --- |
| A Hugging Face folder of a Qwen3.5 / Qwen3.6 / Qwen4 language model (dense or MoE), or a `korat-llm` store of one | `korat-llm`: continuous batching, prefix cache, experts streamed from RAM / NVMe when VRAM is short | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` |
| A single-file Qwen3.5 / Qwen3-VL language model with its `lm_head` (safetensors, or GGUF with its mmproj next to it for pictures) | the image engine, one generation at a time | the same |
| A diffusion model file: Qwen-Image 2.1, MOSS-Image, Krea 2, Ideogram 4.6, MiniMax H3 image, Kandinsky ImageSR 2.0 | the image engine; with `--max-num-seqs N`, up to N requests are sampled in one batch | `/v1/images/generations`, `/v1/images/edits` |
| A video model file: MiniMax H3 audio-video, Vidu S3 Mini | the image engine | `/v1/videos` |

The model is a path, or a file name found in the model folders (`--model-dir`, default `$KORAT_HOME/models`). A diffusion model's text encoder, VAE and other parts are the first fitting files of the model folders unless named with `--te`, `--vae`, `--audio-vae`, `--refiner`, `--lightvae`, `--wav2vec`.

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
--max-model-len N         context per sequence
--max-num-seqs N          sequences decoded at once
--tokenizer FILE          tokenizer.json (default: the model folder's)
-- ...                    everything after -- goes to korat-llm, for example:
                            --dense i8/i8 --experts fp8/fp8 --head fp8   weight / activation precision per stage
                            --lossy moe-bf16,gdn-fp16                    opt-in speed-ups that change rounding
                            --chunk N --decode-chunk N                   prefill chunk / prompt tokens per pass while decoding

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

- The model's thinking comes back in `reasoning_content` (in each streamed delta, and in the final message), as vLLM's reasoning parser returns it. Turn thinking off with `"chat_template_kwargs": {"enable_thinking": false}`. On Qwen4, `"reasoning_effort"` sets the effort (`xhigh`, `high`, `low`, or `off`).
- Sampling: `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, `seed`, `stop`, `ignore_eos`. Defaults follow the model card: 1.0 / 0.95 with thinking, 0.7 / 0.8 without, top-k 20.
- Pictures (models that see them): `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` content parts. Only data URLs are read; the server does not fetch URLs.
- `stream_options.include_usage` adds a usage chunk at the end. Usage reports `prompt_tokens_details.cached_tokens` from the prefix cache.
- Tools / function calling are not supported yet: a request with `tools` is refused rather than answered without them.
- When a client disconnects, its generation is stopped.

Anthropic's Messages API works on the same port:

```bash
curl http://localhost:8000/v1/messages -H "x-api-key: $KEY" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B", "max_tokens": 2048,
  "thinking": {"type": "enabled", "budget_tokens": 1024},
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

Thinking appears as `thinking` content blocks when `thinking.type` is `enabled`. Streaming sends the usual `message_start` / `content_block_delta` / `message_stop` events.

## Images

```bash
curl http://localhost:8001/v1/images/generations -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "model": "qwen_image_2.1_fp8", "prompt": "a red fox in the snow, film photo", "size": "1328x1328", "n": 2
}'
```

- `size` (`WxH`, or `auto`), `n` (1 to 16; each gets the next seed), `response_format` (`b64_json`, default, or `url`), `output_format` (`png`, `jpeg`, `webp`), `output_compression`.
- Fields OpenAI's API does not have go in the body as they are, as with vLLM's `extra_body`: `negative_prompt`, `seed`, `steps` (or `num_inference_steps`), `cfg` (or `guidance_scale`), `sampler`, `scheduler`, `denoise`, `precision`, `accel`, `loras`, `params`.
- `/v1/images/edits` takes OpenAI's multipart form (`image` / `image[]` files, `mask`, `prompt`) or JSON with data URLs. What it does depends on the model and the inputs: a multi-reference edit on models that edit (Qwen-Image, MOSS-Image, Ideogram), inpainting when a `mask` is given, image to image with `denoise` on the others, and super-resolution on Kandinsky ImageSR (`scale` 1, 2 or 4, `creativity` 0 to 8).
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

The answer is a video object with `status` `queued`, `in_progress`, `completed` or `failed`; `GET /v1/videos` lists them and `DELETE /v1/videos/{id}` removes one. MiniMax H3 makes audio and video from text. Vidu S3 takes `input_reference` (a picture) plus `audio` for an avatar, or `video` for an edit.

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

Listen on `127.0.0.1` (`--host 127.0.0.1`) when the proxy is on the same machine, and always set `--api-key` for a public address. Browsers on other sites need `--allowed-origins`.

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

`/path/to/korat-serve` is a source build's (`scripts/build.sh`, then `target/release/korat-serve`; see [building](building.md)) or a backend the desktop app installed (`~/.korat/backends/<instance>/korat-serve`). The second command keeps user services running after you log out.

## Instances

An instance (the desktop app's, or one run from an instance file) serves the same endpoints on its `listen` address: pictures and videos on whatever models its queue last switched to, and chat on any language model of its model folders, by name. `GET /v1/models` lists them.
