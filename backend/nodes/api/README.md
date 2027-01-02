# The media API catalogue

Pictures, videos, sounds, 3D models, transcripts, documents and other files made by models behind an API. The app makes one node per model out of this folder
(`app/src/media`), which a backend hands it with its node library (`api`, docs/node-protocol.md); the key it is asked with, of whichever provider has the model, is a choice on the node. A new model or
a new provider is an entry here and no code. Everything comes from the providers' own API references; a route's `doc` says where.

- `models/<maker>.json`: the models of who made them: what their nodes look like.
- `providers/<provider>.json`: how a provider is reached, and its routes: which of the models it runs, and how the
  node's inputs and widgets go into its requests. The makers' own services only; a platform that only runs others'
  models is not here. `builtin` ones (the leaders') are listed in the settings as they are; every other file is a
  format, which a provider of the user's speaks at an address (the maker's own address is its `base` or a region's,
  which is how the app tells the format by a domain; there it has every model the file names). A leader built in, or a
  provider of the user's at any other address, has only the models its list had (each told by its name there) or that
  were picked for it: a leader's routes say how each is asked, not that it has them. A
  leader's other addresses (its regions, an international site) are its `regions`: a key is at one of them.

The same model takes the same things everywhere, but each provider names them its own way (`image_url`, `input_image`,
`images[]`; `16:9`, `landscape_16_9`): the node has one name for each, the route says what it is called there.

## `models/<maker>.json`

```json
{
  "id": "bfl",
  "maker": "Black Forest Labs",
  "models": [{
    "key": "flux-2-pro",
    "title": "FLUX.2 Pro",
    "out": "image",
    "zh": "一句中文说明", "en": "The same in English",
    "inputs": [{"key": "image", "ty": "image", "max": 8}],
    "widgets": [{"key": "prompt", "kind": "text", "lines": true, "required": true}]
  }]
}
```

- `key`: the node's name in workflow files, `[a-z0-9-]+`, the same for every provider, never changed afterwards. The
  model's usual name with its version (`flux-2-pro`, `veo-3-1-fast`).
- `title`: the model's own name as it is marketed.
- `out`: what it makes, one of the kinds below.
- `more`: optional: what it makes besides, each an output of its own: `[{"key": "srt", "ty": "file", "name": "字幕", "en": "Subtitles"}]`.
  One the service did not give this time carries nothing. Not every file a service offers: what a node of ours would take.
- `names`: optional: what services call it besides its key and title (`"google/nano-banana-pro"`), to tell it in their
  lists. Only a name nobody's route here gives already.
- `by_use`: optional: sets of names a service has for each of its uses, the first whose condition (as in a variant's
  `if`) holds is the one: `[[{"if": ["first_frame"], "id": "happyhorse-1.0-i2v"}, {"id": "happyhorse-1.0-t2v"}]]`.
- A model no service here runs by name stays: a relay may have it (its node is offered when one of the open protocols
  can ask it), and a service's list is read with its names. A model that nothing can ask has no node in the menu.
- `gone`: true once no provider runs it any more. A model that was in a release is never taken out of its file (workflows
  have nodes of it), and neither is an input or a widget of it given another key; new inputs and widgets go anywhere.
- `zh` / `en`: one short line: what it does that others do not, no praise, no full stop.
- A model here is what its maker sells as a model of its own (pro, fast and lite are models; a quality setting of one
  model is a widget). One node does everything the model is wired for (text to video, image to video, editing): never a
  node per task, never a mode widget for the task. A tool of a service that is asked for by itself (remesh, rig, split a
  song) is a model of its own. Not here: what its maker marks deprecated, previews of a model that is here, dated
  snapshots, fine-tuning, language models (one that writes down a sound or a page is here, one that is asked anything is
  the LLM nodes').

### Kinds

`image`, `mask`, `video`, `audio`, and as files with the names they came with:

| kind | what | endings |
|---|---|---|
| `mesh` | a 3D model | glb gltf obj stl ply fbx usdz usd 3mf off dae |
| `splat` | Gaussian splats | ply splat spz ksplat sog |
| `motion` | the movement of a skeleton | bvh |
| `midi` | notes | mid midi |
| `file` | any other: a PDF, a table, subtitles, an SVG, a CAD file; as an input, any file at all | |
| `text` | words, only as an output: a transcript, a page read (Markdown where the service writes it) | |

A movement a service writes into a model (an animated GLB) is a `mesh`. Speech to text: `out` `text`, `more` `srt` and `json` (each
word with its times). Reading a document: `out` `text`, `more` `json` (where everything is on the page).

### `inputs`

`ty`: one of the kinds above but `text` (a mask: white = redraw).

- `max`: more than 1 makes inputs `<key>_1` … `<key>_n` on the node, and `<key>` a list in templates (a node has room for 64
  things to wire, its widgets' inputs among them: a service that takes hundreds of photos gets 48)
- `required`: true when the model cannot run without it
- `name` / `en`: what it is called on the node (leave out for the usual ones below); with `max` its slots are `<name>1`, `<name>2`, …

The usual ones: `image` 图像 (a picture to edit or to refer to), `first_frame` 首帧, `last_frame` 尾帧, `reference` 参考图,
`style` 风格参考图, `mask` 遮罩, `video` 视频, `audio` 音频, `face` 人像图, `mesh` 3D 模型, `file` 文件; views of one thing: `image` (its front), `left` 左视图,
`back` 后视图, `right` 右视图. With a name of their own, by the part they play: a `video` or an `audio` that is only a reference 参考视频, 参考音频 (a voice to
clone too), one that is worked on 源音频, several `image`s that are moments of a clip 关键帧; `<thing>参考图` for a reference of one thing (角色参考图, 姿势参考图).

### `widgets`

- `{"key", "kind": "text", "lines": true | false, "required": true, "def": ""}` (`prompt`: always the first, `lines` true)
- `{"key", "kind": "choice", "of": ["auto", 5, null], "def": …}`: each value as the API takes it, number or text, with its
  type (as its maker's API takes it); `null` is "the API's own default" (the key is not sent)
- `{"key", "kind": "int" | "float", "min", "max", "step", "def", "omit"}`
- `{"key", "kind": "toggle", "def": false}`
- `{"key", "kind": "seed", "max": 2147483647}` (`key` is `seed`; the template names the API's own field)
- Choices (and titles) that are Chinese words have their English in `words.json` (names of voices and people stay as
  they are).
- `name` / `en`: its label, for any key not below. `show`: a condition on other widgets or inputs (`"mode=pro"`,
  `"image"`), shown only then.

The usual keys and their labels (use these keys wherever the meaning is the same; map to the API's field in `body`):
`prompt` 提示词, `negative` 负面提示词, `aspect` 宽高比, `size` 尺寸, `resolution` 分辨率, `width` 宽度, `height` 高度, `seconds` 时长（秒）,
`count` 数量, `seed` 种子, `quality` 质量, `style` 风格, `format` 格式, `background` 背景, `steps` 步数, `guidance` 引导强度, `strength` 重绘强度 (1: nothing of the picture is left;
one that grows toward the picture is 参考强度), `fps` 帧率, `sound` 生成音频, `enhance` 改写提示词, `camera` 运镜, `motion` 运动幅度, `text` 文本, `voice` 音色, `speed` 语速, `pitch` 音调, `volume` 音量,
`language` 语言, `emotion` 情绪, `stability` 稳定性, `similarity` 相似度, `lyrics` 歌词, `instrumental` 纯音乐, `sample_rate` 采样率, `bitrate` 码率,
`safety` 安全容忍度 (more lets more through; OpenAI's `moderation` is 内容审核), `thinking` 思考, `search` 联网搜索.

With a name of their own, but the same key everywhere: `faces` 面数, `quad` 四边面, `topology` 拓扑, `texture` 生成贴图, `texture_size` 贴图分辨率,
`pbr` PBR 材质, `delight` 去光照, `detail` 几何质量, `pose` 姿势, `scale` / `factor` 放大倍数, `speakers` 说话人分离, `keywords` 热词, `transcript` 参考文本,
`instructions` 说话风格, `temperature` 温度, `normalize` 文本规范化, `pages` 页码, `level` 档位, `horizon` 预测步数.

How a label is written (`docs/node-design.md`, 4 and 5): what the parameter does, in the word the trade has for it (the maker's own Chinese pages, ComfyUI,
Photoshop, Blender, Audition), never a sentence, a question or an instruction. The same parameter has the same label at every maker, and no label stands
for two things on one node. The unit in brackets, then what 0 or nothing means: `时长（秒，0 自动）` / `Duration (s, 0: auto)`, `语言代码（空：自动）` /
`Language code (empty: auto)` (`graph::name_and_rest` shows that word in place of the value). Several of a kind are numbered without a space:
`音色2`, `关键帧1 时间（秒）`. English in American spelling and sentence case, an input's in small letters; one Chinese text has one English text in
the whole app (`lang/en.json` wins).

What goes on a node: what changes the result and what people set. Not: webhooks, callback addresses, user ids, response
formats (pick the lossless or the largest one and write it into `body`), storage options. A default is the API's default,
except what costs more. A watermark is an option of the provider, not a widget.

## `providers/<provider>.json`

| key | what |
|---|---|
| `id` | the file's name without `.json` (`[a-z0-9-]+`) |
| `name` | as the provider writes itself |
| `builtin` | optional: true for a leader's service, listed in the settings as it is; otherwise the file is a format |
| `llm` | optional: its language models, `{"format", "path", "list"}`: the format they are asked in (`openai-responses`, `openai-chat`, `openai-compatible`, `anthropic`, `google`, `xai`, `azure`, `bedrock`, `vertex`), at `base` (or the user's address) with `path` after it; `list: false` where there is no list of them to fetch. A file with only language models has no `flows` or `routes` |
| `keys_url` | the page where a user makes a key |
| `base` | the API's address, no trailing slash |
| `vars` | optional: values its requests read as `var.<key>` where its regions say nothing of them |
| `regions` | optional: `[{"name": "国际", "en": "International", "base": "https://…", "vars": {…}}]`, the first equals `base`. A built-in one's are picked per key (its language models are asked there too); a format's are the addresses it is told by. A region's `vars` are what its requests read as `var.<key>` there: `{"region": "ap-southeast-1"}` for a host written `https://{cred.workspace}.{var.region}.…` |
| `cred` | what a key consists of: `[{"key": "key", "label": "API Key"}]`; more than one entry where the provider needs more (`"optional": true` where it may stay empty; `"plain": true` for what is no secret, an id of the user's account, which is set beside the key's name, shown, and kept in the settings rather than the credential store, and is always optional; `tip` / `tip_en`: what it is for, shown when its field is pointed at; the label stays short). A part in a host may only be letters, digits and `-`, and a request that needs it while it is empty says so |
| `auth` | how a request is signed, see below |
| `headers` | optional: headers every request carries |
| `upload`, `uploads` | optional: how a file becomes an address the API takes, see below |
| `flows` | named ways a request goes: `{"std": {…}}`, see below |
| `as` | how it takes files unless a route says otherwise, see routes |
| `options` | optional: what is set once for all its models, see below |
| `routes` | the models it runs |

### `auth`

- `{"kind": "header", "name": "Authorization", "value": "Bearer {cred.key}"}`
- `{"kind": "query", "name": "key", "value": "{cred.key}"}`
- `{"kind": "basic", "value": "{cred.id}:{cred.secret}"}`: HTTP Basic
- `{"kind": "jwt", "iss": "{cred.access}", "secret": "{cred.secret}"}`: an HS256 token (`iss`, `exp` in 30 minutes, `nbf` 5 s ago) as Bearer
- `{"kind": "tc3", "service": "…", "version": "…", "region": "…"}`: Tencent Cloud's TC3-HMAC-SHA256 (`cred.id`, `cred.secret`; a flow's `action` is its X-TC-Action)
- `{"kind": "chatgpt"}`: the ChatGPT account signed in to
- `{"kind": "lines", "of": "opt.headers"}`: as the user wrote it in that option of the provider (`custom.json`: a provider that speaks no
  format here, which only the Custom API node asks): headers with `{key}` in them, semicolons between several; one that starts with `?` goes
  in the address
- `{"kind": "oauth", "url": "https://…/token", "form": {"grant_type": "client_credentials", "client_id": "{cred.id}", "client_secret": "{cred.secret}"}}`:
  a token asked for with the key (`access_token`, kept for its `expires_in`, else ten minutes), sent as Bearer, or in the query with `"query": "access_token"`.
  `"basic": "{cred.id}:{cred.secret}"` where the key goes as HTTP Basic (then `form` may be missing), `"token": "data.accessToken"` where the token is
  elsewhere in the answer; `url` may hold `{cred.x}`
- `{"kind": "volc4", "service": "…", "region": "…"}`: Volcengine's HMAC-SHA256 (`cred.id`, `cred.secret`)

### `options`

What a provider does its own way, whatever the model: a watermark, how long files are kept, cheaper but later, data
policies. They stand on the provider's page in the settings, not on the nodes; what is part of a model stays a widget.

`[{"key": "watermark", "kind": "toggle", "def": false, "changes": true}]`

- `kind`: `toggle`, `choice` (with `of`; `null` is the provider's own default) or `text`; `def` is what holds until it is set
- `name`, `en`: what it is called; not needed for a key widgets share (`watermark`)
- `tip`, `tip_en`: optional, shown when pointed at: which models it is for, what it costs
- `changes`: the result differs with it, so one made before it was set is made again
- in the templates it is `$opt.watermark`, in conditions `opt.watermark`, `!opt.watermark`, `opt.keep=1 天`
- `off_peak` is known to the app: a task sent with it is followed for two days instead of three hours

A request must be the one the provider's documentation shows while every option is at its `def`.

## Templates

In `path`, `headers` and `body`:

- A string that is exactly `"$name"` becomes the value itself, with its type (number, true / false, list). A value that
  is not there (an empty text, an input with no wire, a choice of `null`, a number equal to its `omit`) takes its key,
  or its place in a list, away.
- `{name}` inside a longer string is written out; when one is not there the whole string is not.
- In a list, `{"$each": "images", "$as": …}` is as many entries as there are items; `$item` / `{item}` is the item. Of a text widget
  the items are its lines, or its parts between commas (`keywords`).
- An object with `"$if": "condition"` is only there when that holds (the key itself is not sent). To set a fixed value on
  a condition: `{"$if": "condition", "$value": …}`.
- `"$image.0"` is the first of a list, `"$image.1"` the second, …
- `{"$first": ["$size", "{width}x{height}", "$aspect"]}`: the first of them that is there.
- An object or list whose every value went away goes away too; one written empty (`{}`) stays.
- `"$$x"` is the text `$x`.

Conditions: `"image"` (is there / is on), `"!image"`, `"mode=a|b"`, `"mode!=a"`, `"images>1"` (how many, or a number); a
list of them: all.

Names: the widgets' and inputs' keys; `cred.<key>`; `opt.<key>` (the provider's options); `var.<key>` (its `vars`, its key's region's over them); `model` (the route's `id`); `task`; `submit.<path>` (what the submit
answered), `poll.<path>` (what the last poll answered), `up.<path>` / `sent.<path>` (an upload's two answers);
in an upload `file.name`, `file.mime`, `file.size`, `file.input` (the input's key), `file.kind` (`image`, `video`,
`audio`), `file.base64` and `file.data` (the file itself, bare or as a data: URL); `<input>.mime`, `<input>.ext` (the type
of the file wired in, `video/mp4`, and its ending, `mp4`; `image.1.mime` of the second, `item.mime` in `$each`);
`<input>.width`, `<input>.height` (a picture's); `item.n` in `$each` (1 for the first); `uuid`, `now` (seconds); of an input that goes
as a `table`: `<input>.numbers` (its last column that is all numbers), `<input>.columns.<name>`, `.names`, `.rows`, `.count`.

Paths in answers: `data.0.url`, `data.*.url` (every one), `files.?type=glb.url` (of those in the list whose `type` is that), keys with dots in
them escaped as `a\.b`. `@id`: the last part of the address in the answer's `operation-location` or `location` header, for a service that
says a task's number only there.

## `flows`

```json
{
  "submit": {"method": "POST", "path": "/v1/tasks", "headers": {}, "ok": {"path": "code", "is": [0]}},
  "task": "data.task_id",
  "poll": {"method": "GET", "path": "/v1/tasks/{task}", "every": 5, "status": "data.status",
           "done": ["succeed"], "failed": ["failed"], "progress": "data.progress"},
  "fetch": {"method": "GET", "path": "/v1/files/{poll.file_id}"},
  "cancel": {"method": "POST", "path": "/v1/tasks/{task}/cancel"},
  "result": [{"path": "data.images.*.url", "as": "url"}],
  "error": ["data.message", "message"]
}
```

- `submit`: `path` may be left to the route. `ok`: an answer of HTTP 200 that still says it failed (a path, the values
  that are fine). A `path` may be a whole address (`https://…`), as may what a template makes (`{submit.polling_url}`).
- `task`: where the task's number is in the answer, or a list of places (endpoints of one flow that put it in different
  ones): the first that is there.
- No `task` and no `poll`: the answer to `submit` is the result.
- `poll`: asked every `every` seconds; `status` is compared without regard to case; anything in neither list: not done yet. Where it
  finds several (`jobs.*.status`), it failed when one did and is done when all are.
  `"done_if": "path"` instead of `status` where a value being there means done, `"failed_if": "path"` where one being there means it
  failed (looked at first). `progress`: 0–1, 0–100 or `"42%"`.
- `fetch`: one more request after it is done (its answer is what `result` reads), or a list of them in order. One that starts a
  task of its own has its own `task` and `poll`; `$poll.<path>` is what the one before answered.
- `result`: per output of the model, the first of the list that finds anything is taken, all it finds. `"to": "srt"`: the entry is for that
  one of the model's `more`; without it, for the first output, which has to be there. Paths read the answer of the last request;
  `"get": "/jobs/{task}/srt"` (or a whole address) reads that of a GET of its own instead. `{format}` in a path is written out; a path that is an
  address (`https://…/{task}.glb`) is the file's own. A list of files of several kinds: those of the output's kind. A route may
  have its own `result`. `as`:
  - `url` (downloaded; `"auth": true` when the download needs the key), `base64`, `data` (a data: URL), `hex`, `binary` (the body
    itself, no `path`)
  - `text` (`"join": "\n\n"` puts several into one) and `json` (what is there, written out); without a `path`, the whole answer
  - `zip`: an archive, by its address or as the body (no `path`): the file of the output's kind, with what lies beside it (an .obj's materials);
    of sounds, pictures and videos every one
  - `srt`: subtitles made here of what the path finds, where the service does not write them itself:
    `"cue": {"text": "w", "start": "s", "end": "e", "per": 1000, "words": true}`. `end`, or `long` (how long it is); `per`: how many of its units a
    second has; `words`: they are words, lines are made of them; `spaced`: put together as they are, they have their own spaces
  - `ext`: the file's ending, where nothing says it. `"pcm": 24000`: raw 16-bit mono samples of that rate, made a WAV (`"channels": 2`
    for stereo)
- `error`: where a failure's words are, beside the usual places (`error.message`, `message`, `detail`, `error`, `msg`).
- `"stream": "sse"` in `submit`: the answer is server-sent events, read as `{"events": [each event's JSON]}`
  (`"stream": "ndjson"`: a JSON value a line, the same).
- `form: true` in `submit`: the body goes as multipart/form-data (its values written out, files as files, a list as
  repeated parts, an object as JSON). `"form": "url"`: as the fields of a web form (a `poll` too).
- `raw: true` in `submit`: the body is a file itself (`"body": "$file"`, `as` `file`), with its own type.

## `upload`

For inputs with `"as": "url"`:

```json
{
  "start": {"method": "POST", "path": "/uploads", "body": {"name": "{file.name}", "type": "{file.mime}"}},
  "send": {"method": "PUT", "path": "{up.upload_url}", "headers": {"content-type": "{file.mime}"}, "auth": false},
  "value": "{up.file_url}",
  "headers": {"x-extra": "…"}
}
```

`start` is optional. `send` sends the bytes themselves (`PUT` or `POST`), or its `body` as JSON (the file in it as
`{file.base64}` or `{file.data}`), or a form (`"content-type": ""` in `headers`: none is sent, for addresses signed without one):
`"form": {"key": "{up.key}", "file": "$file"}`, and `"fields": "up.fields"` adds every entry of an object, or of one
written as a text (before the file). `auth: false`: without the key. `value`: what goes into the request; `"bare": true`: without what
comes after its `?` (the address the file was sent to, less its signature). `headers`: what the request then needs on top.

Where pictures go to one place and videos or sounds to another: `uploads`, by kind or by input, beside or instead of
`upload`: `{"image": {…}, "video": {…}, "audio": {…}}`.

## `routes`

```json
{
  "model": "flux-2-pro",
  "id": "flux-2-pro",
  "doc": "https://…",
  "flow": "std",
  "path": "/v1/flux-2-pro",
  "as": {"image": "base64"},
  "body": {"prompt": "$prompt", "width": "$width"}
}
```

- `model`: the `key` in `models/`. `id`: what this provider calls it. `doc`: the reference page.
- `flow`, `path`, `headers`, `body`, `form`: the request.
- `variants`: instead of one `path` / `flow` / `body` where there is an endpoint per task:
  `[{"if": ["image"], "path": "…", "body": {…}}, {"path": "…", "body": {…}}]`, the first whose `if` holds (a variant may
  have its own `id`).
- `as`: how files go, for every input (`"as": "base64"`) or by input (`{"image": "data", "video": "url"}`, `"*"` for the
  others): `data` (data: URL), `base64` (bare), `file` (a part of a form), `url` (through `upload`), `table` (a CSV, TSV or JSON list as
  numbers in the request: `$file.numbers`), `address` (a service that takes only addresses and has nowhere to put a file: the one an API node of
  this app downloaded the file from; any other file is refused).
- `mime`: `"image/jpeg"` where pictures must be that (else PNG); by input or kind (`image`, `video`, `audio`) an object of
  the types taken: `{"audio": ["audio/mpeg", "audio/wav"], "video": "video/mp4"}`. A sound or video that is none of them
  is made the first (`audio/mpeg`, `audio/wav` or `video/mp4`; needs ffmpeg). WAVs always go with 16-bit samples. Of files by their
  endings: `{"mesh": [".glb", ".obj"], "file": [".pdf"]}`: a 3D model of another format is made a GLB where `.glb` is one of them, any
  other file is refused.
- `mask`: how it reads a mask: `"white"` (white = redraw, the default), `"black"` (black = redraw), `"alpha"` (clear =
  redraw).
- What this provider does differently: `lacks`: inputs and widgets it has no field for (not on the node while it is
  chosen); `max`: `{"image": 4}` fewer of an input; `of`: `{"resolution": ["720p"]}` only these of a widget's choices (or
  of a number's values); `range`: `{"seconds": [5, 10]}`; `map`: `{"aspect": {"16:9": "landscape_16_9"}}` its words for the node's values.

- `rules`: what holds only together with something else, for what `lacks`, `of` and `range` cannot say:

```json
"rules": [
  {"if": "last_frame", "needs": "first_frame"},
  {"needs": ["image", "video"]},
  {"if": ["reference", "!video"], "of": {"resolution": ["480p", "720p"]}, "range": {"seconds": [1, 10]}}
]
```

  `if`: conditions as in templates, on inputs and widgets (by the node's values, not the provider's words); none: always.
  `needs`: one of these inputs or widgets has to be there (or a condition: `"image>1"`). `of`, `range`: all a widget may be then. A request that breaks
  one is refused at the node, which says what to wire or set; nothing is sent, and no value is changed for the user.

An input that is wired but would change nothing in the request (a last frame where only a first frame with it is sent) is
refused at the node before anything goes out: write the body so that it leaves out what the API would not take.

### Any model

A protocol that many services speak (OpenAI's Images API, say) has routes for models it does not know, by what they
make: `"model": "*", "out": "image"` (no `id`, no `doc` needed; `"out": "text"` is `/audio/transcriptions`). Their templates use the usual keys; what a model has and
the template does not name is not on its node while such a provider is chosen. They come after the routes of models the
file names. `having`: only for models with one of these widgets or inputs (`["voice"]`: speech, not music). A model that
needs an input the template does not name is never asked this way.

A provider the user adds in the settings is an address and a key with one of these files as its protocol: its named
routes (with the ids the user gives where they differ there), and for every other model the user says it has, the `*`
route of the model's kind.

Left to itself (its protocol "automatic") the app asks such an address for its list (`…/models`) and tells by the names
which of the models here it has (`reach.rs`): a model's key, title and `names`, and every `id` a route gives it, so an `id` that
is another service's name for the model makes that name known. A list that says at which endpoints it has a model (New
API's `supported_endpoint_types`) settles the protocol per model: `openai-compatible`, `gemini-compatible`, or the file
whose path the relay's own endpoint ends in.

### One model at several services

The same model asks for different things at each, and that is the routes' work, never the node's. What was met, and how it is said:

| what differs | said by |
|---|---|
| names of fields, words and numbers for the same choice | `body`, `map` |
| what it can be set to, what it has no field for | `of`, `range`, `max`, `lacks`, `rules` |
| an endpoint per task or one for all | `variants` |
| files as addresses, base64, a form, the body itself | `as`, `raw`, `upload`, `uploads`, `mime` |
| a list of views or a field each | `body` (`$first`, `$if`) |
| the answer: at once, a task, a task after a task | `flows`, `fetch` |
| the result: an address, a list by type, an archive, a fixed address, a request of its own | `result` |

What it cannot say: a signature's version, or a model there only in some regions, by region (another file, then); an upload of more than two
requests; a service that talks only over a WebSocket. A query parameter that may be missing needs a variant.
