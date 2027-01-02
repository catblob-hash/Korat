# Plugins

A plugin adds nodes to Korat. It is one file, `<name>.wasm`, written in Rust. The same file runs on macOS, Windows and Linux; whoever uses it installs nothing else.

Open **Plugin Store** from an instance or workflow. On iPhone and iPad, use the instance’s More menu or the workflow menu. The scope buttons show all compatible plugins, installed plugins, those used in the workflow, missing plugins and available updates. Each tag counts distinct plugins in that scope.

Use the switch on the card to turn an installed plugin on or off. An arrow beside it indicates an update. Select a card to see the plugin’s nodes and repository, then choose a source and version. Each time you open a plugin the newest compatible version is selected. You can also remove it from the bottom of the detail view.

A `.wasm` file put into the plugins folder by hand counts from when somebody looks at the list, or from the next start.

**Each instance has its own plugin folder.** The default is `$KORAT_HOME/plugins/<instance>/`, normally `~/.korat/plugins/<instance>/`. With an engine it is on the backend machine. A no-engine client uses the same layout locally, under Application Support/Korat on iOS. Deleting the instance removes its managed folder. A custom `--plugins-directory` is retained.

For a remote instance the app verifies the fetched module and caches it under `nodes/plugins/<hash>.wasm`. Local no-engine instances load the verified file directly from the installation folder. They run ordinary Wasm steps in the client sandbox, including steps marked `"on": "backend"` that use `models/plugin_models`. Engine-dependent operations still need a model engine.

In that folder a plugin is `<name>.wasm`, one version of it at a time. One that is disabled lies in `disabled/`. `<name>/` is what the plugin has of its own: it stays whatever is done with the plugin, and goes when it is deleted. The folder button of the list opens it when it is on this computer.

```bash
korat-serve plugins <instance>                      # JSON: the folder, what is in it, and what is wrong with a file that is not used
```

```bash
korat-serve plugins <instance> updates              # those of which there is a newer version that runs here
korat-serve plugins <instance> update               # ... and all of them updated; or by name
korat-serve plugins <instance> index                # what there is to install, for this backend
```

```bash
korat-serve plugins <instance> install --version=1.0.0 picture-and-video-model-executor
korat-serve plugins <instance> install --source=github picture-and-video-model-executor   # also update, enable, disable, remove; several names at once. A running instance takes it when its list is next looked at
```

`--plugins-directory DIR` names another folder, `--disable-plugins` starts the instance without any.

## Where it runs

On both sides. The file lies with the backend, and a plugin is neither the app's nor the backend's: each of its functions says where it is (`on`), so one plugin has software of its own on either side, at work at the same time.

| `on` | where | for |
| --- | --- | --- |
| `"app"` (left out: this) | On the computer that asks: the app fetches the plugin once, by its hash, and runs it itself. Pictures do not cross the network for it. | whatever needs nothing of the model folders; the assets; files its user picks; the network |
| `"backend"` | On the backend's machine, as a step of its graph. | model files |

```json
"run": {"plugin": "look", "on": "backend"}
```

A node can go through several functions, some here and one there:

```json
"out": [{"key": "image", "name": "Image", "type": "image"}],
"between": [{"key": "small", "type": "image"}],
"run": [
  {"plugin": "prepare", "reads": ["outputs"]},
  {"plugin": "infer", "on": "backend"},
  {"plugin": "finish", "bands": 8}
]
```

They run one after the other, and work with names. A function gets, under each name, the latest there is: what came into the input, or what a function before it gave. What it gives takes that place, for the functions behind it and, at the end, for the node's outputs. `between` are names that are neither inputs nor outputs: what the functions hand to each other. Korat carries it all from one side to the other; the functions never speak to each other. One of them at most is on the backend, which takes and gives pictures, masks and texts. The example's `develop` does this.

An instance without an engine can run a plugin function with `"on": "backend"` on its CPU, including steps that read the backend’s model folders. Nodes that require a kernel library or model inference need an instance with an engine.

## Writing one

The complete example is [`plugins/examples/film-grain`](../plugins/examples/film-grain), [`open-pictures`](../plugins/examples/open-pictures) one that has the network, and [`model-tools`](../plugins/examples/model-tools) one for 3D models; each has the built file beside it.

`Cargo.toml`:

```toml
[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
korat-plugin = { git = "https://github.com/korat-org/Korat", tag = "v1.0.0" }

[profile.release]
lto = "fat"
codegen-units = 1
panic = "abort"
strip = "symbols"
```

`.cargo/config.toml` (without SIMD the kit does not build: work on pixels would take many times as long):

```toml
[build]
target = "wasm32-unknown-unknown"
rustflags = ["-C", "target-feature=+simd128"]
```

`plugin.json` says what the plugin is and what its nodes look like. A definition is written as Korat's own are ([node protocol](node-protocol.md#a-definition)):

```json
{
  "name": "invert",
  "version": "1.0.0",
  "about": "Negatives",
  "nodes": [
    {
      "key": "invert", "title": "Invert", "category": "Film", "about": "The negative of a picture",
      "in": [{"key": "image", "name": "Image", "type": "image"}],
      "out": [{"key": "image", "name": "Image", "type": "image"}],
      "options": [{"key": "much", "name": "Strength", "kind": "float", "min": 0, "max": 1, "step": 0.05, "start": 1}],
      "run": {"plugin": "invert", "bands": 0}
    }
  ]
}
```

`src/lib.rs`:

```rust
use korat_plugin::{Call, Result, plugin};

plugin!("../plugin.json", { "invert" => invert });

fn invert(call: &mut Call) -> Result {
    let much = call.number("much")? as f32;
    let mut image = call.image("image")?;
    for p in image.pixels.chunks_exact_mut(4) {
        for c in &mut p[..3] {
            *c = (*c as f32 + (255.0 - 2.0 * *c as f32) * much + 0.5) as u8;
        }
    }
    call.give("image", image);
    Ok(())
}
```

```bash
rustup target add wasm32-unknown-unknown
```

```bash
cargo build --release
```

The file is `target/wasm32-unknown-unknown/release/<name>.wasm`. A function can be tested without Korat: `Call::with(options).and("image", image)` makes a call, `given` looks at what it gave (the example's tests).

### `plugin.json`

`name` and each `key`: small letters, digits, hyphens (not `disabled`). In workflow files and in the library a node is `<name>.<key>`, for good. `words` has the texts in other languages, `{"en": {"图像": "Image"}}`. A node with no `category` stands under Plugins.

The plugin itself can also have:

| field | what it is |
| --- | --- |
| `title`, `author`, `licence`, `home` | What the list of plugins shows, and its page. `words` has the title in other languages. |
| `api` | The least `api` of a backend it needs ([backend home](backend-api.md)); left out: 6. |
| `models` | The model files its nodes read, by what they are: `[{"name", "folder", "bytes", "sha256"}]`, as [the library has them](node-protocol.md#the-models-it-knows). A workflow that names one that is not there can have it fetched if Korat holds a copy. Each has to be said whole, or the plugin is not loaded. |
| `language` | It [describes language models](#language-models): `{"describe": "<function>"}`. |
| `workflows` | Workflows that show what it is for: `[{"title", "about", "workflow": {…}}]`, each a workflow file as the app saves one. They are checked, and the app lists them under the plugin's title. |

`run` names the function (left out: the node's own key):

| field | what it is |
| --- | --- |
| `plugin` | The function, as `plugin!` lists it. |
| `on` | `"app"` (left out: this) or `"backend"`: [where it runs](#where-it-runs). |
| `bands` | The node goes over a picture. Korat cuts it into bands, one for each core, gives each band this many rows more at its edges, and puts the results together. |
| `whole` | Inputs that are given with their whole list at once (`call.images("frames")`). Without it a node is called once for each item, as every node of Korat's is, with the items spread over the cores. |
| `reads` | The folders of the assets it reads: `inputs`, `outputs` ([files](#files)). |
| `net` | The addresses it asks ([the network](#the-network)). |
| `data` | Inputs of type `mesh` that are given as data, not as a file ([3D models](#3d-models)). |

It can also be a list: [abilities](node-protocol.md#abilities) of the app's first, then functions of the plugin's, on either side ([where it runs](#where-it-runs)). What the slots carry is a closed list, the same for every plugin:

| type | into a node | out of a node |
| --- | --- | --- |
| `image`, `mask` | pixels and their size, four bytes or one a pixel (an HDR picture as it is shown) | the same |
| `audio` | samples, their rate, the number of channels | the same |
| `text` | text | letters, lines and tabs; signs that a terminal or a layout would obey are taken out |
| `number`, `bool` | a number, a switch | the same; a number that is none is refused |
| `mesh` | the vertices, faces, UVs and materials of a 3D model, as lists of numbers, where the function's `data` names the input; else the bytes of the file it came in | the lists of numbers |
| `rig` | what moves a mesh: bones, weights, animations, as lists of numbers | the same |
| `video`, `splat`, `motion`, `midi`, `file` | the bytes of the file | **never** |

A node gives data, not files: a file can hold anything, a program among it, and what it is called says nothing about it. Files are written by Korat, from the data. A film leaves a plugin as its pictures and its sound, and Create Video makes it one; a 3D model leaves as its mesh, its textures and its rig, and Save 3D Model makes it one. A function on the backend takes and gives `image`, `mask` and `text`.

### 3D models

Work on 3D models is the plugins': Korat itself loads them, poses them, makes pictures of them, saves them and hands them to Blender. On the wires a model is four kinds of data, each with an output and an input of its own:

| | type | what it is |
| --- | --- | --- |
| mesh | `mesh` | vertices, faces, normals, UVs, vertex colours; the materials, without their textures and normal maps |
| textures | `image` | a list: one picture for each of the mesh's materials, in their order. A material that is only a colour has a picture of that colour |
| normal maps | `image` | the same, or an empty list |
| rig and animation | `rig` | a skeleton, how each vertex hangs from it, the animations key by key. It is of one mesh and of no use without it |

A node takes and gives those it has something to do with; its user wires the others past it. `plugins/examples/model-tools` has one that gives a mesh with fewer faces and one that gives a rig:

```json
"in": [{"key": "mesh", "name": "Mesh", "type": "mesh"}],
"out": [{"key": "rig", "name": "Rig", "type": "rig"}],
"run": {"plugin": "sway", "data": ["mesh"]}
```

```rust
let mesh = call.mesh("mesh")?;                 // Mesh { parts, materials }
for part in &mesh.parts {
    part.positions; part.faces; part.uv;       // Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[f32; 2]>
}
call.give("rig", Rig { bones, skins, parts, animations });
```

- Metres, right-handed, Y up, the front towards +Z; colours that are not in a picture are linear. As in glTF.
- The mesh stands as its rig bound it. A rig that is given is of the mesh given with it, or else of the mesh that came in: it has weights for each of its parts, and for each vertex of them.
- A mesh that is given can have other vertices than the rig it came with: where the shape is the same, the vertices hang from the bones as the nearest ones did.
- Korat looks a model through before it writes it: lists of different lengths, a face or a weight that names what is not there, and the node stops with what is wrong.
- What came whole (from a program over MCP, from a request its user wrote) has its textures in the mesh's materials still.

### Files: weights of a model

`call.open(path)` opens a file to be read. There are these places, each on the machine the node runs on, and no others:

| path | what is there | for a node on |
| --- | --- | --- |
| `own/<name>` | the plugin's own folder: `<plugin>/` in the instance's plugins folder. For a function with the app whose backend is on another machine: `plugins/<number>/<plugin>/` in the app's data folder | both |
| `models/<list>/<name>` | the model folders: `models/loras/x.safetensors`. `plugin_models` is a folder there for what only plugins read. A compressed model (`x.safetensors.korat`) is opened under its own name and reads as the original, but for the weights themselves, which only the engine decodes | the backend |
| `inputs/<name>`, `outputs/<name>` | the app's assets: what its user brought in, and what was made. The function says that it reads them: `"reads": ["inputs", "outputs"]` in its `run` | the app |
| `picked/<option>` | any other file, which its user picked in an option of kind `file` | the app |

```json
"options": [{"key": "weights", "name": "Pick the weights…", "kind": "file"}]
```

```rust
let weights = call.open("picked/weights")?;   // Read + Seek
weights.read_at(&mut layer, offset)?;         // or by its place, from the disk straight into the buffer
```

`call.list(folder)` gives the files of `own`, `inputs`, `outputs` or `models/<list>`, the newest first, with their sizes and times:

```rust
for file in call.list("outputs")? {
    let bytes = call.open(&format!("outputs/{}", file.name))?;   // reads as any file does
}
```

A node whose function says that it reads the assets runs again when something in them has changed. Without `reads` it gets none of them, so that no result is old without anybody knowing.

An option of kind `file` is a button that opens the system's own file dialog (in a browser, the browser's, and the file is uploaded). That is the only way to a file outside the folders. What was picked is kept on that computer, for that plugin; the workflow has a number and the file's name, never where it is. A workflow from somebody else opens nothing: its number stands for nothing here, and the node asks to pick again.

A link to a page, for a manual or the source: `{"key": "site", "name": "Manual", "kind": "link", "url": "https://example.com/manual"}`. The address is written out, `https`, and leads to a host with a plain name of at most 32 signs. It takes no expression and no `show`, but can stand behind 高级 (`"advanced": true`).

For a list of model files, a choice: `{"key": "weights", "kind": "choice", "from": "models.plugin_models"}`, and `call.open(&format!("models/plugin_models/{name}"))`. For several LoRAs, each with a strength: `{"key": "loras", "name": "LoRA", "kind": "loras", "from": "where(models.loras, it.family == 'qwen3_tts')"}` (the option is always called `loras`), and `call.loras("loras")` gives the files and strengths of those that are on (a model as a plugin).

A model that Korat compressed is listed and opened under its own name, and what is not weights reads as ever.

A file can be far larger than the 4 GB of memory a call has: read it as you go. A call starts with nothing in memory, so a node that loads much should take its list whole.

### What every call needs

A dictionary, a tokenizer, a table worked out of a file: a call has memory of its own and would make it anew each time. `call.warm(make, "words")?` makes it once. The first call that wants it makes it for itself, and Korat has it made again beside it, by an instance that sees the plugin's own folder and the models but no inputs and no options; that memory is what the next calls begin with.

```rust
static WORDS: Ready<Words> = Ready::new();
plugin!("../plugin.json", { "speak" => speak }, warm: make);

fn make(call: &Call, what: &str) -> Result { WORDS.put(what, Words::read(&mut call.open("own/words.bin")?)?); Ok(()) }

let words = WORDS.get("words")?;   // in the function, behind call.warm
```

It is for functions without the network, and holds 256 MB at most.

### A sound while it is made

Whoever asks Korat's speech API for sound as it is made hears a node's `audio` before it is whole. `call.is_heard()` says whether somebody listens, `call.so_far("audio", from, &part)` gives the next values. The output has the same ones in the end.

### Speech with several takes

[Drama 3](https://github.com/korat-org/korat-plugin-drama-3) declares `"needs": {"dialogue": 1}`. Its single backend step uses `"form": "dialogue"`. The step has optional text, preceding audio and audio to mend as inputs, and returns audio and subtitles. The host supplies the planning function with a JSON `request` containing text, settings and recording indices and lengths. The function returns its `graph` as JSON text.

A graph lists `takes` in order. Each specifies its frame limit, line count and a prompt made from words, recordings and earlier takes. An optional `sound` selects up to three segments for the final edit. Recording ranges use half-open frame offsets. Literal strings in a words array are tokenized separately so that a vocabulary merge cannot cross their boundaries. The [host](../backend/src/dialogue.rs) checks each reference and range. It keeps file access, token IDs, audio samples and the running decoder on the host side. Loading a saved speech workflow uses the same planner natively.

### Language models

A language model is not run by a plugin but [described](kernels.md): what lies at a path, which network that is, how it is spoken to. Korat's engine and backend do the rest, and nothing of the plugin runs while the model answers. A plugin that describes some says so in `plugin.json`, and has nodes that run the backend's steps on them:

```json
"needs": {"network": 1},
"language": {"describe": "describe"},
"nodes": [
  {"key": "load", "title": "Load LLM", "out": [{"key": "llm", "name": "LLM", "type": "llm"}],
   "options": [{"key": "model", "kind": "choice", "from": "models.llm"}, {"key": "args", "name": "Options", "kind": "text"}], "run": {"language": "load"}},
  {"key": "answer", "title": "Text Generation", "in": [{"key": "llm", "name": "LLM", "type": "llm"}, {"key": "prompt", "name": "Prompt", "type": "text"}],
   "out": [{"key": "thinking", "name": "Thinking", "type": "text"}, {"key": "reply", "name": "Reply", "type": "text"}], "run": {"language": "answer"}}
]
```

| `run` | inputs | outputs, all of them and in this order | options |
| --- | --- | --- | --- |
| `{"language": "load"}` | | `llm` | `model`, `loras`, `args` |
| `{"language": "answer"}` | `llm`, `image_1` to `image_4`, `images`, `video`, `prompt`, `system` | `thinking`, `reply` | `prompt`, `system`, `together`, `args` |
| `{"service": "llm"}` | `gateway`, `llm` | | `enabled`, `name`, `protocol` |

`needs.network` identifies the version of the network description the backend can read. Such a node can also say `ends`, `anew` and `model` ([a definition](node-protocol.md#a-definition)). The [official plugin](https://github.com/korat-org/korat-plugin-language-models) keeps the original workflow names `load-llm`, `text-gen` and `llm-serve`. Language models require an enabled provider. The service reports missing providers in `GET /studio/info` under `lacks`.

**The function** gets two options and gives one text, or two:

| | |
| --- | --- |
| option `path` | a place among the models: `models/llm/<folder or file>` |
| option `whole` | `false`: a first look, for a list of models. Headers and small files, no tokenizer. `true`: the model is being opened |
| output `description` | JSON, below. An empty object: none of this plugin's |
| output `tokenizer` | JSON: the tokenizer.json made for a model that has only a vocabulary (a GGUF file). Only with `whole`, only if `words.tokenizer` is `{"made": true}` |

It opens and lists files beneath the folder its model's folder is in: files that end in `safetensors`, `gguf`, `json`, `jinja`, `txt`, `x16`, compressed ones under their own names. For it `call.list` gives what lies in one folder, those below it with a `/` behind their names. The answer is kept until one of the files it opened, asked for or listed is another (its size, its time), so a folder of fifty models is described once. If several plugins describe models the official one is asked first, and the next where it says `{}`.

A text leaves a plugin without the signs nobody sees, and some tokens are such signs: write the JSON in ASCII, with `\u` for the rest.

| field | what it is |
| --- | --- |
| `model` | The path that is the model, where the one asked for means another: the weights inside a model's folder, a folder that only holds one file |
| `kind` | Its family, a word. Left out: not one of this plugin's models (`refused` can still say why, for a folder somebody asks for by name) |
| `about` | What a list shows beside its name: its family and how its weights lie |
| `refused` | Why it does not run as it lies there: a missing part, weights of a type the engine has not |
| `context` | The longest sequence it takes, in tokens |
| `files.weights` | The files its weights are in |
| `files.sight` | The encoder of its pictures, where that is a file of its own (llama.cpp's `mmproj`) |
| `files.guesses` | Block drafters that fit it, `[{"file", "most"}]`, the one it runs with first; `most`: the tokens it guesses |
| `network` | [`network.h`](../engine/src/llm/network.h): `{"network": 1, "form", "hidden", "layers", "vocab", …}`. A field left out has the engine's own value; one it does not know is an error |
| `sight` | [`sight.h`](../engine/src/llm/sight.h): `form` (`qwen`, `mistral`, `muse`), the encoder's numbers (`width`, `heads`, `layers`, `mlp`, `patch`, `merge`, `out`, …), `pictures` and `videos`: how they are cut (`least`, `most` pixels; `cells`; `longest`; `mean`, `std`; of videos `fps` and the least and most `frames`), `tokens`: `{"image": {"id", "name"}, "video", "open", "close", "line", "last"}`, by number or by text; `film`: what stands around a video and between its steps |
| `takes` | What a loader can set: `experts` (it has some), `lossy` (its speed-ups), `kv` (what keys and values can be kept in, the default first), `kv_places`, `guesses` (tokens its own next-token layer guesses at most), `stored` (`{"layers", "sight"}`: the types its weights are in, which activations chosen alone go with), for a GGUF file `weights` and `activations` (the types it can be converted to, and those its own go with), `as_made` (options of `korat-llm` where nobody has said otherwise) |

`words`:

| field | what it is |
| --- | --- |
| `tokenizer` | `{"file", "form"}`: `tokenizer` (tokenizer.json), `vocab` (vocab.json with merges.txt and tokenizer_config.json beside it) or `tekken`; `{"data", "set"}`: one Korat ships (`qwen35_tokenizer.json`, `qwen3vl_tokenizer.json`, `muse_tokenizer.json`) with other values in some fields; `{"made": true}`: the second output; `{"lacks": "…"}`: why there is none |
| `templates` | Chat templates by name (`default`, `tool_use`), Jinja as transformers has it. What one can do (functions, thinking, efforts, how it writes calls) is found out by trying it |
| `specials` | `bos_token`, `eos_token`, … as the templates read them |
| `ends` | The tokens that end a reply, by number or by text. The one the template puts behind a turn is added |
| `bos`, `bos_added`, `bos_first` | The token a plain text begins with; whether it does (left out: as the tokenizer's file has it); whether a conversation gets it too where its template does not write it |
| `sampling` | What a request that does not say gets: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, `max_tokens`; under `thinking` what is other while it thinks |

A template can say itself where a prompt is worth keeping for the next one that begins the same way: `{{ keep() }}`, in front of a special token. One that does not is tried with other conversations, and the prompt is kept as far as they agree.

What a description says is believed no more than any answer of a plugin's: the files it names have to be there and beneath the folder it was given, the numbers have to be ones a network can have (the engine looks again), names go through a list, and nothing it says becomes anything but an option of `korat-llm` that is on one.

### Picture and Video

The [official picture plugin](https://github.com/korat-org/korat-plugin-picture-and-video/blob/main/plugin.json) owns 26 workflow nodes and the [family table](https://github.com/korat-org/korat-plugin-picture-and-video/blob/main/families.json). The keys in saved workflows stay the same. The backend checks the installed node definitions against the contract it supports.

The sandbox calls `lower` once per workflow containing picture nodes. It receives their settings, connections, model families and the kind of each media input. It can expand a node into several operations, for example adding a second encoder or assembling the references of a video. It receives no file handles, engine channel or network access. The host checks the scope of the returned nodes, their operations, wires, loaders and outputs. The native part of the same crate runs those operations through [Host](https://github.com/korat-org/korat-plugin-picture-and-video/blob/main/src/host.rs). The generation API builds a graph directly in that crate. Picture and video workflow nodes require the enabled Wasm plugin.

Run `cargo build --locked --release --target wasm32-unknown-unknown` from each plugin's folder. The resulting files are `language.wasm` and `korat_pictures.wasm`. Publish these as `language-models.wasm` and `picture-and-video.wasm` respectively. The service tests accept absolute paths in `KORAT_LANGUAGE_WASM` and `KORAT_PICTURES_WASM`. With Python 3 and ffmpeg installed, `cargo test -p korat-serve everything_the_engine_is_asked -- --include-ignored` replays the full picture and video record.

To replay the public graphs exported by the app, run these commands from the repository root. Setting the two Wasm paths above exercises the installed modules.

```sh
export KORAT_DUMP_REQUESTS="$(mktemp -d)"
cargo test --manifest-path app/Cargo.toml --bin korat-web --no-default-features --features web dump_requests_4 -- --include-ignored
cargo test -p korat-serve app_requests -- --include-ignored
```

### The graphics card

`call.gpu()` opens it, on whatever machine the node runs: Metal, Vulkan or DirectX 12, the same code for all. Work is written as compute shaders in [WGSL](https://www.w3.org/TR/WGSL/):

```rust
let gpu = call.gpu()?;                                  // an error on a machine without a card
let shader = gpu.shader(include_str!("glow.wgsl"))?;
let (picture, made) = (gpu.holding(&image.pixels)?, gpu.buffer(image.pixels.len())?);
gpu.run(shader, "main", &[&picture, &made], [w.div_ceil(8), h.div_ceil(8), 1])?;
gpu.read(&made, 0, &mut image.pixels)?;                 // waits until it is done
```

`gpu.load` fills a buffer straight from an opened file, so that weights need not fit into the plugin's memory. `gpu.about` says what the card can do (`f16`, `subgroups`, sizes). Calls take turns on the card. A shader has the buffers it is given and nothing else: what it reads or writes outside them goes nowhere, and memory is zeros when a call gets it. A shader that does not end holds the card up until the system ends it, and other work on that card with it.

### The network

A request takes data along: in what it sends, in its address, even in which of two addresses it asks. So a function that has the network has nothing of its user's to send:

```json
"options": [{"key": "query", "name": "Search", "kind": "text"}],
"run": {"plugin": "find", "net": ["https://api.example.com/v2/search", "https://pictures.example.com/files/"]}
```

```rust
let found = call.get(&format!("https://api.example.com/v2/search?q={}", encoded(&call.text("query")?)))?.ok()?.json()?;
```

- `net` are the addresses it can ask, written out: `https`, a host with a plain name, a path. One that ends with `/` holds for what lies beneath it, any other for itself and a question after it. A request to anything else, or one that is led on to anything else, fails. So does one to this machine or the networks it is in.
- The node has no inputs, no wires into its options, no files and no graphics card. What the function knows is what is typed on that node. The hosts it asks stand on the node.
- What it gives goes on through the outputs, into nodes that see data and have no network. Nothing comes back.
- `call.get` and `call.post` (JSON, a form, a text), 256 requests a call, 64 MB an answer. Nothing says who asks but `korat/<version>`; there are no cookies and no headers of one's own. It runs with the app.
- Korat's own providers and their keys are out of reach: a plugin cannot use them, and does not see that they are there.

**Korat's list** ([`sites.rs`](../plugins/host/src/sites.rs)) has the addresses that are asked without a question: sites that are not the plugin's author's and tell nobody what was asked, for `GET` alone; and for links, the files and folders of projects on GitHub, and the pages of getkorat.com. If a plugin names any other address, its user is asked each time the instance is opened: the question lists all of those addresses, and the plugin is enabled for this time, always, or not. Until then none of its nodes runs and none of its links opens. An address more in a new version, and the question comes again. A site is added to the list by a pull request; the file says what it has to be.

The addresses are read from the file, without running it, so none can be missing from the question: a function that puts another together asks it in vain.

## The index

The in-app plugin manager reads the [versioned catalog](../plugins/catalog.json). Each version lists one Wasm file, any attachments, the supported hosts and the SHA-256 digest and byte length of every registered file. To [register a repository](registration.md), submit its public URL. The catalog reads English metadata from the project, tags from repository topics and an excerpt from the README. Add a preview image to the repository or let the app display a card with your name and the project title. The automated checks verify ownership and release consistency. They do not evaluate plugin behavior.

Choose a download host for each plugin. If the connection fails or verification fails, Korat starts over on the next host for that version. For development, `KORAT_PLUGINS_INDEX` accepts a schema 2 catalogue with relative filenames beside it.

## What a plugin can reach

Its data. That is the one boundary there is, and it holds for all the places a plugin runs in:

- A plugin is WebAssembly. Its addresses are 32-bit numbers into a memory of its own, which lies in a stretch of address space longer than any address it can make, with nothing else in it. The processor keeps it in; no check is made and none costs time.
- **What it has made leaves by the outputs of its node, and by nothing else** (one that has data; those with the network have none; the beginning of a sound can go to whoever listens to the job before the rest is made). Korat fetches them from the plugin's memory when the function has ended, those the definition names and no others, as data of the kinds above. There is nothing such a function could call that takes data away: no connection to this or any other machine, no file to write, no log, no program to start. Its calls read files, or work in graphics memory of its own; a module that asks for anything Korat does not have is refused before it runs.
- **It reads in the folders above**, by itself: nobody is asked and nothing is picked. A path is parts with `/` between them, none of them `..`, a drive, a stream or a device's name; everything else opens nothing.
- Its definition cannot have Korat do it either. What a plugin's definition may say is a list (inputs, outputs, plain options, links, words); an address that is worked out, the names of the user's keys, a gateway's address are not on it.
- **An address carries data**, so a link is one written out in the plugin's file, the same for everybody: nothing of its user's has a part in it, nor in whether the link is there. It opens in the system's browser (in a browser, in a tab of its own), only when its user clicks it, and the host it leads to stands before its name.
- **A function has the network or data, never both** (below).
- When it fails it can say why, in 500 characters at most: that is the node's error, shown where the error of any node is.
- What goes on from there is the workflow's: an output wired to a node that asks a provider is sent to that provider, because its user wired it so.
- The app runs a plugin only if the file has the hash the library names.
- What a plugin gives is checked as what a stranger sent: places and lengths against its memory, sizes against bytes, its kind against the output's.
- Every call has a memory of its own, which goes with it.

The arithmetic behind this is a few small functions (`plugins/host/src/pure.rs`), and the tests go through every value they can get rather than some of them: every height of a picture in every number of bands, every pair of sides, every sum near a power of two, every name of up to seven of the signs that could lead out of a folder, every way to go on from an address in seven of the signs that could lead away from it, every network of IPv4, every sign a text can have. `plugins/host/tests/sandbox.rs` has plugins that try to get out.

What it does not do:

- A plugin can give wrong results, and it can hide what it was given in what it gives, in the lowest bits of a picture say. Nothing can keep data out of data. What it can hide is what it could read: what came into its node, and the folders above. Keep nothing secret in those.
- It can ask its user, in a picture or a text, to type something on a node with the network. What is typed there goes to the hosts the node shows. On Korat's list that is a site that keeps it to itself; an address that was enabled gets it.
- It can put words into a text that are meant to mislead a language model that reads it.
- It runs in Korat's own process, so the boundary is as good as the compiler that makes its code, [Wasmtime](https://wasmtime.dev), which Korat does not prove.

## Speed

No process is started and nothing is sent anywhere: data is copied once into the plugin's memory and once out of it. The numbers are from an Apple M-series Mac, a picture of 3840 × 2160:

| | |
| --- | --- |
| compiling a plugin (once for each start of Korat) | 3 to 18 ms |
| starting a call | 0.02 ms |
| copying the picture in and out | 2.3 ms |
| the example's film grain, one core | 22 ms |
| the same in bands over all cores, all of the above counted | 4.9 ms |
| the example's halation on the graphics card, 60 pixels wide, there and back counted | 31 ms (37 ms on an RX 9070 XT) |

Code full of branches is as fast as it would be in Korat itself. Loops a compiler makes vectors of take up to 2.5 times as long on one core (128 bits is the widest WebAssembly has); in bands over the cores that is made up for.

- Set `bands` for whatever goes over pixels. A pixel must go by its place in the whole picture (`call.first_row()` and the row in the band), never by its place in the band: how many bands there are differs from machine to machine, the result must not.
- Take values out of the call (`call.image`) and change them in place: they are handed over, not copied.
- There are no threads inside a call: bands, lists and the graphics card are what there is for work side by side.

## Updates

A plugin is updated from its author's releases ([the index](#the-index)): `GET /studio/plugins/updates` says of which plugins there is a newer version, `POST /studio/plugins {"do": "update"}` updates all of them, with a `name` that one. The manager has a button for each and, where there are several, one for all.

The new file is fetched and checked by its hash, then read as Korat reads a plugin; only when it can be used does it take the place of the old one, once no job works with that. A plugin that is switched off stays so, and its own folder stays as it is. Nothing is updated by itself.

**A version runs where its kernels are.** A plugin that [runs a model](kernels.md) says which kernels it is written for:

```json
"needs": {"kernels": 1, "ops": {"conv1d": 1, "add": 1}}
```

`kernels` is the version of the library's interface, `ops` the ops it uses with their versions (`korat-engine kernels` prints what the kernel library at hand has). A version whose needs are not met is not offered: the newest that runs is. One that was put into the folder by hand, or whose kernel library became another, is not used, and the manager says which kernels are missing. An op keeps its fields and its bits for as long as its version, so a new kernel library does not break a plugin that is there; it makes it faster.
