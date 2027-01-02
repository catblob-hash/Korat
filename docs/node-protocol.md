# The node protocol

Korat builds its canvas from a **node library**. No-engine instances use the definitions embedded in the client and the plugins installed for that instance. For a model engine, the client retrieves the library over the studio API. The client supplies the gateway, MCP tool and LLM service nodes in both cases.

- What a node looks like, when its parts show and what it runs is **data**, given by the backend (`backend/nodes`).
- What the app can do by itself (resize a picture, cut a video, read a file) is a list of **abilities** (`app/abilities.json`). A definition names the ability its node runs. Such a node runs in the app, on what is already there: the backend is not asked.
- What the engine does is a node the backend runs. The app sends it as it stands in the library; turning it into the engine's work is the backend's business (`backend/src/nodes/engine`).

This file is the contract between the two. It only grows: a field, an ability or a function that is here stays, and means the same.

## Asking for it

`GET /studio/info` has `"nodes": "<id>"`, the library's id (a hash of all of it), and `"metadata": true | false` (see *What a file remembers*). `GET /studio/nodes` gives the library. The app keeps it by its id, so it is fetched once per version, and an instance's workflows open before (or without) its backend.

`korat-serve nodes` prints the same without starting anything.

```json
{
  "protocol": 1,
  "id": "5f0c…",
  "categories": ["输入输出", "模型", "…"],
  "types": {"latent": {"name": "Latent"}},
  "families": {"qwen": {"name": "Qwen-Image 2.1", "negative": true, "pictures": 5}},
  "files": [{"list": "loras", "name": "LoRA", "node": "load-model", "option": "loras"}],
  "nodes": [],
  "words": {"en": {"加载图像": "Load Image"}},
  "starter": {"version": 13, "nodes": [], "wires": []},
  "workflows": [{"title": "文生图", "about": "Qwen-Image 2.1 Turbo", "workflow": {"version": 13, "nodes": [], "wires": []}}],
  "api": {"models": [], "providers": [], "words": {}}
}
```

| field | what it is |
| --- | --- |
| `protocol` | The version of this contract. It changes only if something here had to change its meaning; an app that does not know the number says that it has to be updated. |
| `types` | Kinds of thing that stay in the backend (a model, a latent): the app carries a reference to them. |
| `families` | Facts about the model families, for the expressions (`f`). |
| `files` | The lists of model files the side panel shows, with the loader and the option a file goes into. `of`, an expression over a file (`it`): only those are meant, so that one list can go to several loaders. |
| `starter` | The workflow a new tab starts with, as a workflow file. Left out: an empty tab. |
| `workflows` | [Workflows that come with the library](#workflows-that-come-with-it): `[{"title", "about", "workflow", "plugin"}]`. |
| `words` | The library's texts in other languages. A text that is not there is shown as it is. |
| `api` | The media models behind APIs and who runs them (`backend/nodes/api/README.md`). Left out with `--disable-api-nodes`. |
| `plugins`, `plugins_wrong` | The backend's [plugins](plugins.md): name, version, `module` (the hash of its file) and size; files that are none, and why. Not there without any. |
| `models` | [The model files it knows](#the-models-it-knows): where each is published. |
| `moved` | Nodes that were Korat's own and are a plugin's now, `{"text-gen": "language-models", …}`: they keep these names in workflows. A front end that misses one knows which plugin to offer. |

## Which library is in use

That of the open instance's backend. The app keeps the last ones by their ids (`nodes/` in its data folder), so an instance opens with its own before its backend answers. The first time, or when the kept one is gone, its workflows wait for the backend; until then their files are neither read nor written, because with another library their nodes would be ones that are not there. When a backend comes back with another library, the open workflows are read anew with it.

A backend's library can become another while it runs, when its plugins do (`"nodes"` in the answers of `/studio/plugins` and `/studio/downloads` is the id it has now). The app takes it when no run is under way.

## The models it knows

`models` is a list of `{"name", "folder", "bytes", "sha256"}`: a file's own name, the model list it belongs to, the size and the SHA-256 of the publisher's file. Korat's own are in `backend/nodes/engine/models.json` (which also has `licence`, `noncommercial` and `from`, the publisher's address, for people), a plugin's in its definition. A workflow is saved with what is known of each model it names.

It says what a file is, not where to get it. Korat offers its own copies alone: compressed without loss (`FILE.korat`, one file for every kernel library), in the projects of [korat-org](https://huggingface.co/korat-org) on Hugging Face, listed in `korat-org/index` by the hash of the original. A model that is not there is not offered, and nothing is fetched from an address a workflow or a plugin names (`plugins/host/src/source.rs`, `backend/src/store/held.rs`).


**MiniMax H3 is the one exception.** Its licence lets a copy be passed on in a part of the world only, compressed or not, so Korat holds none. The files the catalogue has in `Comfy-Org/MiniMax-H3` and `Comfy-Org/MiniMax-H3-Image` are fetched from there, found by their hash all the same, and compressed by a job of the backend's queue once they are there; the original is deleted when the compressed file has given every byte of it back. The two projects stand in the code (`source::THEMSELVES`), and only the backend's own catalogue is asked for an address.

## Workflows that come with it

Korat's own lie in `backend/nodes/workflows`, listed in their order in `backend/nodes/engine/library.json`: one for each thing people come for, with one model for it that Korat recommends (`about` names it). What they name is what Korat holds. A plugin's come after them, with the plugin's title in `plugin`. The app lists them beside the saved workflows, by group; opening one makes a new workflow of the user's own.

They have no prompt in them. Each opens with the window of what is missing on the machine. A file that a model is read beside, though no node lets anybody choose it (the CLIP of SCAIL-2, a language model's `mmproj`), is said on the node that names the model: `"models": [{"name", "folder", "with": "<the model's file>"}]`. It is needed as long as that model is chosen.

## What goes wrong is said

Nothing is dropped silently.

- Each definition is read by itself. One the app cannot read, or that has a field or names an ability, a type, a kind of option or a function this app does not know, is still a node: it is in the workflow with its wires and values, it says what it lacks and that the app has to be updated, and a run that needs it stops there with that message. The other nodes are not affected. (A field whose name starts with `_` is a remark: an app that does not know it passes over it.)
- A node of a workflow that the library does not have stays in the file and on the canvas as it was, with its wires and values, and is drawn as missing. It works again once a library has it.
- The backend's tests check every definition against `app/abilities.json`: an ability that is not there, an input or option it does not have, a choice it does not know.

## A definition

```json
{
  "key": "resize",
  "title": "缩放", "category": "图像", "icon": "Maximize", "about": "…",
  "in": [{"key": "image", "name": "图像", "type": ["image", "mask", "video"]}],
  "out": [{"key": "image", "name": "图像", "type": "image", "as": ["image"]}],
  "options": [
    {"key": "mode", "name": "方式", "kind": "choice", "of": ["宽高", "倍数"], "start": "宽高"},
    {"key": "factor", "name": "倍数", "kind": "float", "min": 0.01, "max": 100, "step": 0.1, "start": 2, "show": "v.mode == '倍数'"}
  ],
  "run": {"app": "image.resize"}
}
```

`key` names the kind in workflow files and is never reused for something else. Also: `width` (280), `preview` (it shows its file or what comes in), `ends` (a run makes what leads to it), `renews` (a run of it changes one of the model lists, named here: the app reads them again), `anew` (its results may be others at every run, as an answer nobody set a seed for: the app keeps none of them for the next run and asks the backend each time, which gives what it has where it knows that nothing would change), `hidden` (known, not offered), `was` (keys it had before).

### Inputs and outputs

| field | what it is |
| --- | --- |
| `key` | Its name in files and requests; unique among the inputs, or among the outputs. |
| `type` | `image` `mask` `text` `video` `audio` `number` `bool` `mesh` `rig` `splat` `motion` `midi` `file` `any` `gateway`, or one of `types`. A list: it takes each of them. |
| `optional` | A run goes without it. |
| `more` | Shows once the input before it has a wire. |
| `option` | The option it feeds; drawn on that option's row. |
| `show` | An expression: whether it is there. One with a wire always is. |
| `name` | A text, or `[[expression, text], …, text]`: the first that holds. |
| `every` | Takes a gateway's wire too (Preview). |
| `takes` | On an input for a model: which files of the list it can use (`it`). |
| `as` | On an output: it is of the kind of what comes into the first of these inputs that has a wire. |
| `with` | On an output: it is there while this input has a wire. |

An input with `insist` that has a wire while it is not there stops the run; else what comes in is left out.

`written` makes the names in a text inputs of the node: `{"option": "text", "as": "template" | "expression", "type": "any", "optional": true}` (`{name}` in a template, the variables of an expression).

Every number, text, colour, switch and choice also has an input of its own that sets it. `"socket": false` on an option takes that away; a choice with `from` has one only with `"socket": true`.

### Options

`kind`: `text` (`lines`: several), `int`, `float` (`min` `max` `step` `start`), `choice`, `toggle`, `color`, `button`, `loras`, `seed` (an `int` with a dice).

A choice has its choices in `of`, or `from`: an expression that gives them. If it gives files of a model list, their names are the choices. `"auto": true` puts an empty choice first (the backend takes its own; an expression instead of `true` says which file that is, for this model); `"fits": true` leaves only the files that every node the loader is wired to can use (their `takes`); `"strict": true` puts a value that is not among the choices back to the first; `"fill": true` picks the first file that fits once the loader has a wire. `called` is `[expression, {choice: text}]`: what choices are called while it holds.

`own` on any option is `[expression, {"name", "min", "max", "step", "start"}]`: the option as it is while the expression holds, for a model that has its own (`{"key": "steps", "min": 1, "start": 20, "own": ["f.group == 'h3'", {"name": "步数（0 自动）", "min": 0, "start": 0}]}`). A value nobody set starts anew when that changes; one somebody set stays.

`start_by` on a number is an expression: what it starts at as the node is wired (no number: `start`). As with `own`, it is only for a value nobody set. A file that does not have the option at all has not set it.

`form` on a text: how it is written (`"0.XX, 0.XX, 0.XX"`), shown while it is empty.

`stages` on a choice: it is the type (`bf16`, `int8`, …) in which the model a loader loads computes these parts. (With `on`, the option of a node that runs a model, as libraries up to 12-26 had it: that of the model at this input. Since 12-28 the loaders have a line of options in its place, a text.) An app needs them only to read files from before there was this option, or from when it stood on the other node.

`"advanced": true`: seldom touched. Such options stand behind one row, 高级, which opens them on the node. While it is closed, one that is not as it starts, was just changed or has a wire is there all the same, and all of them are sent as ever: opening them changes no request. A button that is `advanced` stands with them, any other behind the row.

`loras` keeps `[[file, strength], …]`. `row` are options each of them has besides (as any option, with `show`), set behind a button of their own; a LoRA with one that is set is sent as `{"file", "strength", …}`.

A button opens something of the app's, `opens`:

| `opens` | what it is | what it keeps in the option |
| --- | --- | --- |
| `upload` | a file into the inputs folder | |
| `pick` | the system's file dialog: a file for a [plugin](plugins.md) to read | `<number>/<file name>`; which file that is, only the computer it was picked on knows |
| `precision` | the settings of a language model beyond what the node shows: korat-llm's precision and speed-ups; for one that runs on the image engine, the activation types of `stages` | `precision`, `llm` |
| `layout` | layout boxes on a picture | `[{x0, y0, x1, y1, …}]` |
| `regions` | parts of the picture with a prompt each, drawn as boxes | `[{x0, y0, x1, y1, caption}]` |
| `marks` | points and boxes on what comes into the input `on` | `[{object, x, y / box, frame, keep}]` |
| `path` | a path on the ground, in metres | `[[x, z], …]` |
| `request` | the request of a Custom API node | |
| `address`, `mcp_address` | copies a gateway's address | |
| `link` | a page; `link` is an expression that gives `{text, url}` (`https` only), or `url` is the address itself, the same for everybody: then the host is shown before the option's name. A [plugin](plugins.md) has only the latter. Shown as words, not as a button | |

### The model a node goes by

What a node shows often depends on the model it runs, which another node loads. `model` says where to look, the first that is known:

- `v.<option>`: the file this option names; `first`: with none named, the first there is.
- `in.<input>`: the model of the node wired there. `out`: that of a node it is wired to.
- `kept`: the family it last had. `family.<key>`: this one.

`gives`, written the same way, is what the nodes wired to it go by, where that is something else (a loader of text encoders shows what fits its sampler's model, and hands on its own file).

The entry of that file in the model lists is `m` in the expressions, its family's row in `families` is `f`.

### Expressions

`v.<option>` a value · `d` what `/studio/info` says of the family · `families`, `sets` the library's · `to` what the node is wired to, a list of `{node, input, f, m}` · `in.<input>` the kind of what is wired there, nothing if there is no wire · `out.<output>` whether it has a wire · `m`, `f` the model, its family · `from.<option>` a value of the loader `m` came from · `by.<input>` the node wired there, `{node, v}` (`by.latent.v.streams`: its option) · `said.<input>.<name>` what that node says (its `says`) · `start.<option>` what a number starts at (its `start_by`, `own` or `start`) · `models.<list>` the lists of files · `it` the item at hand.

`and` `or` `not` · `==` `!=` `<` `<=` `>` `>=` · `in` (a list, or a part of a text) · `+` (two lists, two texts) · `*` (two numbers) · `( )` `[a, b]` · `a.b` `a[b]` · `'text'` `12` `true` `false` `null` · `len(x)` · `lower(x)` · `where(list, condition)` · `some(list, condition)` · `first(list)` · `if(condition, a, b)` · `pick(files, names)` (the files of these names, in the names' order; `files` may be a list of lists, a name also a list that begins with it, as a LoRA with its strength is).

What is not there is `null`. `null`, `false`, `0`, `''` and an empty list are false. `a and b` and `a or b` give one of the two, as in Python. Comparing with `null` is false, except `==` and `!=`. An expression never fails and has no effect; it is worked out when a value, a wire or the model lists change, not by a request.

### What a node says

`says` is `{name: expression}`: what a node tells those wired behind it besides its results. Here `v` has only the options that are sent: not one that does not show, nor one that a wire sets. Nothing is handed on by itself, so a node that stands in between says it again: LTX's encoder has `"says": {"fps": "v.fps"}`, a key frame on its condition `{"fps": "said.positive.fps"}`, the sampler that times how often it doubles the rate, and the decoder starts at `said.latent.fps`.

### Before a run

`refuse` is a list of `{"if": expression, "say": text}`: the first that holds stops the run there with that text (`{…}` in it is an expression's value). What can only be told from the data (a picture without transparency) the backend says itself.

## What a node runs

`run` is one of these, or a list of steps:

- `{"app": "image.resize"}`: an ability. Its inputs and options are the node's of the same key; `in` and `with` say otherwise: `"in": {"mask": "shape"}` (the ability's `mask` is the node's input `shape`), `"with": {"method": "lanczos", "side": {"option": "size"}}` (a fixed value, another option). What the node does not have is left at the ability's own. `out` names the ability's outputs in the node's order.
- `{"backend": "text-encode"}`: the backend runs it, see below. (Left out: the node's own key.)
- `{"service": "gateway" | "llm" | "tool"}`: not a step of a run, it is on while its workflow is open.
- A plugin's definition can also say `{"language": "load" | "answer"}`, steps of the backend's on the [language models a plugin describes](plugins.md#language-models); in the library such a node runs `{"backend": "<its key>"}`.
- `{"api": "<model>"}`, `{"api": "custom"}`: a request to a provider, made by the app with the user's key.
- `{"plugin": "<function>", "module": "<hash>"}`: a [plugin](plugins.md)'s function, run by the app on the node's own inputs and options. `GET /studio/plugins/<hash>` gives the plugin; the app keeps it and runs it only if it has that hash. `bands` and `whole` as in the plugin's own `run`. With `net`, a list of addresses, it has the network: such a node has no inputs, and no option of its own takes a wire (`"socket": false`), lists files or picks one.

Steps: `[{"app": "video.frames", "as": "a", "in": {"video": "video"}}, {"app": "image.resize", "in": {"image": "a.image"}, "with": {"side": 512}}]`. `in` may name an output of a step before (`<as>.<output>`); the last step's outputs are the node's. Behind the app's own steps comes one that is somebody else's: that is how a node prepares its inputs on the user's machine before they are sent. A plugin's functions can be several, with the backend's step (`{"backend": …}`) among them, before or behind them: they hand things on by name, and `between`, a list like `in`, names what is neither an input nor an output ([plugins](plugins.md#where-it-runs)). `reads` names the folders of the assets a function reads (`inputs`, `outputs`), `data` the inputs of type `mesh` it has as numbers instead of as a file.

## Abilities

`app/abilities.json` lists them: name, what it does, inputs, options with their own values, outputs. An ability is never removed and never means something else; a new option has a start that does what was done before it. The names are the app's API: `image.resize`, `mask.adjust`, `video.trim`, `audio.mix`, `mesh.simplify`, `text.replace`, `io.save`.

The app says which it has nowhere: it reads the library and finds out what it lacks.

## A request

`POST /studio/prompt` with `"protocol": 1`:

```json
{
  "protocol": 1,
  "nodes": {
    "n1": {"type": "load-model", "inputs": {"dit": "…"}},
    "n2": {"type": "sample", "family": "qwen", "inputs": {"model": ["n1", 0], "seed": 7, "steps": 20}}
  },
  "outputs": [["n9", 0]],
  "preview": true
}
```

- `family` is the key of the family a node goes by, where it has a `model` rule and one is known, and `kind` which of the family's models it is, where the model lists say so.
- `type` is a key of the library, `inputs` the options that show with their values and the wired inputs (`[node, output]`). What a button keeps goes by its option's key. Hidden options are not sent.
- Pictures, texts and files made by the app are nodes of their own: `image` (`data`: data URLs), `text` (`value`), `media` (`data`).
- `outputs` are the outputs somebody takes, by their number in the definition.
- A request that cannot run is answered with 400 and `{"error": text, "node": id}` before anything is loaded.
- The events (`node`, `node_done`, `step`, `output`, `text`, …; `docs/backend-api.md`) name the nodes of the request. A node the backend splits up is one node in them.

Each request must include the node library's `protocol`. Missing or unsupported versions return HTTP 400.

## What a file remembers

What Save, a preview or an MCP tool writes has in it how it was made, as ComfyUI's files do: the workflow as it was when the run was queued. A file dropped on the canvas opens it. `korat-serve --disable-metadata` turns it off for its instance: the app reads `metadata` in `/studio/info`.

It is one JSON text, `{"app": "Korat", "version": …, "workflow": {…}}`, called `korat`:

| file | where |
| --- | --- |
| PNG, APNG | an `iTXt` chunk before the picture's data |
| JPEG | a comment segment (`COM`), `korat:` before it; a long one goes on in further segments, each with its own `korat:` |
| WebP | the EXIF's `ImageDescription`, `korat:` before it |
| MP4, MOV | a `uuid` box of its own at the end of the file, `6b6f7261742d4f728967696e2d763100` |
| WebM, MKV, Opus | the `comment` tag, `korat:` before it (written with ffmpeg) |
| FLAC | the Vorbis comment `COMMENT`, `korat:` before it |
| WAV | `ICMT` in a `LIST` `INFO` chunk, `korat:` before it |
| MP3 | an ID3v2 `TXXX` frame called `korat` |
| GLB | `asset.extras.korat` |

Other formats get nothing. Keys, and which key an API node uses, are never in it. A file sent to a provider by an API node goes without it (`app/src/origin.rs`).

## What a workflow file says of where its nodes come from

A node of a workflow file has, besides its kind, its values and its place:

- `"plugin": {"name": "film-grain", "version": "1.0.0"}`: the plugin it is of, for one that is a plugin's.
- `"models": [{"name", "folder", …}]`: the model files its options name, as they name them, each with [what is known of it](#the-models-it-knows): all of it where the library knows the name (and the file here has that size), else its name and its list.

A node that is not there keeps what the file said of it. A file without these fields opens as it did: the plugin's name is also the part of the kind before the point.

## A backend without an engine

Create one with `korat-serve new <name> --no-engine`. It uses the same instance file, plugin directory, studio interface, job queue and Wasm host as any other instance. Its library omits model inference nodes. It skips the bundled model plugins and starts neither `korat-engine` nor `korat-llm`.

Desktop and iOS clients create no-engine instances directly in the frontend. The app embeds the basic and API definitions at build time. It adds local plugin definitions and owns the gateway, MCP tool and LLM service definitions even when the connected server predates them. Older services that selected a model inline keep those options until a separate model loader is available. The CLI command above remains available for running an independent server.
