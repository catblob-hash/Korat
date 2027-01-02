# Korat on iPhone and iPad

The app in `ios/` is the desktop app's front end for a touch screen: instances, the node graph, assets and settings. There is no Agent in it. It needs iOS 26.1.

```bash
scripts/ios.sh sim      # built and started in the simulator
scripts/ios.sh run      # built and started on the iPhone that is connected
```

## Two parts

- **The core** is the crate `app`, built a third time (`app/src/korat_phone.rs`, `--no-default-features --features phone`) as a static library. Workflows, connections, the queue, the phone's own nodes and the drawing of the canvas are the desktop's code: a workflow looks the same and gives the same on both.
- **Everything around the canvas** is SwiftUI (`ios/Korat`).

They speak through `ios/Korat/Core/korat.h`. What happens at every movement of a finger is a C function of its own (`korat_pan`, `korat_zoom`, `korat_pull`, `korat_frame`). All else is asked as JSON (`korat_ask({"do": "tap", …})`, `app/src/phone/acts.rs` and `pages.rs`). What there is to show is told in pieces (`app/src/phone/state.rs`), each only when it has changed.

## Fingers

| | |
|---|---|
| One finger | moves the canvas |
| Two fingers | zoom and move it |
| A tap on a node | its panel, at the option that was tapped |
| Holding a node, then moving | moves the node; at an edge the canvas goes along |
| Holding, then letting go | the menu |
| Holding a slot, then moving | pulls a wire; let go over the ground for a new node with the wire in it |
| A tap on a slot | the wire waits: move the canvas as far as needed and tap its other end |
| A double tap on the ground | near, to where the finger is; near already: everything in sight |
| A double tap on a subgraph | opens it |

From afar, where the desktop draws nodes without words, a phone writes their names on them, as large as can be read.

A slot's row in the panel lists the slots it can be connected to, so a wire can be made without aiming at all.

## Connecting

A backend on another machine is reached over SSH, which is in the core (`app/src/far.rs`): iOS has no `ssh` to start. The phone has a key of its own, made at the first start and kept in the keychain. With a machine's password, used once and not kept, the key is put on the machine; or its public half is copied (from Settings, or where a login is refused) and put there by hand. A machine that takes no passwords is not asked with one. Private keys can be imported. A host's key is asked about once and remembered.

iOS stops an app soon after it is left. The instance on the other machine goes on while it has something to do, and ends 10 minutes after that. Come back and the connection is made again, the run where it is by then.

## Local instances and plugins

A no-engine instance opens offline. The app embeds the node library and runs WebAssembly plugins with the Pulley interpreter. From an instance’s menu or the workflow menu, open Plugin Store to manage its plugins. The default folder is `Application Support/Korat/plugins/<instance>/` inside the app sandbox.

The gateway, MCP tool and LLM service are frontend nodes. A gateway can expose tools from the open workflow while iOS lets the app run. Model inference still needs a model loader connected to an engine.

## What a phone does not have

- Nodes that need a program beside the app: those that work through ffmpeg or Blender. They are not offered. In a workflow that has them they stay as they are, with the reason on them.
- Some large editors, such as the custom request's. Their options are shown and are set on a computer.

## Building

Xcode's build phase "The core, in Rust" calls `scripts/ios.sh core`. It needs the targets `aarch64-apple-ios` and `aarch64-apple-ios-sim` (`rustup target add`). For device builds, set your development team and bundle identifier in your local Xcode configuration. `KORAT_CONFIG=Release` builds the one to give out.

A debug build runs a script by itself, in a folder of its own that leaves the user's alone (`ios/Korat/Core/Script.swift`): `KORAT_TEST=<name> KORAT_SCRIPT='new;machine {"none":true};create;canvas;add {"key":"resize"}'`.

The core's tests run on the Mac, the interface's in the simulator, with real touches and a picture of every stop in the result (`ios/KoratTests/Walk.swift` says which variables let more of them run):

```bash
cd app && cargo test --example korat_phone --no-default-features --features phone phone::
```

What the core shares with the desktop has the desktop's tests, which want the nodes a phone does not offer as well:

```bash
cd app && KORAT_PHONE_CAN_ALL=1 cargo test --example korat_phone --no-default-features --features phone -- --skip phone::
```

```bash
xcodebuild test -project ios/Korat.xcodeproj -scheme Korat -destination 'platform=iOS Simulator,name=iPhone 17' -derivedDataPath target/ios
```

How fast it is only a phone tells (a 13 Pro Max on 2026-12-29, 60 nodes: 120 frames a second, 1 to 2 ms of the main thread each, 125 MB, nothing at rest). The step `bench` of a script prints it, `devicectl` starts the app with one and takes pictures of the screen:

```bash
xcrun devicectl device process launch --console --terminate-existing --device <id> -e '{"KORAT_TEST":"look","KORAT_SCRIPT":"new;machine {\"none\":true};create;canvas;add {\"key\":\"resize\"};bench zoom"}' dev.mewrk.korat.ios
xcrun devicectl device capture screenshot --device <id> --destination phone.png
```

Text on a phone's screen is drawn at fewer sizes than on a desktop's and on whole pixels, and a frame draws no more than 14 new glyphs (`TextCtx::new_a_frame`): zooming gives all of it a new size with every frame.

Things that went wrong once:

- **A closure of the main actor, called on another thread, ends the app.** Everything here is the main actor's unless it says otherwise. What a system framework calls on a queue of its own (a colour asked for while SwiftUI draws, the photo library, a background task) is `nonisolated` or `@Sendable`.
- **A menu whose button is as wide as its sheet hides the sheet** while it is open (iOS 27). The menus in the panel are over a part of their row.
- **The layer is never asked for a picture** (`nextDrawable`, which wgpu's surface calls). It waits for the screen on the main thread, most of every frame at 120 Hz, and the simulator does not show it: measure on a phone. `CAMetalDisplayLink` hands the pictures over (`app/src/phone/turn.rs`). While it follows the layer, `nextDrawable` and `maximumDrawableCount` throw, so wgpu configures the surface once and never again.
- **No gesture holds touches back** (`delaysTouchesEnded`): UIKit 27 fell over a double tap that did.
