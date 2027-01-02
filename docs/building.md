# Build Korat 1.0.0

Use a recent stable Rust toolchain. Check out the official plugins at the revisions pinned by the service.

```sh
git clone --branch v1.0.0 --recurse-submodules https://github.com/korat-org/Korat.git
cd Korat
cargo test --workspace --locked
cargo build --release --locked -p korat-serve
cargo build --manifest-path app/Cargo.toml --release --locked
```

The desktop app embeds its node library. Local workflows without a model engine need only the app.

## iPhone and iPad

Open `ios/Korat.xcodeproj` with Xcode and install the Rust targets described in [Korat on iOS](ios.md). Run `scripts/ios.sh sim` to try the app on an iPhone simulator. For a device build, set `DEVELOPMENT_TEAM` in a local `ios/Team.xcconfig` and use a bundle identifier registered to your team.

## Engine on Linux x86-64

Install HIP headers and hipcc, CMake 3.24 or later, Ninja and nlohmann/json. Download the [link interface](https://github.com/korat-org/korat-rdna4/releases/download/v1.0.0/libkorat-gpu-link.so) to the project root. The interface is only used for linking.

```sh
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=hipcc -DKORAT_LINK="$PWD/libkorat-gpu-link.so"
cmake --build engine/build --target korat-engine korat-llm
```

To test, extract the service archive and the kernel library for your GPU. Put the library's `lib` directory and `module.json` under `modules/rdna4` or `modules/blackwell` inside the service directory. Replace the three executables with your builds. Keep the data, runtime libraries and `official` directory from the release. Run `./korat-serve nodes` in the service directory.

## Plugins

The [SDK](../plugins/sdk) and [examples](../plugins/examples) use Rust. Install `wasm32-unknown-unknown` with rustup, enter a plugin's directory and run `cargo build --locked --release --lib --target wasm32-unknown-unknown`. Distribute the compiled Wasm file and use the same bytes for every mirror.
