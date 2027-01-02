#!/usr/bin/env bash
# The iOS app (docs/ios.md): its core out of app/, and the app around it out of ios/.
#
#   scripts/ios.sh core        the core for the platform Xcode builds for (its build phase), else for a device
#   scripts/ios.sh build       ios/build/Korat.app for a device; KORAT_CONFIG=Release for the one to give out
#   scripts/ios.sh run         the same, put onto the iPhone that is connected and started there
#   scripts/ios.sh sim [NAME]  the same in the simulator: the one of that name, else one that runs, else the newest iPhone
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
# (the tools chosen may be the command line's alone, which know no phone)
if [[ -z "${DEVELOPER_DIR:-}" && ! -d "$(xcode-select -p 2>/dev/null)/Platforms" && -d /Applications/Xcode.app ]]; then
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi

core() {
  local target=aarch64-apple-ios profile="${KORAT_PROFILE:-dev-opt}"
  [[ "${PLATFORM_NAME:-iphoneos}" == iphonesimulator ]] && target=aarch64-apple-ios-sim
  (
    # (Xcode's own variables are for its compilers: a build script of a crate would take the phone's SDK for this computer's)
    unset SDKROOT IPHONEOS_DEPLOYMENT_TARGET LIBRARY_PATH CPATH
    export IPHONEOS_DEPLOYMENT_TARGET=26.1
    export RUSTFLAGS="--remap-path-prefix=$HOME=/home ${RUSTFLAGS:-}"
    cd "$ROOT/app"
    cargo build --example korat_phone --no-default-features --features phone --target "$target" --profile "$profile"
  )
  if [[ -n "${TARGET_BUILD_DIR:-}" ]]; then
    mkdir -p "$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
    # An incremental build may still have the old generated resource.
    rm -f "$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/nodes.json"
    cp "$ROOT/app/lang/en.json" "$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/"
  fi
}

# (platform: iOS, or iOS Simulator)
build() {
  local on="${1:-iOS}" sdk=iphoneos
  [[ "$on" == *Simulator ]] && sdk=iphonesimulator
  xcodebuild -project "$ROOT/ios/Korat.xcodeproj" -scheme Korat -configuration "${KORAT_CONFIG:-Debug}" -destination "generic/platform=$on" \
    -derivedDataPath "$ROOT/target/ios" -quiet build
  echo "$ROOT/target/ios/Build/Products/${KORAT_CONFIG:-Debug}-$sdk/Korat.app"
}

simulator() {
  xcrun simctl list devices available -j | python3 -I -c '
import json, sys
name = sys.argv[1] if len(sys.argv) > 1 else ""
all = [d for r, ds in sorted(json.load(sys.stdin)["devices"].items()) if "iOS" in r for d in ds]
of = [d for d in all if d["name"] == name] if name else [d for d in all if d["state"] == "Booted"] or [d for d in all if "iPhone" in d["name"]]
print(of[-1]["udid"] if of else "")' "$@"
}

phone() {
  xcrun devicectl list devices --hide-headers 2>/dev/null | awk '/iPhone|iPad/ && !/unavailable/ { for (i = 1; i <= NF; i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) { print $i; exit } }'
}

case "${1:-build}" in
  core) core ;;
  build) build ;;
  run)
    app="$(build | tail -1)"
    id="$(phone)"
    [[ -n "$id" ]] || { echo "no iPhone is connected" >&2; exit 1; }
    xcrun devicectl device install app --device "$id" "$app" >/dev/null
    xcrun devicectl device process launch --terminate-existing --device "$id" dev.mewrk.korat.ios "${@:2}"
    ;;
  sim)
    id="$(simulator "${@:2}")"
    [[ -n "$id" ]] || { echo "there is no such simulator (xcodebuild -downloadPlatform iOS)" >&2; exit 1; }
    app="$(build "iOS Simulator" | tail -1)"
    xcrun simctl bootstatus "$id" -b >/dev/null
    xcrun simctl install "$id" "$app"
    xcrun simctl launch --terminate-running-process "$id" dev.mewrk.korat.ios
    ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
