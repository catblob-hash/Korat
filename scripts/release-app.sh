#!/usr/bin/env bash
# Builds the desktop app for other people's computers and publishes it to the release index (scripts/release.py):
#
#   app/target/release/Korat.app                    signed (Developer ID, hardened runtime), notarized, stapled
#   dist/app-<version>/Korat-<version>-macos-<arch>.dmg   the same inside, then the DMG signed, notarized, stapled
#   dist/app-<version>/Korat-<version>-windows-x86_64-setup.exe  the Windows installer (scripts/korat-installer.nsi)
#                                                   of korat.exe, cross-built here with cargo-xwin, the C runtime
#                                                   linked in; not signed: there is no Windows certificate
#
# Each holds LICENSE (GPL-3.0), THIRD-PARTY-NOTICES.md and THIRD-PARTY-LICENSES.md (in the .app: Contents/Resources).
#
#   scripts/release-app.sh [--channel beta|stable] [--notes TEXT] [--no-publish] [--no-windows] [--nsis-host ubuntu]
#
# The version is app/Cargo.toml's; a version is published once, so bump it before the next release. Needs
# $APPLE_SIGNING_IDENTITY (a Developer ID) and ~/.local/bin/notarize with its Keychain profile; for Windows,
# cargo-xwin, the x86_64-pc-windows-msvc target and NSIS 3: makensis here, else on --nsis-host over ssh (on its PATH or
# unpacked without sudo into ~/.local/opt/nsis: apt-get download nsis nsis-common, then dpkg -x each .deb there).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
channel=beta
notes=""
publish=1
windows=1
nsis_host=ubuntu
while [[ $# -gt 0 ]]; do
  case "$1" in
    --channel) channel="$2"; shift 2 ;;
    --notes) notes="$2"; shift 2 ;;
    --no-publish) publish=0; shift ;;
    --no-windows) windows=0; shift ;;
    --nsis-host) nsis_host="$2"; shift 2 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
identity="${APPLE_SIGNING_IDENTITY:?a release has to be signed: set APPLE_SIGNING_IDENTITY to a Developer ID}"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/app/Cargo.toml" | head -n 1)"
arch="$(uname -m)"
[[ $arch == arm64 ]] && arch=aarch64
commit="$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)"
# (the bundle identifier stays put: macOS keys privacy grants and the Keychain to it)
identifier=dev.mewrk.korat
min_macos=13.0

export MACOSX_DEPLOYMENT_TARGET=$min_macos
# (this Mac's paths stay out of panic messages)
export RUSTFLAGS="--remap-path-prefix=$HOME=/home --remap-path-prefix=$HOME/.cargo/registry/src=/cargo --remap-path-prefix=$HOME/.rustup=/rustup --remap-path-prefix=$ROOT=/korat"
(cd "$ROOT/app" && cargo build --release)
legal=(LICENSE THIRD-PARTY-NOTICES.md THIRD-PARTY-LICENSES.md)
for f in "${legal[@]}"; do
  [[ -f "$ROOT/$f" ]] || { echo "missing $ROOT/$f (scripts/third-party-licenses.py writes THIRD-PARTY-LICENSES.md)"; exit 1; }
done

app="$ROOT/app/target/release/Korat.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$ROOT/app/target/release/korat" "$app/Contents/MacOS/korat"
for f in "${legal[@]}"; do cp "$ROOT/$f" "$app/Contents/Resources/"; done
# (the icons come from Korat-Profile/build.py)
cp "$ROOT/app/icons/Korat.icns" "$app/Contents/Resources/Korat.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>zh_CN</string>
  <key>CFBundleDisplayName</key><string>Korat</string>
  <key>CFBundleExecutable</key><string>korat</string>
  <key>CFBundleIconFile</key><string>Korat</string>
  <key>CFBundleIdentifier</key><string>$identifier</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>Korat</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.graphics-design</string>
  <key>LSMinimumSystemVersion</key><string>$min_macos</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
</dict>
</plist>
PLIST
codesign --force --timestamp --options runtime --sign "$identity" "$app"
notarize "$app"

out="$ROOT/dist/app-$version"
name="Korat-$version-macos-$arch.dmg"
rm -rf "$out"
mkdir -p "$out/stage"
ditto "$app" "$out/stage/Korat.app"
ln -s /Applications "$out/stage/Applications"
hdiutil create -volname Korat -format ULMO -srcfolder "$out/stage" "$out/$name"
rm -rf "$out/stage"
codesign --force --timestamp --sign "$identity" "$out/$name"
notarize "$out/$name"
files=("$out/$name")

if [[ $windows == 1 ]]; then
  # (the C runtime linked in: a Windows without the VC++ redistributable runs it too; the rest are system DLLs)
  wtarget=x86_64-pc-windows-msvc
  (cd "$ROOT/app" && env -u RUSTFLAGS CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-C target-feature=+crt-static $RUSTFLAGS" \
    cargo xwin build --release --target $wtarget)
  exe="$ROOT/app/target/$wtarget/release/korat.exe"
  wname="Korat-$version-windows-x86_64-setup.exe"
  stage="$out/windows"
  mkdir -p "$stage"
  cp "$exe" "$stage/korat.exe"
  for f in "${legal[@]}"; do cp "$ROOT/$f" "$stage/"; done
  cp "$ROOT/scripts/korat-installer.nsi" "$ROOT/app/icons/korat.ico" "$stage/"
  nsis=(makensis -V2 -DVERSION="$version" -DSRC=. -DOUT=setup-out.exe korat-installer.nsi)
  if command -v makensis >/dev/null; then
    (cd "$stage" && "${nsis[@]}")
  else
    remote="$(ssh "$nsis_host" mktemp -d)"
    scp -q "$stage"/* "$nsis_host:$remote/"
    ssh "$nsis_host" "cd $remote && if ! command -v makensis >/dev/null && [ -x ~/.local/opt/nsis/usr/bin/makensis ]; then
        export PATH=~/.local/opt/nsis/usr/bin:\$PATH NSISDIR=~/.local/opt/nsis/usr/share/nsis; fi && ${nsis[*]}"
    scp -q "$nsis_host:$remote/setup-out.exe" "$stage/"
    ssh "$nsis_host" "rm -rf $remote"
  fi
  mv "$stage/setup-out.exe" "$out/$wname"
  rm -rf "$stage"
  files+=("$out/$wname")
fi
du -sh "${files[@]}"
if [[ $publish == 1 ]]; then
  python3 -I "$ROOT/scripts/release.py" app "${files[@]}" --channel "$channel" --notes "$notes" --commit "$commit"
fi
