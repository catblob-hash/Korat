#!/usr/bin/env bash
# Build the backend on the GPU box, package its trunk and GPU module (scripts/package.sh) and publish them as one
# version to the release index (scripts/release.py), from the Mac:
#
#   scripts/release-backend.sh [--channel beta|stable] [--notes TEXT] [--host ubuntu] [--dir '~/Korat'] [--no-publish]
#                              [--windows [SYSROOT (default ~/winsysroot)]]
#
# --windows also cross-builds the Windows trunk and module on the same host (scripts/build_win_cross.sh, from the
# Windows sysroot scripts/win_sysroot.py made there) and packs them (scripts/package_win.py) into the same version.
#
# The tree goes to <host>:<dir> as it is here (rsync, build folders left alone there), so the package is this tree's
# code; the version is backend/Cargo.toml's. A version is published once: bump it before the next release.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
host=ubuntu
dir='~/Korat'
channel=beta
notes=""
publish=1
windows=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) host="$2"; shift 2 ;;
    --dir) dir="$2"; shift 2 ;;
    --channel) channel="$2"; shift 2 ;;
    --notes) notes="$2"; shift 2 ;;
    --no-publish) publish=0; shift ;;
    --windows) if [[ $# -gt 1 && $2 != --* ]]; then windows="$2"; shift 2; else windows='~/winsysroot'; shift; fi ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/backend/Cargo.toml" | head -n 1)"
commit="$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)"
echo "backend $version ($commit) -> $host:$dir"
ssh "$host" "mkdir -p $dir"
rsync -a --delete --exclude .git --exclude target --exclude 'app/target' --exclude 'engine/build' --exclude 'engine/build-win' --exclude dist \
  --exclude '__pycache__' --exclude .DS_Store "$ROOT/" "$host:$dir/"
ssh "$host" "cd $dir && rm -rf dist && scripts/build.sh engine && scripts/build.sh rust \
  && KORAT_COMMIT='$commit' scripts/package.sh"
if [[ -n $windows ]]; then
  ssh "$host" "cd $dir && scripts/build_win_cross.sh $windows && KORAT_COMMIT='$commit' python3 -I scripts/package_win.py dist"
fi
out="$ROOT/dist/backend-$version"
rm -rf "$out"
mkdir -p "$out"
scp "$host:$dir/dist/korat-backend-$version-*.tar.gz" "$host:$dir/dist/korat-module-*-$version-*.tar.gz" "$out/"
if [[ -n $windows ]]; then
  scp "$host:$dir/dist/korat-backend-$version-windows-*.zip" "$host:$dir/dist/korat-module-*-$version-windows-*.zip" "$out/"
fi
ls -la "$out"
if [[ $publish == 1 ]]; then
  python3 -I "$ROOT/scripts/release.py" backend "$out"/korat-backend-"$version"-*.tar.gz "$out"/korat-module-*-"$version"-*.tar.gz \
    $(ls "$out"/*.zip 2>/dev/null) \
    --channel "$channel" --notes "$notes" --commit "$commit"
fi
