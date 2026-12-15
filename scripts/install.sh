#!/usr/bin/env bash
# Run Korat as a server: a systemd *user* service per instance file (no root needed), after scripts/build.sh.
#   korat-serve@<name>.service   one backend per instance file ~/.config/korat/serve/<name>.toml
#
#   scripts/install.sh [name]    install / restart the backend <name> (default: korat); a missing instance file is
#                                copied from deploy/instance.toml
#   scripts/install.sh uninstall
# The desktop app needs none of this: it installs a backend of its own for every instance it makes (docs/desktop-app.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNITS="$HOME/.config/systemd/user"
CONF="$HOME/.config/korat"

if [[ "${1:-}" == uninstall ]]; then
  for u in $(systemctl --user list-units --all --plain --no-legend 'korat-serve@*' | awk '{print $1}'); do
    systemctl --user disable --now "$u" 2>/dev/null || true
  done
  rm -f "$UNITS/korat-serve@.service"
  systemctl --user daemon-reload
  echo "removed (instance files in $CONF kept)"
  exit 0
fi
name="${1:-korat}"

DATA="$HOME/Korat-data"
mkdir -p "$DATA" "$UNITS" "$CONF/serve"
# tokenizers: Qwen3-VL (Qwen-Image, MiniMax H3, Qwen3-VL prompt enhancers; identical to the official processor's)
if [[ ! -f "$DATA/qwen3vl_tokenizer.json" ]]; then
  curl -fsSL -o "$DATA/qwen3vl_tokenizer.json" \
    "https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/main/processor/tokenizer.json"
fi
# Qwen3.5 tokenizer: MOSS-Image text encoder and Qwen3.5 prompt enhancers
if [[ ! -f "$DATA/qwen35_tokenizer.json" ]]; then
  curl -fsSL -o "$DATA/qwen35_tokenizer.json" \
    "https://huggingface.co/unsloth/MOSS-Image-SFT-FP8/resolve/main/tokenizer/tokenizer.json"
fi
if [[ ! -f "$CONF/serve/$name.toml" ]]; then
  sed -e "s/^name = \"korat\" /name = \"$name\" /" "$ROOT/deploy/instance.toml" > "$CONF/serve/$name.toml"
  echo "wrote $CONF/serve/$name.toml from deploy/instance.toml: check model_paths"
fi

cat > "$UNITS/korat-serve@.service" <<UNIT
[Unit]
Description=Korat backend %i (korat-serve)
After=network-online.target

[Service]
ExecStart=$ROOT/target/release/korat-serve $CONF/serve/%i.toml
Restart=on-failure
Environment=RUST_LOG=info

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
# the single-process server of earlier versions (mewfy.service) may hold the same port: switching over is your call
if systemctl --user is-active mewfy.service >/dev/null 2>&1; then
  echo "the old mewfy.service is still running (it may hold the same port). Switch over with:"
  echo "  systemctl --user disable --now mewfy.service && $0 $name"
  exit 1
fi
systemctl --user enable "korat-serve@$name.service"
systemctl --user restart "korat-serve@$name.service"
sleep 2
systemctl --user --no-pager status "korat-serve@$name.service" | grep -E "●|Active" || true
echo "backend $name: korat-serve ctl $name show"
