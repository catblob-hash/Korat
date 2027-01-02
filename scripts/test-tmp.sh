#!/bin/sh
# Cargo starts what it runs through this (.cargo/config.toml): a test program gets a temporary folder of its own,
# removed when it ends, passed or not. KORAT_KEEP_TMP=1 keeps it and says where it is. What `cargo run` starts is
# started as it is.

# (macOS takes DYLD_* away when it starts a shell; the tests of a macro crate find Rust's own library by it)
if [ -d /System/Library ] && [ -z "$DYLD_FALLBACK_LIBRARY_PATH" ] && [ -n "$CARGO" ]; then
    rust=${CARGO%/bin/*}/lib
    libs=$rust
    for d in "$rust"/rustlib/*-apple-darwin/lib; do libs=$libs:$d; done
    export DYLD_FALLBACK_LIBRARY_PATH="$libs:$HOME/lib:/usr/local/lib:/usr/lib"
fi

case $1 in
*/deps/* | */build/*/out/*) ;;
*) exec "$@" ;;
esac

base=${TMPDIR:-/tmp}
base=${base%/}

# Folders of runs that were killed: the number in the name is the process that would have removed them.
for old in "$base"/korat-t.*; do
    pid=${old##*.}
    case $pid in '' | *[!0-9]*) continue ;; esac
    [ -d "$old" ] && [ ! -L "$old" ] && [ -O "$old" ] && ! kill -0 "$pid" 2>/dev/null && rm -rf "$old" 2>/dev/null
done

dir=$base/korat-t.$$
mkdir -m 700 "$dir" || exec "$@"

clean() {
    if [ -n "$KORAT_KEEP_TMP" ]; then
        echo "kept: $dir" >&2
        return
    fi
    # (again after a moment: a program a test started may still be writing, or a test took its own rights away)
    rm -rf "$dir" 2>/dev/null || {
        sleep 1
        chmod -R u+rwX "$dir" 2>/dev/null
        rm -rf "$dir"
    }
}
# (the test program gets the same signals and ends by them)
trap : INT
trap 'clean; exit 143' TERM HUP

TMPDIR=$dir "$@"
code=$?
clean
exit $code
