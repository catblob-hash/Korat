# Versions and releases

The backend and the desktop app have separate version numbers (`backend/Cargo.toml`, `app/Cargo.toml`). Both are published to the Cloudflare R2 bucket `korat-releases`, at `https://korat.mewrk.dev` (GitHub is too slow in China):

```
index.json                                  all versions (the app reads only this file; not cached)
backend/v<version>/korat-backend-<version>-linux-x86_64.tar.gz           backend trunk (GPU-independent)
backend/v<version>/korat-module-<module>-<version>-linux-x86_64.tar.gz   this version's device module (rdna4 …, runtime libraries bundled)
backend/v<version>/korat-backend-<version>-windows-x86_64.zip            Windows trunk and module (korat-module-<module>-<version>-windows-x86_64.zip)
app/v<version>/Korat-<version>-macos-aarch64.dmg
app/v<version>/Korat-<version>-windows-x86_64-setup.exe     Windows installer (scripts/korat-installer.nsi)
.../v<version>/SHA256SUMS
```

A version is published only once, and its files never change. What changes is its channel. A new release is **beta**. After it is verified it becomes **stable**. If there is a problem it is **withdrawn** (new installs no longer see it; existing installs are not affected). By default the app installs the latest stable version (the latest version, if there is no stable one yet). Other versions can be chosen. The app does not list backend versions whose `api` (API version) is outside the range the app accepts. It also does not list versions that have no module for that machine's GPU. Installing a version = installing its trunk + the one module chosen for that machine's GPU.

```bash
scripts/release-backend.sh --channel beta --notes "…"   # sync to the box ~/Korat, build the engine and backend, package the trunk and device modules, publish them as one version
```

```bash
scripts/release-app.sh --channel beta                   # build the macOS app (sign, notarize, staple the .app and DMG) and the Windows app (cargo-xwin cross-compile, NSIS installer), publish them together
```

```bash
scripts/release.py channel backend 1.0.0 stable          # promote a beta to stable (to withdraw: withdrawn)
```

```bash
scripts/release.py rm backend 0.4.0                      # delete a version completely: remove it from the index and delete its files on R2; by default this version number is not used again
```

```bash
scripts/release.py ls                                    # show the current index; check verifies that every file exists
```

Every release that goes out is also a GitHub release `v<version>` on the commit it was built from, with the app files and the backend packages attached, for people who download by hand (the app itself reads only the R2 index):

```bash
gh release create v1.0.0 dist/app-1.0.0/Korat-* dist/backend-1.0.0/korat-* --title "Korat 1.0.0" --notes-file notes.md
```

The 1.0.0 packages were built before this repository's history was rewritten on 2026-12-15. Their manifests, and their folders on the release index, name commits of the old history: `e0e4e30` (backend) and `950841c` (app). In this history the same source is `c4663fa` and `bfbcc9b`: the code is identical, only text in the README and the documents differs.

`release.py` uses the environment variables `CLOUDFLARE_API_TOKEN` (needs R2 write permission) and `CLOUDFLARE_ACCOUNT_ID`. Before publishing a new version, increase the version number. The same version number is never published twice. To reuse a deleted version number, add `--reuse` when publishing. The files then go under `v<version>/<commit>/`, because the old files were cached as immutable and the same URL might still return the old ones. The app can point at another index with `KORAT_RELEASES=<URL or file>` (for testing).

Packaging on its own:

```bash
scripts/package.sh                # two packages in dist/: korat-backend-<version>-linux-x86_64.tar.gz (trunk) and korat-module-<gfx>-<version>-linux-x86_64.tar.gz (device module: libkorat-gpu.so and its runtime library dependencies, except glibc and libstdc++)
```

Packages you build yourself can be installed from the new-instance dialog: under "Advanced (高级)", use "Choose package and install (选择安装包并安装)". The trunk is installed first, then its device module.
