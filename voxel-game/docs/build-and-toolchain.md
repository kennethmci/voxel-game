# Build & Toolchain

## Prerequisites (installed without sudo for rustup; apt for the rest)

- rustup in `~/.cargo` — prefix shell commands with `source ~/.cargo/env`.
- `sudo apt install clang mold` (fast link).
- `sudo apt install pkg-config libwayland-dev libxkbcommon-dev` (winit/wayland).

## Linker (`.cargo/config.toml`)

`linker = "clang"` + `-fuse-ld=mold` → link step drops to ~0.1 s. Keep it.

## Profiles (workspace `Cargo.toml`)

- dev: `opt-level = 1` for workspace crates, `opt-level = 3` for deps →
  ~2–4 s iteration loops while meshing/noise code stays fast enough.
- Do not add heavy proc-macro deps to `voxel_core` (keeps `cargo test -p
  voxel_core` at ~10 ms).

## Workspace lints

cargo 1.100's `unused_workspace_dependencies` lint fires on the spec's
`bevy`/`noise` entries in `[workspace.dependencies]` (they're consumed via
`workspace = true` indirection it doesn't track). Silenced via
`[workspace.lints.cargo] unused_workspace_dependencies = "allow"` +
`[lints] workspace = true` in members. Keep the spec's dep list intact.

## voxel_client bevy features (current, minimal-but-working)

```
bevy_asset, bevy_core_pipeline, bevy_pbr, bevy_render, bevy_state,
bevy_window, bevy_winit, bevy_gizmos, bevy_ui, bevy_ui_render, bevy_text,
default_font, bevy_gilrs, bevy_log, bevy_anti_alias, bevy_post_process,
bevy_image, tonemapping_luts, zstd_rust, multi_threaded, png, x11, wayland
```

Why each non-obvious one is there: see `bevy-020-gotchas.md`. Easy to miss:
`bevy_ui_render` (UI is invisible without it — `bevy_ui` alone is
layout-only), `bevy_text` + `default_font` (HUD text is silently invisible
without both), and `bevy_gilrs` (gamepads).

## libudev shim (gamepad builds, no sudo)

`bevy_gilrs` → `gilrs` → `libudev-sys`, whose build script needs
`pkg-config` to find libudev. This box has the runtime `libudev.so.1` but
not `libudev-dev`. Shim instead of apt-installing:

```
/tmp/opencode/lib/libudev.so -> /usr/lib/x86_64-linux-gnu/libudev.so.1  (symlink)
/tmp/opencode/pkgconfig/libudev.pc   # Name/Version stub, Libs: -L/tmp/opencode/lib -ludev
```

Then build with `PKG_CONFIG_PATH=/tmp/opencode/pkgconfig cargo build -p
voxel_client`. If you wipe `target/` and the libudev-sys build script fails
again, `cargo clean -p libudev-sys` (its cached output predates the shim)
and rebuild with the env var.

## CLI

```
cargo run -p voxel_client -- --smoke-test           # diorama screenshot gate, exit 0
cargo run -p voxel_client -- --smoke-test-lod       # 1km GPU terrain + veg gate, exit 0 (accepts --seed N)
cargo run -p voxel_client -- --smoke-test-edit      # sparse block edit gate, exit 0
cargo run -p voxel_client -- --perf-test            # 20s path benchmark + per-feature CPU/spike report
cargo run -p voxel_client -- --seed 1234            # interactive, seeded terrain
cargo run -p voxel_client -- --cloud-quality low    # cloud raymarch preset (low|medium|high)
cargo run -p voxel_client -- --terrain-quality high # CDLOD range & POM preset (low|medium|high; --lod-quality alias)
cargo run -p voxel_client -- --veg-quality high     # tree 3D LOD & GPU grass preset (low|medium|high)
cargo run -p voxel_client -- --lighting-quality low # shadows/bloom/specular preset (low|medium|high)
cargo run -p voxel_client -- --weather storm        # pin weather (clear|overcast|rain|storm)
cargo run -p voxel_client -- --weather-quality high # rain/snow particle budget (low|medium|high)
```

## Verification commands (in order)

```
cargo test -p voxel_core          # ms, no GPU
cargo check --workspace           # must stay warning-free
cargo run -p voxel_client -- --smoke-test   # then INSPECT smoke_test.png
cargo run -p voxel_client -- --smoke-test-lod   # then INSPECT smoke_test_lod.png
```

## Display

Interactive mode needs a desktop session (`WAYLAND_DISPLAY` or `DISPLAY`
set). The smoke test also opens a real window (screenshot capture goes
through the renderer) — it needs a display too.
