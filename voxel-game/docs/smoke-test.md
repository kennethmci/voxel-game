# Smoke Test Harness (`voxel_client::smoke_test`)

`cargo run -p voxel_client -- --smoke-test` must exit **0** after writing
`smoke_test.png`. This is the rendering verification gate after any
meshing/rendering change — and the PNG must be *visually inspected*, not
just produced.

`cargo run -p voxel_client -- --smoke-test-lod` is the LOD counterpart: it
must exit **0** after writing `smoke_test_lod.png` (see *LOD harness* below).

## Fixed scene (deterministic, no terrain)

- Floor: 3×1×3 chunks (coords 0..2, y=0), solid y 0..2 dirt + y=3 grass.
- Pattern: stone S4 at (4,4,4); wood S2 at (8,4,4) flush on +X; wood S2 at
  (8,6,6); four grass S1 at x=4..7, (x,4,8).
- Lighting props (inside the fixed camera's view): a lantern S1 at (8,8,6)
  sitting on the wood block, and a stone shelf at y=6, z=8, x=4..7
  cantilevered off the big cube over the grass step.
- `build_diorama()` ends with `world.relight_all()` — the floor is written
  with `Chunk::fill_box`, which does not light anything, so this call is what
  makes the whole scene lit. Dropping it renders the diorama pitch black.
- `DayNight::frozen(0.5)` — clock stopped at local noon so the PNG is stable
  and a fully lit top face lands at ~1.0 linear.
- Camera: `(13, 11, 13)` looking at `(6, 5.5, 6)` with `Hdr` + `Tonemapping::AgX`;
  sun 10k lux; ambient 350 (the directional light lights the
  `StandardMaterial` props **and** casts the shadow map the block shader
  samples; the terrain's base lighting is still the vertex channels).
- `world_sync::build(app, diorama, None, 4)` — no terrain streaming.

## Capture flow

1. `capture_when_ready` (Update): fires when **wall-clock ≥ 5 s** AND
   `ChunkEntities.map.len() >= 9`. Wall-clock, not frames: first-run RADV
   shader compilation outlives dozens of frames and unprepared meshes are
   silently skipped. Then spawns `Screenshot::primary_window()` with two
   observers: `save_to_disk("smoke_test.png")` and `mark_saved`.
2. `mark_saved` observes `ScreenshotCaptured` (0.20's event name — NOT
   `ScreenshotSaved`) and flips `ScreenshotState.saved`.
3. `exit_after_save` waits 2 more frames, then
   `commands.write_message(AppExit::Success)` (0.20 events are *messages*)
   → exit code 0.

## What to check in the PNG

- Stone 4×4 shows **4×4 texture tiling** on every face (merged single
  quads — tiling proves the integer-shift UV merge is correct).
- Wood 2×2s show 2×2 tiling, flush against the stone with no interior faces.
- Grass row shows 1×1 tiles; floor tiles cleanly; no seams/holes/T-junctions.
- No magenta (magenta = unknown block_id or a broken material path).
- **Face shading**: top faces brightest, ±Z mid, ±X dimmer, undersides darkest
  — the mesher's `face_shade` channel.
- **AO**: the grass immediately touching the stone cube and the step is
  visibly darker than open ground; zoom in, the seam is subtle.
- **Blocklight**: the lantern reads as the brightest object with a warm pool
  on the wood below it.
- **Shadows**: the cantilevered stone shelf casts a soft shadow on the grass
  step beneath it (cascaded directional shadow map; `--lighting-quality low`
  removes it). No shadow acne (self-shadow banding) on flat faces.
- **Bloom**: the lantern's HDR emissive wraps it in a soft halo (AgX rolloff,
  not a hard white clip; `--lighting-quality low` removes it).
- **Micro-relief**: the PBR normal-map perturbation is visible as fine bevels
  on the block borders at this distance.
- **Exposure**: if the scene looks flat and washed out, the sun is too strong
  and the tonemapper is eating the gradients (see rendering-and-assets.md).

## GPU CDLOD island + vegetation harness (`--smoke-test-lod` → `smoke_test_lod.png`)

`build_lod(app, seed)` exercises the 1km × 1km GPU terrain and vegetation
pipelines end to end:

- Bakes `TerrainHeightmap::from_config(&config)` and mounts `terrain_gpu`,
  `vegetation_manager`, `grass_gpu`, `water`, and `sky`, plus places a
  `1×1 / 2×2 / 4×4` block diorama on the island via `place_block_sparse`.
- Fixed elevated oblique camera at `(-85, min(max_height + 20, 230), -85)`
  looking at `(170, 58, 170)` (`fov = 70°`, `far = 4000`) with noon frozen
  (`DayNight::frozen(0.5)`).
- Captures at wall-clock ≥ 5.5 s once `MeshChannel::is_quiet()` and the placed
  sparse chunk entity is spawned.

**Check in the PNG**: unbroken 1km island terrain curving down into sandy
beaches and ocean (no missing patches or T-junction cracks), ocean and sky
clouds dissolving smoothly into horizon fog, 3D low-poly trees near and
2D billboards far, and the placed multi-scale diorama blocks.

## Failure triage

| symptom | likely cause |
|---|---|
| exit 0 but no new PNG | wgpu validation error — grep the log for `ERROR`; the app quits via the render error handler and still exits 0 |
| `Path not found: …/assets/shaders/…` | shader must live in `crates/voxel_client/assets/`, not the workspace root |
| `Buffer structure size … greater than the given min_binding_size` | `#[uniform(n)]` fields split across binding indices (see gotchas) |
| `Texture binding N expects dimension = D2` | missing `dimension = "2d_array"` on the texture attribute |
| `Shader global ResourceBinding { group: 3, binding: N } is not available` | WGSL `@binding` index ≠ Rust `AsBindGroup` index |
| empty window, no geometry at all | shader asset not found — Bevy resolved `assets/` from the launch dir; `file_path` is baked from `CARGO_MANIFEST_DIR`, see gotchas |
| magenta everywhere | missing `tonemapping_luts` feature (see gotchas) |
| magenta on some blocks | unknown `block_id` → palette fallback |
| pitch-black terrain | world never relit (`relight_all` missing) or light channels are 0 |
| flat, gradient-free terrain | sun_color too hot, or AO/light merge collapsed the gradients |
| striped/banded shadows on flat faces | shadow acne — raise `shadow_depth_bias` / `shadow_normal_bias` in `lighting::sync_shadow_setup` |
| geometry missing but exit 0 | capture fired before pipelines prepared → raise the 5 s gate; check `RUST_LOG=warn` |
| hang / no exit | screenshot observer never fired — check `ScreenshotCaptured` wiring |
| exit ≠ 0 | build error or panic — run with `RUST_LOG=warn` |

Run with logging: `RUST_LOG=warn ./target/debug/voxel_client --smoke-test`
(requires the `bevy_log` feature; without it engine warnings are swallowed).

## Interactive shot hook (`add_shot_hook` in `main.rs`)

For reproducing a user's interactive-mode screenshot headlessly (the debug
HUD gives the exact numbers):

- `VOXEL_SHOT=1` — capture the primary window 5 s after teleport into
  `hud_check.png`, wait for `ScreenshotCaptured`, then exit `Success`. Mouse
  and gamepad look (and gamepad Start-to-exit) are ignored in shot mode so
  phantom/stray input cannot drift the camera.
- `VOXEL_SHOT_VIEW="x,y,z,yaw_deg,pitch_deg"` — teleport the player there
  (flying, zero velocity) so the HUD readout of a shared screenshot can be
  matched exactly.
- `VOXEL_SHOT_DELAY=secs` — optional delay (default `0`) before teleporting.
- `VOXEL_NO_VEG=1` — interactive debug flag that skips vegetation & GPU grass.

```sh
VOXEL_SHOT=1 VOXEL_SHOT_VIEW="0.5,67.5,0.5,-35,-10" \
    cargo run -p voxel_client -- --time 0.45
```

## Sparse build & remove verification (`--smoke-test-edit` → `smoke_test_edit.png`)

`cargo run -p voxel_client -- --smoke-test-edit` places a close-up camera on a
dry grassy hillside of the 1km GPU terrain, places crisp `4×4` stone, `2×2`
wood, `1×1` lantern, and `1×1` stone/dirt blocks via `place_block_sparse`, and
places + removes a temporary `1×1` player block beside them to verify sparse
building/removal on non-deformable smooth terrain with real CSM shadows.

## 20-second path performance benchmark (`--perf-test`)

`cargo run -p voxel_client -- --perf-test` (in `voxel_client::profiler`) flies
a deterministic 20-second figure-8 path across the 1km × 1km island (`x,z ∈
[-290, 290]`, after a 3 s warmup for pipeline compilation), sampling wall-clock
frame times and lock-free per-feature CPU timers (`terrain_cdlod`, `grass_gpu`,
`veg_lod`, `mesh_queue`, `mesh_apply`, `player`, `world_lock_wait`,
`other_ecs+gpu`, etc.) and exiting `0` after printing a summary table + top 15
worst frame spikes. Accepts all interactive quality CLI flags (`--seed`,
`--terrain-quality`, `--veg-quality`, `--water-quality`, `--weather`, etc.).
