# AGENTS.md — Rules & Guardrails for OpenCode

Multi-scale voxel engine (`voxel-game`): Rust workspace with power-of-two block
sizes (1×1×1, 2×2×2, 4×4×4) on a shared 1×1×1 grid. See
`../multi_scale_voxel_engine_architecture_specification.md` for the full spec.

## Hard rules

1. **Never add `bevy` as a dependency of `voxel_core`.** All voxel math, chunk
   storage, terrain generation, lighting, meshing, and raycasting live in
   `voxel_core` with zero Bevy dependencies. `cargo test -p voxel_core` must
   execute in milliseconds without initializing a window or GPU context.
2. **Always run `cargo test -p voxel_core` after editing `voxel_core`.**
3. **After rendering or meshing changes, run `cargo run -p voxel_client -- --smoke-test`**
   and inspect `smoke_test.png` via the vision tool to verify geometry, face
   culling, UV tiling, and lighting. The command must exit with code `0` —
   AND the log must contain no `ERROR` lines (wgpu validation errors still
   exit 0) and the PNG must have a fresh mtime.
4. **Keep `docs/` in sync** when changing a system's behavior, API, or bindings.
5. **Commit after every feature or fix.** As soon as a change's gates pass
   (see *Verification gates*), commit it before starting the next thing — one
   commit per feature/fix, never one big commit at the end of a session. Never
   commit a tree where `cargo test -p voxel_core` fails, and say in the report
   which gates were run. `git commit` freely; **only `git push` when the user
   asks.**
6. **Settings-screen readiness: every feature ships 3 detail levels.** Any
   feature with a visible render or perf cost must expose exactly three
   quality levels (Low / Medium / High) as ONE knob a future settings screen
   can write at runtime: a preset enum carrying the per-level values (pattern:
   `sky::CloudQuality`), held on a `Resource` config field (pattern:
   `CloudConfig::quality`), and consumed as *data* — uniforms, budgets, radii
   — never hardcoded constants in shaders or loops. Switching a level must
   need no recompile (remeshing or a one-time pipeline rebuild is fine; a
   rebuild of the binary is not). Every knob also gets a
   `--<feature>-quality low|medium|high` CLI override as the interim surface
   (pattern: `--cloud-quality`), and must be documented in the feature's
   `docs/` page and the Quick facts below.

## Repository

Local repo rooted at `voxel_engine/` (tracks the spec doc + `voxel-game/`,
ignores `target/` and generated `smoke_test.png`). Remote `origin` is
`git@github.com:kennethmci/voxel-game.git`, reached with the dedicated key
`~/.ssh/id_ed25519_github_voxel`. Commit identity is set repo-locally.

## System map (details in `docs/`)

| System | Code | Doc |
|---|---|---|
| Architecture / data flow / threading | whole workspace | `docs/architecture.md` |
| Cell packing, anchors, place/remove semantics | `voxel_core/{types,chunk,world}.rs` | `docs/world-model.md` |
| Dual-channel lighting (skylight + blocklight BFS) | `voxel_core/lighting.rs` | `docs/lighting.md` |
| Padded snapshot + greedy sub-face meshing, AO, UV rules | `voxel_core/mesher.rs` | `docs/mesher.md` |
| LOD grids: surface-biased downsampling, coarse meshing + skirts | `voxel_core/lod.rs` | `docs/lod.md` |
| DDA raycast + anchor resolution | `voxel_core/raycast.rs` | `docs/raycast.md` |
| Procedural terrain (Perlin heightmap) + 1km island bake | `voxel_core/{terrain,heightmap}.rs` | `docs/terrain.md` |
| Async sparse player-chunk mesh pipeline | `voxel_client/world_sync.rs` | `docs/client-world-sync.md` |
| GPU CDLOD quadtree terrain + triplanar POM material | `voxel_client/terrain_gpu.rs` + `assets/shaders/terrain_gpu*.wesl` | `docs/lod.md` |
| GPU grass + baked 8×8 static tree sectors | `voxel_core/vegetation.rs` + `voxel_client/{grass_gpu,vegetation,vegetation_manager}.rs` + `assets/shaders/{grass_gpu,vegetation*}.wesl` | `docs/rendering-and-assets.md` |
| Player controls, physics, interaction, break debris | `voxel_client/{player,debris}.rs` | `docs/player-controls.md` |
| Custom light material, texture array | `voxel_client/{material,textures}.rs` + `assets/shaders/voxel_light.wesl` | `docs/rendering-and-assets.md` |
| Day-night clock, `AtmosphereState`, sky dome, cloud layer + shadows | `voxel_client/{atmosphere,sky}.rs` + `assets/shaders/{sky_dome,clouds}.wesl` | `docs/rendering-and-assets.md` |
| Weather state machine, GPU rain/snow + splashes, roof occlusion | `voxel_client/weather.rs` + `assets/shaders/{rain,splash}.wesl` | `docs/rendering-and-assets.md` |
| Screenshot verification harness & `--perf-test` | `voxel_client/{smoke_test,profiler}.rs` | `docs/smoke-test.md` |
| Bevy 0.20 API landmines (read before debugging!) | — | `docs/bevy-020-gotchas.md` |
| Linker, profiles, features, CLI | `.cargo/config.toml`, `Cargo.toml` | `docs/build-and-toolchain.md` |

## Quick facts (survive even if docs go stale)

- `voxel_core` deps: `glam` (0.33, must match Bevy's) + `noise` only.
- Block identity per cell: `block_id` + `size` + bit-packed `anchor_offset`
  → any cell resolves its whole block's anchor. Arbitrary anchors, no alignment.
- Light per cell is one packed byte: high nibble skylight, low nibble
  blocklight (`LightLevel`, `MAX_LIGHT = 15`). Column scan + 6-way −1/step
  BFS in `lighting.rs`. `place_block` / `remove_block_at` / `insert_chunk`
  keep it current incrementally and return the chunks whose light changed;
  bulk writers (`Chunk::fill_box`) must call `world.relight_all()` themselves.
- Mesher: 34³ padded snapshot of cells AND light. Greedy rectangles merge only
  on equal `block_id` AND equal, uniform corner light — flat terrain still
  collapses to 1 quad per face, light gradients split down to 1×1 sub-faces.
  Per-corner AO `[0.45, 0.65, 0.82, 1.0]`, smooth light averaged over the 4
  exterior cells (solids skipped), quad diagonal flipped on corner AO.
  UVs tile `[0, S]` with `Repeat`.
- Vertex `color` = `[skylight·ao, blocklight·ao, face_shade, ao]` — that is
  LIGHTING, not material (`ao` in alpha lets the shader fade micro-scale AO and
  side-face contrast smoothly before the Lod0→Lod1 boundary). Block identity is
  a custom `Float32` vertex attribute used as a **texture-array layer index**
  (one mipmapped 16×16 layer per `block_id`); never a packed 2D sprite sheet.
  Unknown `block_id` renders magenta on purpose.
- Chunks render with a hand-written custom `Material` (`material.rs` +
  `assets/shaders/voxel_light.wesl`, WESL not WGSL): no Bevy PBR lighting
  stack, but it DOES render depth into the shadow map via a custom
  position-only prepass (`voxel_prepass.wesl`) and samples Bevy's cascaded
  directional shadows directly (`fetch_directional_shadow`). See the gotchas
  doc before touching bindings — uniform merging, `dimension = "2d_array"`,
  and WGSL `@binding` indices all have to line up, and every mistake is a
  runtime validation error.
- Required bevy features beyond the spec list: `tonemapping_luts`,
  `zstd_rust`, `bevy_log` (+ `bevy_anti_alias`, `bevy_post_process`,
  `bevy_image`, `bevy_ui_render`, `bevy_text`, `default_font`, `bevy_gilrs`)
  — see `docs/bevy-020-gotchas.md` for why.
- Smoke-test capture gate waits on wall-clock (5 s), not frames.
- GPU CDLOD 1km × 1km island terrain (`voxel_core/heightmap.rs`,
  `voxel_client/terrain_gpu.rs`, `terrain_gpu.wesl`, `terrain_gpu_prepass.wesl`):
  baked once at startup into a `1025 × 1025` `R32Float` heightmap + `Rgba8Unorm`
  normal/AO texture with smooth ocean falloff around `[-512, +512]²` (every
  border texel submerged below `sea_level` so the surrounding `WaterPlane`
  dissolves seamlessly into horizon fog). A 6-level CDLOD quadtree selects
  patches per frame (`base_range >= 96 m`, max 1 level delta across seams) and
  displaces/morphs a pooled `32 × 32` grid mesh entirely on the GPU with
  triplanar 6-material height-blending + POM. Terrain is non-deformable;
  `VoxelWorld` starts empty in interactive mode and stores sparse player-placed
  `1×1`/`2×2`/`4×4` blocks lazily via `place_block_sparse` (blocks can only be
  broken if player-placed). Fog band `(420, 1100)` + `detail_fade` sync from
  `terrain_gpu::sync_terrain_fog`.
- Terrain detail quality: `TerrainDetailQuality::{Low,Medium,High}` presets in
  `terrain_gpu.rs` (`base_range` 96/128/192 m, POM steps 0/8/16) via
  `TerrainDetailConfig::quality` — `--terrain-quality low|medium|high` (and
  legacy alias `--lod-quality`) on the CLI and live in the HUD Settings menu.
- Vegetation quality & simplified rendering: `VegQuality::{Low,Medium,High}`
  presets (`vegetation.rs` / `VegConfig::quality`, `--veg-quality`) control
  both GPU grass (`grass_gpu.rs` + `grass_gpu.wesl` — 1 draw call camera-snapped
  grid reading `height_tex` + `normal_ao_tex`) and baked `8 × 8` static tree
  sectors (`vegetation_manager.rs` — low-poly 3D trees near, 4-tri 2D crossed
  billboards far, O(1) trunk collider buckets).
- Cloud raymarch quality: `CloudQuality::{Low,Medium,High}` presets (march /
  self-shadow step counts, Medium default) ride a uniform into
  `clouds.wesl` — the settings-screen seam is `CloudConfig::quality`;
  `--cloud-quality low|medium|high` on the CLI.
- Cinematic lighting quality: `LightingQuality::{Low,Medium,High}` presets
  (`lighting.rs`) drive cascaded shadow maps (0/3/4 cascades @2048), GGX
  specular + normal-map micro-relief gains, and HDR bloom as data via the
  `LightingConfig` resource — the settings-screen seam; `--lighting-quality
  low|medium|high` on the CLI (interactive + both smoke gates). The block
  shader adds a real-time direct sun/moon term (CSM shadows), GGX specular,
  hemisphere sky bounce, HDR emissive (→ bloom), height-mist aerial fog and
  Mie in-scatter on top of the baked GI; cameras run `Hdr` + `Tonemapping::AgX`.
- Weather: `WeatherKind::{Clear,Overcast,Rain,Storm}` profiles on `WeatherState`
  (interactive auto-cycles; both smoke gates pin Clear — Clear is the neutral
  identity so baselines don't move); GPU rain/snow + ground splashes are two
  draw calls occluded by a 64×64 `R32Float` roof-height map (`textureLoad` in
  the vertex shader, rebuilt on cell change / dirty chunks); wetness drives the
  block material's `params0.z`, rain drives water `params0.w`; storms write
  `WeatherAtmosphereModifiers` (clouds/fog/sun + lightning flash) and scale
  `sync_lod_fog`'s band. `WeatherQuality::{Low,Medium,High}` particle budgets
  (`WeatherConfig::quality`), `--weather` / `--weather-quality` on the CLI,
  `F6` cycles live, `Shift+1..4` snaps clear/overcast/rain/storm (HUD shows it).
- `AssetPlugin::file_path` is baked from `env!("CARGO_MANIFEST_DIR")` in
  `main.rs` — do NOT remove it. Without it, launching `./target/debug/
  voxel_client` directly can't find `assets/shaders/voxel_light.wesl`, and
  the window shows only sky (no chunk geometry, but the crack overlay still
  works, so it masquerades as a meshing bug).
- Workspace uses `mold` + `opt-level 1/3`; keep iteration loops at ~2–4 s.

## Verification gates (phases)

- Phase 1/2: `cargo test -p voxel_core` (cross-chunk placement, overlap
  rejection, full S³ removal, sub-face quad counts, UV ranges, DDA anchors).
- Phase 3: `cargo run -p voxel_client -- --smoke-test` → `smoke_test.png`.
- Phase 4: `cargo check --workspace` + interactive launch.
- Phase 5: greedy-merge quad-count tests (each evenly lit face of a lone
  4×4×4 merges to one quad; genuinely shaded faces stay subdivided).
- Phase 6 (lighting): incremental edits must equal a from-scratch relight
  (`incremental_light_matches_a_full_relight`), and `smoke_test.png` must
  show AO seams at geometry contacts, a face-shade gradient, and a glowing
  lantern.
- Phase 7 (GPU CDLOD terrain + vegetation): `cargo run -p voxel_client -- --smoke-test-lod` →
  `smoke_test_lod.png` must show unbroken 1km island terrain curving down into
  the ocean and fog-faded horizon, trees (3D near + billboards far), sky
  gradient, clouds, and placed multi-scale blocks; `--smoke-test-edit` →
  `smoke_test_edit.png` verifies sparse block placement/removal on smooth
  non-deformable terrain.

All phases complete; all gates green as of 2026-12-12.
