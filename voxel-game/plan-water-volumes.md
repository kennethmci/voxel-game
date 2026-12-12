# Plan: Water Volumes (Voxel Fluids, Translucency, Reflections & Swimming)

## 1. Goal & Scope

Add realistic, performant water volumes to the multi-scale voxel world: oceans/seas at `sea_level`, mountain lakes/basins, and player-placeable/removable water blocks, complete with:
- **Core simulation (`voxel_core`)**: translucent fluid block classification (`WATER`), skylight attenuation through water depth, separate opaque vs. translucent mesh buffers per chunk, and LOD water preservation.
- **Rendering (`voxel_client`)**: dedicated `WaterMaterial` WESL shader featuring animated multi-wave normal ripples, Fresnel sky/sun reflection, Beer-Lambert depth-based color absorption (shallow turquoise → deep navy), shoreline foam/edge softening, and underwater camera fog/tint.
- **Physics & Interaction (`player.rs`)**: buoyancy, swimming movement, reduced gravity/drag in water, and raycast rules (interact through water by default, or target water when holding a water tool).

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `voxel_core::types::CellData` treats `block_id == 0` as air and `block_id > 0` as opaque solid (`!cell.is_air()`).
- `voxel_core::mesher` emits a single opaque `ChunkMesh` and culls faces whenever neighbor is non-air.
- `voxel_core::lighting` propagates skylight straight down through air without decay and stops at the first non-air cell.
- `voxel_client::player` collides against `!world.is_air_at(cell)`.

### Hooks for other plans
- **Terrain (`plan-terrain-mountains-cliffs.md`)**: basins below `TerrainConfig::sea_level` fill automatically with `WATER` up to `sea_level`, with `SAND` lakebeds/shores.
- **Day-Night & Clouds (`plan-day-night-clouds.md`)**: water reflects the dynamic `zenith_color`, `horizon_color`, and `sun_dir` / `sun_color` so sunsets paint shimmering golden paths across water!
- **Rain & Weather (`plan-rain-weather.md`)**: `rain_intensity` uniform drives concentric procedural raindrop ripple rings on open-sky water surfaces.
- **HUD UI (`plan-hud-ui.md`)**: adds Water to the selectable hotbar items (or breath/submersion indicator later).

---

## 3. Architecture & Data Flow

```
voxel_core (zero Bevy deps):
  1. BlockProperties registry (pure const fn lookup by BlockId):
       - is_solid_collision(id) -> bool    (false for AIR and WATER)
       - is_opaque(id) -> bool             (false for AIR and WATER)
       - is_fluid(id) -> bool              (true for WATER)
       - light_attenuation(id) -> u8       (0 for AIR, 2 for WATER, 15 for opaque)
  2. Lighting:
       - Skylight descending into WATER attenuates by -2 per vertical cell (instead of stopping dead),
         so sunlit lakes glow brightly at the shallows and darken naturally in deep trenches!
  3. Mesher:
       - ChunkMeshes { opaque: ChunkMesh, water: ChunkMesh }
       - Opaque pass: treats WATER as transparent (exposes seabed/shore walls against water)
       - Water pass:
           * Emits faces where cell is WATER and neighbor is AIR (top surface & waterfall sides)
           * Skips internal WATER-to-WATER faces
           * Lowers exposed top surface vertices slightly (e.g. y - 0.12) when air is above for clean shoreline step
           * Stores local water depth (cells to seabed, normalized) or skylight in vertex attribute for depth coloring
  4. LOD:
       - LodChunk preserves WATER cells (water surface wins over seabed when water is topmost non-air layer)
       - mesh_lod produces LodMeshes { opaque: ChunkMesh, water: ChunkMesh }

voxel_client (Bevy 0.20):
  - Each chunk entity spawns (or attaches a child entity for) the water mesh using `WaterMaterial`
    only when `!meshes.water.is_empty()` (zero extra entities/draw calls for dry chunks!)
  - `WaterMaterial` renders in Bevy's transparent pass (`AlphaMode::Blend`), double-sided (`cull_mode: None`)
    so the water surface is also visible from underwater looking up!
  - Underwater camera detector checks `is_fluid(world.get_cell(eye_pos))` and activates an underwater
    tint/fog override (short blue-green fog + subtle caustics/vignette).
```

---

## 4. Detailed Implementation Steps

### Step 1: Block Property Helpers in `voxel_core` (`types.rs` / `chunk.rs`)
1. Define `pub const WATER: BlockId = 10;` (keeping `0..9` consistent with terrain/palette; add a single central `voxel_core::blocks` module so all block IDs and properties live in one authoritative place instead of being duplicated between `terrain.rs`, `chunk.rs`, and `textures.rs`).
2. Add pure const helpers:
   - `is_air(id) -> bool` (`id == 0`)
   - `is_fluid(id) -> bool` (`id == WATER`)
   - `is_opaque(id) -> bool` (`id != 0 && !is_fluid(id)`)
   - `is_collidable(id) -> bool` (`is_opaque(id)`)
   - `light_opacity(id) -> u8` (`0` for air, `2` for water, `15` for opaque).
3. Audit all existing `!cell.is_air()` checks in `voxel_core`:
   - `lighting.rs`: skylight column scan decrements skylight by `light_opacity(id)` when passing through water (clamped at 0) and stops when `opacity == 15` or level reaches 0. Flood BFS treats `opacity < 15` as passable with step cost `max(1, opacity)`.
   - `mesher.rs`: opaque face exposure tests `!is_opaque(neighbor)` instead of `neighbor.is_air()`. AO occlusion tests `is_opaque(cell)` so water never casts black AO shadows onto sandy seabeds.
   - `raycast.rs`: add a `RaycastFilter { hit_fluids: bool }` (default `false` so players can break/place blocks underwater without water blocking their aim).

### Step 2: Dual-Pass Chunk & LOD Meshing (`voxel_core::mesher.rs`, `voxel_core::lod.rs`)
1. Return `ChunkMeshSet { pub opaque: ChunkMesh, pub water: ChunkMesh }` from `mesh_padded` and `mesh_lod` (or keep `mesh_padded` returning `ChunkMesh` as a thin wrapper for existing unit tests, and add `mesh_padded_split` used by the client).
2. In the **water greedy pass**:
   - Only visit cells where `is_fluid(cell.block_id)`.
   - Expose face when neighbor is `AIR` (or `is_air` on top/sides; optionally also emit underside of top surface or use `cull_mode: None` in the shader — `cull_mode: None` halves water triangle count!).
   - Greedy-merge water quads on equal `(block_id, uniform corner light)` — flat ocean chunks collapse to a **single quad per 32×32 chunk**!
   - Slightly recess top (`+Y`) faces by `WATER_SURFACE_OFFSET = 0.12` when the cell above is air, while keeping full height when water is stacked vertically (waterfalls/deep columns stay watertight).
   - Store `water_depth` hint (or use `skylight` attenuation: since skylight drops `-2/cell` in water, `skylight` directly encodes depth from the surface for free!).
3. In `voxel_core::lod.rs`:
   - Update `LodChunk::from_chunk` and `generate_lod_chunk` so water at or below `sea_level` is preserved as `WATER` when it is the topmost non-air cell in a macro-cell, ensuring oceans and lakes extend seamlessly all the way to the `Lod3` horizon.
4. In `voxel_core::terrain.rs`:
   - In `generate_chunk_cells`: for columns where `surface_height < sea_level`, fill `y ∈ (surface_height, sea_level]` with `WATER` (and set the submerged bed + 2-cell shoreline margin to `SAND`).

### Step 3: `WaterMaterial` & Animated Shader (`crates/voxel_client/src/water.rs`, `assets/shaders/water.wesl`)
1. Create `WaterMaterial` implementing `Material`:
   - `alpha_mode() -> AlphaMode::Blend`
   - `enable_prepass() -> false`, `enable_shadows() -> false`
   - Pipeline specialization: `cull_mode = None`, `depth_write_enabled = false` (or `true` for opaque-looking deep oceans? `false` with standard back-to-front or single-layer water avoids sorting artifacts; since water only emits air-facing surfaces, there is almost never overlapping water geometry!).
   - Uniforms (all `#[uniform(0)]`, 16-byte aligned):
     - `time: f32`, `rain_intensity: f32`, `fog_start: f32`, `fog_end: f32` (packed in `vec4`)
     - `sun_dir: vec4<f32>`, `sun_color: vec4<f32>`
     - `sky_zenith_color: vec4<f32>`, `sky_horizon_color: vec4<f32>`, `fog_color: vec4<f32>`
     - `shallow_color: vec4<f32>` (e.g. turquoise), `deep_color: vec4<f32>` (deep ocean blue)
2. In `water.wesl`:
   - **Vertex**: optional subtle vertical wave bobbing (`sin(world_pos.x * 0.7 + time * 1.6) * cos(world_pos.z * 0.6 + time * 1.3) * 0.04`) faded to `0.0` with distance (so `Lod0`–`Lod1` seams never crack!).
   - **Fragment**:
     - Multi-octave scrolling procedural normal map (2–3 scrolling Gerstner/simplex wave layers in world XZ space so waves are 100% seamless across chunk and LOD boundaries!).
     - Optional concentric rain ripples when `rain_intensity > 0.0`.
     - **Schlick Fresnel**: `F = 0.02 + 0.98 * pow(1.0 - saturate(dot(N, V)), 5.0)`.
       - Grazing angles reflect `mix(sky_horizon_color, sky_zenith_color, reflect_dir.y)` + crisp sun specular sparkle (`pow(saturate(dot(R, sun_dir)), 128.0) * sun_color * 2.5`).
       - Steep downward angles reveal transparent shallow/deep tinted water (`alpha = mix(0.62, 0.96, F)`).
     - Apply the exact same linear distance fog as `voxel_light.wesl` so distant oceans merge invisibly into the horizon sky!

### Step 4: Client Entity Management, Swimming Physics & Underwater Effect
1. In `world_sync.rs` and `lod_manager.rs`:
   - Track optional water child entity (or parallel `HashMap<IVec3, Entity>`) per chunk/LOD coord; spawn/update only when `!water_mesh.is_empty()`, despawn when emptied or unloaded.
2. In `player.rs`:
   - Update `box_collides` to test `blocks::is_collidable(cell.block_id)` instead of `!cell.is_air()`.
   - Add `in_water: bool` and `eyes_submerged: bool` flags to `Player`:
     - When `in_water` (and not flying): lower gravity (`GRAVITY * 0.25`), add water drag, cap sink speed, allow holding `Space` / gamepad `A` to swim upward, and boost upward slightly at the surface to climb onto shore blocks.
   - When `eyes_submerged`: push a short-range blue-green underwater fog override (`fog_start = 2.0, fog_end = 36.0, fog_color = underwater_blue`) into `VoxelLightMaterial` and tint a subtle full-screen UI overlay node (alpha `0.25` deep cyan) so diving underwater feels genuinely immersive.
3. Optional simple finite fluid flow (keep scope bounded):
   - Start with static water volumes (seas, lakes, placed water blocks) so chunk generation & lighting stay deterministic and rock-solid; design `CellData` or a future fluid-level byte cleanly if dynamic Minecraft-style spreading is desired in a follow-up.

---

## 5. Performance & Generalization Strategy

- **Zero overhead for dry chunks**: chunks without water allocate an empty `Vec` and spawn zero water entities.
- **Greedy merging of oceans**: flat water surfaces collapse to 1 quad per 32×32 chunk (2 triangles!), meaning an entire `lod3_radius = 48` ocean renders in a few thousand triangles total.
- **World-space procedural waves**: evaluating wave normals in `world_position.xz` eliminates UV seam artifacts across chunk and LOD boundaries and requires zero extra textures.
- **Unified `blocks` metadata module**: centralizing `is_opaque`, `is_fluid`, `is_collidable`, and `light_opacity` in `voxel_core::blocks` makes future transparent blocks (glass, ice, leaves) trivial one-line additions.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **WESL shader + single uniform binding `0`**: all uniform fields in `WaterMaterial` must share `#[uniform(0)]` and match WGSL struct order/alignment.
- **Transparent pass sorting**: Bevy sorts `AlphaMode::Blend` meshes by entity origin distance. Since chunk water meshes are non-overlapping horizontal sheets, `AlphaMode::Blend` works cleanly without per-triangle sorting.
- **Underwater fog priority**: ensure `sync_underwater_fog` runs *after* `lod_manager::sync_lod_fog` and `atmosphere::sync_atmosphere` so underwater fog overrides horizon fog cleanly when submerged, and restores normal fog the instant the camera breaches the surface.
- **`voxel_core` tests**: keep `incremental_light_matches_a_full_relight` passing with water cells included in the randomized test!

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test -p voxel_core`)**:
   - `lighting`: skylight attenuates `-2` per water cell vertically; placing/removing water matches `relight_all`.
   - `mesher`: solid seabed under water still emits its `+Y` opaque face; adjacent water cells cull internal water faces; flat 32×32 water sheet greedy-merges to 1 quad; opaque AO ignores water neighbors.
   - `raycast`: `hit_fluids: false` passes through water to hit the seabed; `hit_fluids: true` hits the water surface.
   - `lod`: `generate_lod_chunk` preserves `WATER` at `sea_level` across `Lod1`–`Lod3`.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → `smoke_test.png` unaffected, exit 0, zero `ERROR`.
   - `cargo run -p voxel_client -- --smoke-test-lod` → `smoke_test_lod.png` shows reflective water basins/seas blending into the horizon with zero z-fighting or Lod0→Lod1 cracks.
   - Interactive test: walk into water, swim, dive underwater (verify blue underwater fog + upward view of water surface), surface cleanly.
3. **Docs to update**: `docs/world-model.md`, `docs/lighting.md`, `docs/mesher.md`, `docs/rendering-and-assets.md`, `docs/player-controls.md`.
4. **Commit**: single clean commit once all gates pass.
