# Plan: Micro-Voxel Vegetation (Grass, Trees, Shrubs & Dedicated Vegetation LOD)

## 1. Goal & Scope

Populate the voxel world with rich, organic vegetation — tall grass blades, flowers, bushes, ferns, and multi-species trees (oak, pine/spruce, birch) — built from **smaller sub-voxels** (e.g. `1/4` or `1/2` base-unit micro-voxels) so foliage feels lush and finely detailed compared to the 1×1×1 / 2×2×2 / 4×4×4 terrain blocks, while running with its **own dedicated distance LOD system** so dense forests stay fast out to the horizon.

### Key design insight: Decouple Micro-Voxel Vegetation from `CellData`
- Keeping `voxel_core::types::CellData` strictly on the 1×1×1 shared grid (`4 bytes/cell`, S1/S2/S4) preserves the engine's fast 32³ chunk storage, lighting BFS, and greedy terrain mesher.
- Micro-voxel vegetation lives in a dedicated **`voxel_core::vegetation`** module (pure Rust, zero Bevy deps) that deterministically generates per-chunk vegetation instances & micro-voxel geometry from `(seed, chunk_coord, terrain_surface)`, with an override/cleared-set so breaking a terrain block or chopping a tree removes its vegetation cleanly!

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `voxel_core::terrain::TerrainConfig` generates deterministic heightmaps per `(x, z)`.
- `voxel_client::lod_manager` manages concentric terrain rings `Lod0..Lod3` around `StreamingCenter` using `in_lod_disk`.
- `voxel_core::lighting` computes per-cell `skylight` and `blocklight` in `VoxelWorld`, which vegetation vertices can sample so trees and grass blend naturally into cave entrances, shadows, and lantern glow!

### Hooks for other plans
- **Terrain (`plan-terrain-mountains-cliffs.md`)**: vegetation queries `ColumnSample { height, slope, biome }` so grass/oaks grow on flat lowlands, pines/spruces populate highland slopes, shrubs appear near scree, and nothing spawns on sheer cliffs (`slope > 0.85`), snow peaks, or underwater.
- **Day-Night & Clouds (`plan-day-night-clouds.md`) + Cinematic Lighting (`plan-cinematic-lighting.md`)**: vegetation material reads the same `sun_color`, `torch_color`, `sun_dir`, `fog_start/fog_end/fog_color` (and casts directional shadows at close LOD!).
- **Rain & Weather (`plan-rain-weather.md`)**: vertex wind sway amplitude scales with `WeatherState::wind_strength` and `wind_dir`.

---

## 3. Architecture & Data Flow

```
voxel_core::vegetation (pure Rust, zero Bevy deps):
  1. Archetype Library (procedural micro-voxel templates, cached once):
       - Micro-grid resolution:
           * Grass / Flowers / Ferns: 0.125 or 0.25 unit micro-voxels (4×4×4 or 8×8×8 micro-grid per tuft)
           * Bushes / Shrubs: 0.25 unit micro-voxels (~8×6×8)
           * Trees (Oak, Pine, Birch): 0.5 unit micro-voxels for trunks/branches + 0.25/0.5 unit micro-voxel leaf clusters
       - Each archetype pre-builds (or generates per variant seed) 3 LOD meshes:
           * VegLod0 (Near, 0..=3 chunks / ~100m): Full greedy-meshed micro-voxels with per-micro-vertex AO & canopy gradient
           * VegLod1 (Mid, 4..=10 chunks / ~320m): Simplified coarse-voxel cluster (trees downsampled 2×–4×; tiny grass tufts omitted!)
           * VegLod2 (Far, 11..=26 chunks / ~830m): Minimal 2–3 crossed alpha-tested or solid tinted canopy cards / low-poly silhouettes for trees only
           * Beyond VegLod2: Culled cleanly (terrain green tint + fog takes over)
  2. Deterministic Chunk Placement:
       - `generate_chunk_vegetation(terrain, coord, cleared_set) -> Vec<VegInstance>`
       - Uses stratified jittered grid / Poisson-like hash per (x, z) so trees never overlap awkwardly and grass clusters naturally via a low-frequency density noise.
  3. Chunk-Batched Meshing (per chunk, per VegLod):
       - `mesh_chunk_vegetation(instances, veg_lod, light_sampler) -> ChunkMesh`
       - Bakes all micro-voxel foliage in a chunk into ONE batched mesh per `(chunk_coord, VegLod)` (one draw call per chunk, NOT one entity per grass blade!).
       - Bakes world-space sway weight into vertex attribute (0.0 at base/trunk, 1.0 at leaf tips/grass tops).

voxel_client::vegetation_manager (Bevy 0.20):
  - Independent `VegLodConfig { lod0_radius: 3, lod1_radius: 10, lod2_radius: 26 }` (configurable!)
  - Mirrors `LodWorldManager`'s proven async pattern:
      `plan_veg_lod` (closest-first, budgeted compute tasks) -> `receive_veg_meshes` (atomic Mesh3d swap)
  - `VegetationMaterial` (WESL):
      * Reads vertex color (sky*ao, block*ao, shade, sway_weight) + micro-voxel palette tint
      * Vertex wind animation: smooth sinusoidal + gust displacement weighted by `sway_weight`
      * Smooth distance fade-out at each VegLod boundary (dithered alpha or scale-down for grass at `VegLod0` edge so grass never pops!)
```

---

## 4. Detailed Implementation Steps

### Step 1: Micro-Voxel Grid & Mesher in `voxel_core::vegetation` (`crates/voxel_core/src/vegetation.rs`)
1. Implement a compact, generic `MicroGrid`:
   - Stores a small 3D box `(wx, wy, wz)` of `u8` color/material indices (`0 = air`) + `voxel_scale: f32` (e.g. `0.25` for grass/flowers/bushes, `0.5` for tree trunks/canopies).
   - Provides a fast internal face-culling + greedy-merging mesher (`MicroGrid::to_mesh`) that emits local-space vertices scaled by `voxel_scale`, with:
     - Per-micro-vertex internal AO (makes tree canopies look richly volumetric instead of flat cubes!).
     - Height-based canopy gradient (darker inner/lower leaves, brighter sunlit crown tips).
     - `sway_weight` encoded in a vertex channel (`0.0` for trunk/roots, rising smoothly to `1.0` at leaf/blade tips).
2. Implement deterministic procedural generators for `VegKind`:
   - `GrassTuft` (4 variants, `scale = 0.20`): 3–5 angled/stepped micro-voxel blades of varying height (`3..7` micro-voxels tall).
   - `Wildflower` (3 color variants: yellow, red, lavender, `scale = 0.20`): stem + 2×2 micro-voxel blossom.
   - `Shrub` (2 variants, `scale = 0.25`): irregular rounded micro-voxel bush (`6×5×6`).
   - `OakTree` (4 variants, `scale = 0.5`): rooted trunk (`2×2` micro-voxels = 1×1 world unit) with forks + layered rounded micro-voxel leaf crown (`10..14` world units tall).
   - `PineTree` (4 variants, `scale = 0.5`): slender trunk + tiered conical micro-voxel whorls (`12..18` world units tall), ideal for mountain highlands.
   - **Pre-baked variant cache**: each `(VegKind, variant_idx, VegLod)` mesh template is generated ONCE and stored in a `VegArchetypeLibrary` (`Arc`), so per-chunk meshing simply stamps pre-meshed templates at `(world_pos, yaw_90_or_free, scale_jitter, tint_jitter)`! That makes chunk vegetation meshing **10× faster** than re-meshing micro-voxels per tree.

### Step 2: Dedicated Vegetation LOD Levels (`VegLodLevel`)
Define `VegLodLevel` completely independent of terrain `LodLevel`:
- **`VegLod0` (radius ~3–4 chunks, ~100–130m)**:
  - All vegetation active: full micro-voxel trees, shrubs, flowers, and dense grass tufts.
  - Grass tufts smoothly shrink/fade near the outer 25% of `VegLod0` (in the vertex shader via distance to camera) so there is zero pop-in at the grass cutoff!
- **`VegLod1` (radius ~10–12 chunks, ~350m)**:
  - Grass & flowers dropped (zero vertices!).
  - Trees & large shrubs use `2×` downsampled micro-voxel templates (1/4 to 1/8 the triangle count, preserving exact silhouette and color).
- **`VegLod2` (radius ~24–28 chunks, ~850m)**:
  - Trees only, rendered as ultra-cheap 3-plane crossed silhouettes or single coarse 4-box clusters (~12–24 triangles per tree!), seamlessly fogged into distant mountains.
- **Beyond `VegLod2`**: despawned.

### Step 3: Deterministic Placement & Terrain-Edit Sync
1. `sample_chunk_vegetation(terrain, coord, cleared: &HashSet<IVec3>) -> Vec<VegInstance>`:
   - Iterates `(lx, lz)` in the 32×32 chunk column using a fast spatial hash (`hash(seed, wx, wz)`).
   - Queries `terrain.sample_column(wx, wz)`:
     - Only places on `GRASS` (or lowland/highland dirt) with `slope < max_slope` and `y > sea_level`.
     - **Trees**: checked on a 4×4 cell jittered grid (guarantees minimum spacing, zero overlapping trunks), density modulated by a low-frequency forest-biome noise so worlds have open meadows AND dense forests!
     - **Shrubs / Grass / Flowers**: placed on remaining open grass cells with density noise.
   - Checks `cleared` set (player-edited `(wx, wz)` or block positions): if a player mines the grass block beneath a tree/tuft or places a block on top of it, that vegetation instance is suppressed and the chunk's vegetation mesh is marked dirty!
2. **Tree trunk collision (optional & clean)**:
   - Either stamp the tree's 1×1 trunk column as `WOOD` blocks in `VoxelWorld` (or expose `VegTrunkColliders` for `player::box_collides`) — keeping trunks as lightweight `WOOD` blocks in `Lod0` lets players chop down trees with the existing mining + debris system, while the micro-voxel canopy & grass remain in the fast vegetation layer! (Document both options clearly; stamping trunk cells or tracking tree-id in `cleared` makes chopping a tree collapse its micro-voxel canopy cleanly!)

### Step 4: `VegetationMaterial` & Wind Shader (`crates/voxel_client/src/vegetation.rs`, `assets/shaders/vegetation.wesl`)
1. Custom `Material` (`VegetationMaterial`):
   - Vertex layout: `POSITION(0)`, `NORMAL(1)`, `COLOR(2)` (packed `[sky*ao, block*ao, sway_weight, grass_fade_flag]`), `ATTRIBUTE_VEG_TINT(3)` (`Float32x4` RGB micro-voxel albedo + micro-AO).
   - Uniforms (all `#[uniform(0)]`, 16-byte aligned):
     - `sun_color`, `torch_color`, `fog_color`, `sun_dir`
     - `params0: vec4<f32>` (`min_ambient`, `fog_start`, `fog_end`, `time`)
     - `wind: vec4<f32>` (`wind_dir.x`, `wind_dir.y`, `wind_strength`, `grass_fade_end`)
   - **Vertex shader**:
     - Wind sway: `phase = dot(world_pos.xz, vec2(0.18, 0.13)) + time * (1.8 + wind_strength * 2.5)`; displaces `world_pos.xz` by `sin(phase) * sway_weight * (0.06 + 0.14 * wind_strength)`.
     - Grass distance shrink: if `grass_fade_flag > 0.5`, scale vertical offset toward root by `1.0 - smoothstep(grass_fade_end * 0.72, grass_fade_end, dist)` so grass sinks smoothly into the turf before `VegLod0` ends!
   - **Fragment shader**:
     - Uses the same sun + torch + ambient + distance-fog equation as `voxel_light.wesl`, plus subtle backlit translucency (`pow(saturate(dot(-view_dir, sun_dir)), 4.0) * 0.25 * sun_color`) so sunlit leaves glow warmly!
2. `VegLodManager` (`crates/voxel_client/src/vegetation_manager.rs`):
   - Runs async chunk vegetation batching on `AsyncComputeTaskPool` (budgeted, e.g. `12` tasks/frame, closest-first).
   - Swaps `Mesh3d` atomically on `(cx, cz)` entities when transitioning `VegLod0 ↔ VegLod1 ↔ VegLod2`.
   - Listens for block edits in `player.rs` to invalidate affected `(cx, cz)` vegetation chunks.

---

## 5. Performance & Generalization Strategy

- **Chunk-level batching**: 1 draw call per `(chunk_xz, VegLod)` instead of thousands of individual foliage entities (keeps ECS entity count < 2,000 even across a 26-chunk forest radius!).
- **Template stamping**: pre-meshed micro-voxel templates in `Arc<VegArchetypeLibrary>` mean chunk batching is just flat `Vec` transforms + color tints (~0.3 ms per chunk on the compute pool).
- **Aggressive grass LOD culling**: grass/flowers represent ~80% of micro-voxel triangles and only exist in `VegLod0` (radius 3–4 chunks) with smooth distance shrink, keeping distant forest rendering super lightweight.
- **Data-driven biome/species table**: adding new vegetation (cacti, reeds, autumn maples, mushrooms) only requires adding a `MicroGrid` builder and a biome-placement rule.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **Zero Bevy in `voxel_core`**: all `MicroGrid`, templates, placement, and chunk batching live in `voxel_core::vegetation` and are unit-tested in milliseconds.
- **Custom vertex attributes**: `ATTRIBUTE_VEG_TINT` needs a unique high random ID (`MeshVertexAttribute::new("VegTint", <id>, VertexFormat::Float32x4)`) and explicit `specialize` layout matching `@location(0..=3)` in `vegetation.wesl`.
- **Single uniform binding `0`** in `VegetationMaterial` with 16-byte aligned WGSL struct.
- **Smoke test compatibility**: `--smoke-test` diorama does not install `VegLodManager`, keeping it unchanged; `--smoke-test-lod` installs it so forests and grass appear in `smoke_test_lod.png`.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test -p voxel_core`)**:
   - `vegetation`: `MicroGrid` greedy merge & internal face culling, vertex winding matches normals, template generation for all `VegKind` × `VegLodLevel` (verify triangle count drops monotonically: `VegLod0 > VegLod1 > VegLod2`), deterministic placement per seed, slope/elevation filtering (no trees on sheer cliffs or underwater), `cleared` set suppresses removed instances.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → unchanged, exit 0, zero `ERROR` logs.
   - `cargo run -p voxel_client -- --smoke-test-lod` → `smoke_test_lod.png` shows lush micro-voxel grass/trees nearby transitioning smoothly through `VegLod1`/`VegLod2` across distant hills/mountains with zero popping seams and zero `ERROR` logs.
3. **Docs to update**: `docs/architecture.md`, `docs/lod.md`, `docs/rendering-and-assets.md`, and add `docs/vegetation.md`.
4. **Commit**: single clean commit once all gates pass.
