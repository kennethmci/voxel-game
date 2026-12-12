# Plan: Exaggerated Terrain Height (Mountains, Cliffs & Multi-Chunk Verticality)

## 1. Goal & Scope

Upgrade procedural terrain generation, chunk streaming, and the concentric LOD system from the current single-vertical-chunk (`cy = 0`, heights `1..=64`) rolling hills to dramatic, high-relief landscapes featuring soaring mountains, sheer cliffs, mesas, plateaus, and deep valleys up to `y = 256` (configurable via `VoxelWorld::max_y`).

### Key outcomes
- **Multi-chunk vertical streaming & LOD**: columns stream and LOD-manage vertical stacks `cy ∈ [0, max_chunk_y]` instead of assuming `cy = 0`.
- **Generalized multi-layer terrain generator**: continentalness, erosion, peaks-and-valleys (ridged multifractal), and optional 3D density warping for overhangs/cliff faces.
- **Elevation & slope-aware strata**: grass on flat/moderate lowlands, exposed stone/cliff rock on steep slopes, scree/gravel transitions, and snow caps at high altitudes.
- **Performance & maintainability**: cached noise instances (eliminating per-call `Perlin::new`), column-level height caching during chunk generation, and empty-air vertical chunk skipping so tall worlds don't waste memory or mesh tasks on sky chunks.

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `voxel_core::world::VoxelWorld` already supports `min_y = 0, max_y = 256` (8 vertical chunks of 32 cells each).
- `voxel_core::terrain::TerrainConfig` uses 2-octave 2D Perlin (`base_height: 16.0`, `amplitude: 10.0`, `min_height: 1`, `max_height: 64`) and constructs `Perlin::new(self.seed)` on every `surface_height(x, z)` call.
- `voxel_client::world_sync::stream_terrain` only requests `center + IVec3::new(dx, 0, dz)` (`cy = 0`).
- `voxel_client::lod_manager` iterates XZ columns at `cy = 0` only, and `PaddedLodGrid` only pulls 4 horizontal halos (`+X, -X, +Z, -Z`), not vertical halos (`+Y, -Y`).

### Hooks for other plans
- **Water (`plan-water-volumes.md`)**: expose a `sea_level: i32` field in `TerrainConfig` (default e.g. `48`) so valleys/basins naturally dip below sea level without breaking dry-land defaults.
- **Vegetation (`plan-micro-voxel-vegetation.md`)**: expose a pure `ColumnSample { height, slope, biome, elevation_band }` query so vegetation placement can query slope/biome without duplicating noise math.
- **Weather (`plan-rain-weather.md`)**: expose `snow_line_y: i32` so high-altitude rain can transition to snow.

---

## 3. Architecture & Data Flow

```
TerrainConfig (seed, sea_level, max_height, noise params)
       │
       ▼  (cached in Arc<TerrainGenerator> — thread-safe, zero Bevy deps)
  sample_column(x, z) -> ColumnSample { height, slope, ridge, continent, biome }
       │
       ├──► Lod0: generate_chunk_cells(coord: IVec3)
       │         - Early-out: if coord.y * 32 > max_col_height_in_chunk -> ChunkFill::AllAir (skip chunk allocation/meshing)
       │         - Optional 3D density perturbation near cliff bands for overhangs
       │         - Slope + elevation strata: SNOW / STONE / DIRT / GRASS / SAND
       │
       └──► Lod1–Lod3: generate_lod_chunk(coord: IVec3, level: LodLevel)
                 - Uses same TerrainGenerator::sample_column at macro centers
                 - Early-out: returns None if entire 32³ volume is air (saves ~60–75% of upper-sky LOD tasks)
                 - Vertical + horizontal halos (6-way) prevent internal horizontal seams between stacked chunks
```

### Hard architectural rules
- All terrain math, noise, and strata live strictly in `voxel_core::terrain` (no Bevy deps).
- `voxel_core::types::BlockId` material constants (`STONE`, `DIRT`, `GRASS`, plus new `SNOW`, `CLIFF_STONE` or `SAND`) must stay in sync with `voxel_client::textures`.

---

## 4. Detailed Implementation Steps

### Step 1: Reusable `TerrainGenerator` with Cached Noise (`crates/voxel_core/src/terrain.rs`)
1. Introduce `TerrainGenerator` holding pre-constructed `noise::Perlin` (or `Simplex`) instances derived from `TerrainConfig::seed` (e.g., `continent_noise`, `erosion_noise`, `ridge_noise`, `detail_noise`, `overhang_noise`). Wrap it in `Arc<TerrainGenerator>` on the client so background compute tasks share it cheaply with zero allocations.
2. Implement a **spline-remapped multi-noise height function**:
   - **Continentalness** `c ∈ [-1, 1]` (very low frequency, ~`0.0018`): separates basins/valleys from highlands and mountain ranges.
   - **Erosion** `e ∈ [-1, 1]` (low frequency, ~`0.004`): flattens valleys/plateaus where erosion is high, preserves sharp crags where erosion is low.
   - **Ridged Multifractal (Peaks & Valleys)** `r = 1.0 - |fbm(x, z)|`, sharpened via `r.powf(2.0)` (medium frequency, ~`0.006` + octaves): creates sharp mountain ridges and alpine peaks.
   - **Terracing / Cliff Shaping**: piecewise-smooth spline mapping `(c, e, r)` → target height in `[min_height, max_height]` (default `min_height = 4`, `max_height = 220`, `sea_level = 48`). Add a steepness boost in mid-to-high continentalness bands to form dramatic sheer cliffs and plateaus.
   - **Domain warping**: lightly warp `(x, z)` by a low-frequency offset noise before sampling ridges so mountain chains curve organically instead of aligning to grid axes.
3. Add a fast `sample_column(x, z) -> ColumnSample`:
   - Computes `height: i32`, approximate `slope: f32` (finite difference or analytical gradient of the height spline), and `biome: BiomeKind` (`Lowland`, `Highland`, `Cliff`, `AlpinePeak`, `Basin`).
4. **Optional 3D Cliff Overhangs (Lod0)**:
   - Only evaluate 3D noise `density_3d(x, y, z)` within a narrow vertical band around `height` (`|y - height| <= 12`) and only where `slope > cliff_threshold`. This keeps generation fast while allowing carved rock faces and ledges.
5. **Material Strata**:
   - Add new block IDs in `voxel_core::terrain` (and matching texture-array layers in `voxel_client::textures`, bumping `BLOCK_LAYERS` from 8 to e.g. 16):
     - `SNOW = 7` (high elevation `y >= snow_line` on moderate slopes)
     - `DARK_STONE / CLIFF_ROCK = 8` (steep slopes `slope > 1.35` and deep strata)
     - `SAND / SCREE = 9` (basins near/below `sea_level` or cliff bases)
   - Keep `STONE=1, DIRT=2, GRASS=3, WOOD=4, LANTERN=5, GLOWSTONE=6` unchanged so existing tests and smoke-test dioramas remain 100% intact.

### Step 2: Vertical Chunk Stack Support in `voxel_core::lod` & `mesher`
1. **6-way halos for `PaddedLodGrid`**:
   - Currently `PaddedLodGrid::from_chunk` accepts `[Option<&LodChunk>; 4]` (`+X, -X, +Z, -Z`).
   - Extend to `[Option<&LodChunk>; 6]` (`+X, -X, +Z, -Z, +Y, -Y`) so vertically stacked coarse chunks cull their shared horizontal `y = 0` / `y = 31` faces cleanly (no internal flat ceilings/floors or z-fighting).
   - Default missing `+Y` halo to sky-lit air, and missing `-Y` halo to solid stone (or air if `cy > 0` and below is known air), preventing false underside faces on `cy = 0`.
2. **All-Air / All-Solid Fast Paths**:
   - Have `generate_chunk_cells` return `Option<Vec<CellData>>` (or a `GeneratedChunk` enum `{ AllAir, Cells(Vec<CellData>) }`) so sky chunks above the local max terrain height are never inserted into `VoxelWorld` or meshed.
   - Similarly, `generate_lod_chunk` returns `Option<LodChunk>` (`None` when the entire 32³ macro-volume is air).

### Step 3: Multi-Vertical-Chunk Streaming (`crates/voxel_client/src/world_sync.rs`)
1. Update `TerrainStream` to hold `Arc<TerrainGenerator>` and `y_chunks: RangeInclusive<i32>` (e.g. `0..=((max_height / 32) as i32)`).
2. In `stream_terrain`, iterate `cy` over the active vertical range for each `(dx, dz)` column in `in_lod_disk`:
   - Use a cheap column max-height bound (e.g. sample the 4 corners + center of the chunk column) to skip spawning compute tasks for chunks strictly above the terrain + overhang margin.
   - Remember `StreamingCenter` should keep `center.y = 0` (or `in_lod_disk` already ignores `y` — verify `column_distance_sq` only uses `x` and `z`).
3. Ensure `VoxelWorld::relight_chunk` handles stacked vertical chunks arriving in any order:
   - Verify `lighting::sky_tops` / `relight_chunk` properly propagates skylight down when an upper chunk `cy = 2` arrives *after* `cy = 1` (existing `relight_chunk` rescans columns from `column_top`; add a unit test specifically for out-of-order vertical chunk insertion!).

### Step 4: Vertical Stacks in `LodWorldManager` (`crates/voxel_client/src/lod_manager.rs`)
1. Update `plan_lod_transitions` to plan `(cx, cy, cz)` coordinates for `cy` from `0` up to the column's required top chunk `cy_max` (computed cheaply from the generator's coarse column peak).
2. Update `LodMeshSig` to include vertical same-level halo bits (`+Y, -Y` → 6-bit `same_mask`) while `skirt_mask` remains the 4 horizontal sides.
3. Update `unload_far_lod0` to unload all vertical chunks `cy` of a column once its coarse stack is on screen (or when the column leaves `lod0_radius`).
4. Update `player::spawn` to query `generator.surface_height(0, 0) + 1` (and ensure `VoxelWorld` loads the column up to that height) so the player never spawns inside a mountain.

### Step 5: Camera & Fog Tuning for Tall Horizons
- Mountain peaks at `y = 220` are visible from much further away. Ensure `LodConfig` radii (e.g. `8 / 16 / 32 / 56`) and `sync_lod_fog` scale cleanly, and check `Projection::Perspective { far, .. }` (Bevy default `far` is `1000.0` — bump to `3000.0`+ so distant `lod3_radius = 48..56` mountains at `1500+` units aren't clipped by the far plane!).

---

## 5. Performance & Generalization Strategy

- **Zero per-voxel noise construction**: constructing `Perlin` once inside `TerrainGenerator` gives a ~5–10× speedup on terrain generation.
- **2D column caching inside `generate_chunk_cells`**: compute `ColumnSample` once per `(lx, lz)` (1,024 calls per chunk, NOT 32,768 calls!).
- **Vertical air-chunk culling**: for a 256-tall world (8 chunks high), average terrain occupies ~2–3 chunks vertically. Skipping air chunks cuts chunk count, RAM, `HashMap` lookups, and mesh tasks by ~65%.
- **Bounded task queues**: keep `COARSE_TASK_BUDGET` (16–24) and add a similar per-frame spawn cap on `stream_terrain` sorted closest-first so rapid flight over mountains never spikes frame time.
- **Data-driven biomes/splines**: represent height splines as sorted `[(f32, f32)]` control-point tables so designers can tune mountain height, cliff steepness, and plateau width without rewriting noise code.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **Never add `bevy` to `voxel_core`**: `TerrainGenerator` uses only `noise` and `glam`.
- **Far clip plane**: Bevy's default `PerspectiveProjection::far` is `1000.0`. With tall mountains + `lod3_radius >= 48` (`1536` units), explicitly set `Projection::Perspective(PerspectiveProjection { far: 4000.0, ..default() })` on the player and LOD smoke-test cameras.
- **Texture array layer count**: when adding `SNOW`/`CLIFF_ROCK`/`SAND`, update `BLOCK_LAYERS` in `textures.rs` AND verify `block_layer(id)` never folds new IDs onto layer 0 (magenta).
- **Smoke test compatibility**: `--smoke-test` uses its own hand-built diorama world, so it stays unchanged; `--smoke-test-lod` should position its camera above the new mountain height (e.g. `surface_height + 60`) looking across a valley toward peaks.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test -p voxel_core`)**:
   - `terrain`: deterministic generation per seed, height range spans mountains (`max > 120`) and valleys, steep slopes produce stone/cliff rock, high peaks produce snow, empty sky chunks return `AllAir`.
   - `lighting`: out-of-order vertical chunk insertion (`cy = 0` then `cy = 2` then `cy = 1`) matches `relight_all`.
   - `lod` & `mesher`: 6-way `PaddedLodGrid` culls horizontal seam faces between stacked `cy = 0` and `cy = 1` coarse chunks; `generate_lod_chunk` matches `Lod0` silhouette at mountain peaks.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → `smoke_test.png` (no regressions, exit 0, zero `ERROR` log lines).
   - `cargo run -p voxel_client -- --smoke-test-lod` → `smoke_test_lod.png` (verify dramatic mountains, cliffs, snow caps, zero cracks between vertical/horizontal LOD chunks, no far-plane clipping).
3. **Docs to update**: `docs/terrain.md`, `docs/lod.md`, `docs/rendering-and-assets.md` (new block IDs/layers), `docs/client-world-sync.md`.
4. **Commit**: single clean commit once all gates pass.
