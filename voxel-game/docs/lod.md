# Level of Detail (`voxel_core::lod` + `voxel_client::lod_manager`)

Concentric LOD rings around the player: full-detail Lod0 near the streaming
center, three coarser rings out to `lod3_radius` chunks, and distance fog
hiding the outer edge. Core data + meshing live in `voxel_core` (pure, unit
tested); scheduling and swapping live in `voxel_client`.

## Core: `voxel_core::lod`

- `column_distance_sq` / `in_lod_disk(center, coord, radius)` / `lod_disk_count`
  — exact integer Euclidean XZ disk membership (`dx² + dz² <= r² + r`, i.e.
  `sqrt(dx² + dz²) <= r + 0.5`) shared by terrain streaming, ring scheduling,
  and the smoke-test convergence gate so ring boundaries are smooth circles
  rather than sharp axis-aligned Chebyshev squares.
- `LodLevel` — `Lod0..Lod3`; `step()` = macro-cell edge in base units
  (1/2/4/8), `grid_dim()` = `CHUNK_SIZE / step` (32/16/8/4). A `LodN` chunk
  covers the same 32³ world volume as a full-detail chunk.
- `LodCell` — `block_id` + one packed light byte (same nibble packing as
  `LightLevel`), so coarse geometry keeps both light channels.
- `LodChunk` — flat `dim³` macro-cell grid (`x + y·dim + z·dim²`).

### Downsampling (`LodChunk::from_chunk` / `downsample`)

Surface-biased dominant material, so distant hills stay green instead of
averaging to stone grey:

- A macro-cell is **solid** when its `S³` source sub-volume is ≥
  `SURFACE_SOLID_PERCENT` (25%) non-air **or** its top source layer contains
  any solid (keeps 1-unit crusts continuous).
- A solid macro-cell takes the most frequent `block_id` in the **topmost solid
  layer** of the sub-volume → the grass crust wins over the stone beneath.
  The rule reads non-air, so a water surface layer is preserved as `WATER`
  macro-cells at every coarse level (distant oceans keep their surface).
- Light: skylight = max over air cells (fallback: max over all cells when
  fully solid, so deep cells stay dark); blocklight = max over all cells
  (lantern glow survives).
- Downsampling chains: Lod0→Lod1→Lod2 == Lod0→Lod2 (tested).

### Direct coarse sampling (`TerrainGenerator::generate_lod_chunk`)

Chunks never loaded at Lod0 are sampled straight from the heightmap at macro
resolution: one `sample_column_at(center, step)` per macro-column (the slope
finite-difference radius matches the macro step, so cliff/scree strata follow
the slope at macro scale instead of scattering speckles); a macro-cell is
solid when the surface reaches its **vertical center** (the ground-floor
bottom cell is always solid, so valleys never punch fully-air columns — the
old bottom-edge test avoided holes but biased every ring's surface upward by
up to its step, and since coarser rings bias more, they poked above the finer
ring along the whole boundary as pale fogged slivers). The topmost solid cell
of the column keeps the strata crust (SNOW/CLIFF_ROCK/SAND/GRASS) at full
skylight — with multi-chunk stacks the crust lives in whichever vertical chunk
contains the surface, not always `cy = 0`; the cell below is the subsurface
band, deeper is dark `STONE`; air cells carry `FULL_SKY` so corner-light
averaging is correct. A chunk whose whole 32³ macro-volume is air (sky stack
above the terrain) returns `None` and is never inserted or meshed.

### `ChunkOverrideMap`

Player-modified chunks outlive their Lod0 memory as cached coarse grids:
`insert(coord, LodChunk)` stores one level and invalidates stale coarser
derivations; `cached(coord, level)` returns the exact level or derives it by
downsampling a finer cached one (and memoizes). The client consults this
before regenerating procedurally, so built megastructures stay visible.

## Core: LOD meshing (`voxel_core::mesher`)

- `LightGrid` — trait abstracting "grid of cells + light" over `PaddedChunk`
  and `PaddedLodGrid`, so `corner_light`/AO/smooth-light code is shared.
- `PaddedLodGrid::from_chunk(&LodChunk, [Option<&LodChunk>; 6])` — padded
  `(dim+2)³` snapshot with halos from same-level neighbors in order
  `+X, −X, +Z, −Z, +Y, −Y` (vertical halos seal the horizontal seam faces
  between stacked vertical chunks). Missing horizontal/`+Y` neighbors read as
  **sky-lit air** (open country, not the Lod0 halo's dark air — dark halo air
  painted black seams along every chunk boundary); a missing `−Y` neighbor
  defaults to **solid rock** at light 0, because the underside of a coarse
  stack is never a visible surface and sky-lit air there would emit false
  downward faces into the ground.
- `mesh_lod(&PaddedLodGrid, &LodMeshOptions { scale, skirts })` — the same
  greedy cover as `mesh_padded` at unit scale, then positions and UVs are
  multiplied by `scale = level.step()`, so a coarse quad tiles the texture
  like its full-detail equivalent (UV phase is irrelevant under `Repeat`).
  Greedy merging works on `(block_id, light)` equality — flat coarse terrain
  collapses to one quad per macro-face. **AO is skipped** (`ao = 1.0`, since it
  models 1-cell creases; at macro scale it would carve `scale`-wide crevices
  into every height step), while raw `face_shade` is kept so `VoxelLightMaterial`
  fades both Lod0 AO and directional side-face contrast continuously by camera
  distance across every ring boundary.
- **Border skirts** (`skirts: [bool; 4]`, `LOD_SIDES` order): sides facing a
  finer ring extrude a downward quad (hangs `SKIRT_DROP · scale` with
  `SKIRT_DROP = 0.5` below the bottommost exposed cell of each boundary
  column) to seal T-junction cracks where the finer surface is lower.
- **Seam nudge**: every vertex lying on a skirted boundary plane (side wall,
  skirt, top/bottom, and perpendicular side edges) is pushed `SEAM_NUDGE =
  0.05` outward so the coarse mesh stays watertight (no top-edge slot) and
  overlaps the adjacent finer ring to eliminate both coplanar z-fighting and
  T-junction cracks.

## Client: `voxel_client::lod_manager`

`LodWorldManager` (Resource, installed by `lod_manager::build(app, config,
Arc<TerrainGenerator>)`) converges the rendered set onto the ring plan around
`StreamingCenter` every frame. Columns render as **vertical stacks**: each
column in the ring disk plans `cy = 0..=col_top`, where `col_top` is the
cached per-column terrain bound (`TerrainGenerator::column_max_bound`, capped
at `y_chunk_max`), so mountains appear as multi-chunk towers instead of being
clipped at `cy = 0`:

| system | job |
|---|---|
| `plan_lod_transitions` | retire coarse stand-ins whose Lod0 mesh just arrived; despawn chunks outside all rings; queue new chunks, level changes, and boundary-signature (`LodMeshSig`) changes closest-first, ≤ 16 concurrent tasks; coords known to be sky stacks (`air` set) are skipped unless player-modified |
| `receive_lod_meshes` | drain finished `(coord, sig, Option<LodChunk>, Option<Mesh>, Option<Mesh>)` (opaque + water Bevy meshes built in the task; at most `COARSE_APPLY_BUDGET` per frame, the rest wait in the channel with their coords still `pending`), discard completions made stale in flight (outside all rings or already covered by Lod0), record `None` grids in the `air` set, swap `Mesh3d` in place on the coord's entity (never a hole between levels), and manage the optional `WaterMaterial` water child exactly like the Lod0 pipeline |
| `unload_far_lod0` | release Lod0 32³ memory once the chunk left the Lod0 radius AND its coarse replacement is on screen; re-dirty surviving Lod0 neighbors (horizontal AND vertical) so they re-emit their outer boundary faces; player-modified chunks get a Lod1 override cached first; `TerrainStream::forget` lets the chunk stream back later |
| `sync_lod_fog` | push `detail_fade_start = 0.22·lod0_edge`, `detail_fade_end = lod0_edge − 32`, `fog_start = 0.42·edge`, `fog_end = max(edge − 80, 0.85·edge)` (`edge = lod3_radius·32`) into the block material — fog *geometry* only; `fog_color` is owned by `atmosphere.rs` (its chain runs `.after` this system) |

`LodConfig` defaults: circular disk radii 8 / 16 / 30 / 48 chunks
(`in_lod_disk`); `level_at(center, coord)` maps column position → target level,
`None` beyond the outer ring. Circular disks remove 90° Chebyshev corner
chevrons and cut ~21% of total chunks (the fog-buried diagonal corners) while
pushing Lod0 35% further out (`~272` world units).

**Draw-distance quality (settings-screen seam):** `LodQuality::{Low, Medium,
High}` presets — radii `6/12/22/34`, `8/16/30/48` (default), `10/20/40/64` —
applied via `LodConfig::from_quality` / `apply_quality`. Because the stream
radius, fog band, and detail fade all derive from the radii, this one knob
retunes the whole draw distance (Low ≈ 2× fps in the ground view). CLI form:
`--lod-quality low|medium|high`. The coarse task/apply budgets scale with
`world_sync::StreamQuality` (see `client-world-sync.md`).

Each rendered coarse chunk records its `LodMeshSig` (level + 6-bit same-level
mask: bits 0–3 horizontal neighbors, bit 4 = a `+Y` stack position exists,
bit 5 = a `-Y` one does + 4-bit finer-ring skirt mask). When
`StreamingCenter` shifts, a chunk that stays at the same `LodLevel` but moves
onto or off a ring boundary gets a new signature and is queued for re-meshing
(reusing its cached `LodChunk`), preventing missing side walls along shifted
seams.

Source priority per coarse build: cached same-level `LodChunk` (for signature-
only rebuilds) → `ChunkOverrideMap` (player edits) → live modified Lod0 chunk
(downsampled while still loaded; a Lod1 copy is cached for the future) →
`generate_lod_chunk` (procedural; `None` → recorded as a sky stack). Same-level
neighbor halos (all six sides) are determined strictly from the **current ring
plan** (never from a transitioning neighbor's stale rendered level), reusing
cached same-level neighbors or generating missing ones asynchronously on the
compute pool so culling never depends on build order. Skirt flags mark sides
whose neighbor ring is finer. `LodWorldManager::is_quiet()` reports an empty
pending set and zero in-flight tasks (the LOD smoke gate waits on it).

System order: the chain runs `.after(world_sync::receive_meshes)` so coarse
retirements observe this frame's Lod0 mesh arrivals (same-frame swap).

## Fog

The block material owns a linear distance fog (uniforms `fog_start`,
`fog_end`, `fog_color`, binding 0; blended in `voxel_light.wesl` against
`view.world_position`). Defaults `1e9 / 1e9+1 / white` make it a no-op, so
the diorama smoke test is unaffected. The camera's Bevy `DistanceFog` was
removed — the material fog replaces it and covers coarse and fine geometry
identically. Since the day-night/clouds feature the split is: `sync_lod_fog`
pushes the distances (sized to the rings), `atmosphere::sync_voxel_material`
pushes `fog_color` (the horizon color of the current time of day), so terrain
and the sky dome/clouds always dissolve into the same color.

## Verification

- `cargo test -p voxel_core` — downsampling surface bias, chain equality,
  solid threshold + top-layer rule, light aggregation, override map,
  direct coarse sampling (strata crust at every level and vertical chunk,
  peak silhouette matches Lod0, no valley air holes), 6-way vertical halo
  seam culling, and `mesh_lod` scale/UV/skirt/merge/halo gates.
- `cargo run -p voxel_client -- --smoke-test-lod` → `smoke_test_lod.png`:
  terrain must roll unbroken through Lod0→Lod3 into a fog-faded horizon, no
  magenta, no cracks at ring boundaries (see `smoke-test.md`).
