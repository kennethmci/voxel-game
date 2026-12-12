# Terrain (`voxel_core::terrain`)

Deterministic multi-noise terrain: chunk cell arrays derived purely from
`(TerrainConfig, chunk_coord)`, so generation is thread-safe, seed-replayable,
and never touches `VoxelWorld`. The generator composes cached noise fields —
continentalness, erosion, a ridged multifractal, a domain warp, surface
detail, and a 3D overhang field — through spline tables into high-relief
landscapes: mountains to `max_height = 220`, sheer cliffs, terraced mesas, and
basins dipping below `sea_level`.

## `TerrainConfig`

| field | default | meaning |
|---|---|---|
| `seed` | 0 | base seed; each noise field gets `sub_seed(seed, salt)` |
| `min_height` / `max_height` | 4 / 220 | surface clamp (inclusive); `min_height ≥ 4` keeps every ground-floor Lod3 macro-cell solid |
| `sea_level` | 48 | waterline hook (future water volumes); beaches form within +2 cells |
| `snow_line_y` | 176 | snow caps at/above this y on gentle slopes |
| `continent_frequency` | 0.0018 | basins vs highlands vs ranges |
| `erosion_frequency` | 0.004 | where terrain flattens/terraces |
| `ridge_frequency` | 0.006 | peaks-and-valleys field |
| `warp_amplitude` | 48.0 | domain-warp displacement (cells) curving mountain chains |
| `overhangs` | true | 3D-noise ledge carving on steep slopes |

`TerrainConfig` keeps one-shot convenience methods (`surface_height`,
`generate_chunk_cells`, `generate_lod_chunk`) that build a throwaway
generator; hot paths call `config.generator()` once and share the resulting
`Arc<TerrainGenerator>` (all six `Perlin` fields are cached, zero per-call
construction).

## Height pipeline (`TerrainGenerator::raw`)

1. **Domain warp**: sample grid displaced by `warp_amplitude · Perlin` so
   ranges curve organically.
2. **Continentalness** `[-1, 1]` → `CONTINENT_SPLINE` (smoothstep-interpolated
   control points) → base height as a fraction of `[min_height, max_height]`.
3. **Ridged multifractal** `r = (1 − |fbm|)²` (4 octaves) adds sharp crests,
   gated by `mountain = smoothstep(0.05, 0.65, continent)` and damped by
   erosion: `amplitude = span · 0.24 · mountain · (1 − 0.8·erosion)`.
4. **Detail** octave (±2.5 cells) breaks up flat spline plateaus.
5. **Terracing**: strong erosion in mountainous ground snaps height toward
   24-cell mesa steps anchored at `sea_level`.
6. Clamp to `[min_height, max_height]`.

`surface_height(x, z)` is the rounded result. `sample_column(x, z)` returns a
`ColumnSample { height, slope, ridge, continent, erosion, biome }` — slope is
the height-field gradient magnitude via central differences (radius 2);
`sample_column_at(x, z, radius)` takes a custom radius so coarse (LOD)
generation measures slope at macro-cell scale (`radius = step`), which keeps
cliff material off gently rolling hills instead of scattering grey speckles.
`BiomeKind` (`Basin`/`Lowland`/`Highland`/`Cliff`/`AlpinePeak`) is the query
hook for future vegetation/weather systems.

## Strata (`surface_material` + fill)

Surface material by elevation and slope (checked in order):

| condition | surface | band (depth 1–3) | deeper |
|---|---|---|---|
| `h ≥ snow_line_y` and slope ≤ `CLIFF_SLOPE` (1.35) | `SNOW` (7) | `CLIFF_ROCK` | `STONE` |
| slope > 1.35 | `CLIFF_ROCK` (8) | `CLIFF_ROCK` | `STONE` |
| slope > `SCREE_SLOPE` (0.95) | `SAND` (9) scree | `SAND` | `STONE` |
| `h ≤ sea_level + 2` | `SAND` (9) beach | `SAND` | `STONE` |
| otherwise | `GRASS` (3) | `DIRT` (2) | `STONE` |

`generate_chunk_cells(coord) -> Option<Vec<CellData>>` fills solid `y ∈
[bottom, min(h, top)]` per column with those strata (one `ColumnSample` per
column, 1,024 per chunk, not 32,768) and returns `None` for whole-chunk sky
(`max h < bottom` **and** `bottom > sea_level`) so streaming skips
allocation/insertion/meshing entirely. **Water fills every column's
`(h, sea_level]`** with `WATER` (id 10), so ocean/lake basins generate as
water columns; a fully-submerged chunk row below the sea line always
generates. On steep slopes (`slope > CLIFF_SLOPE`) the 3D `overhang` field
carves ledges out of cells within 12 of the surface — **removal-only**, so
`height` stays a hard ceiling and the sky-chunk test stays exact.
`column_max_bound(cx, cz)` (max over a 5×5 sample grid + margin 20, capped at
`max_height`, floored at `sea_level`) is the streaming pre-check that bounds
each column's vertical chunk stack without generating anything.

Material IDs come from `voxel_core::blocks` (re-exported here):
`STONE=1, DIRT=2, GRASS=3` unchanged; `SNOW=7`, `CLIFF_ROCK=8`, `SAND=9`,
`WATER=10` — kept in sync with `textures::BLOCK_LAYERS = 16` and
`block_color` in the client.

### Coarse sampling (`generate_lod_chunk` / `sample_terrain_lod`)

For LOD rings, chunks never loaded at Lod0 are sampled straight from the
heightmap at macro resolution (`lod.md`): one `sample_column_at(center,
step)` per macro-column; a macro-cell is solid when the surface reaches its
vertical center (the ground-floor bottom cell is always solid). The topmost
solid cell of the column keeps the strata crust at full skylight — the crust
lives in whichever vertical chunk contains the surface, not always `cy = 0`.
Non-solid macro-cells whose center sits at or below `sea_level` become
`WATER` up to the coarse sea line (skylight `15 − 2·depth`, saturating), so
distant oceans keep their surface at every ring. `generate_lod_chunk(coord,
level)` returns `None` when the whole 32³ macro-volume is air (sky stack).
`sample_terrain_lod(coord, level, seed)` is the free-function entry point.

The client streams via `Chunk::with_cells` + `VoxelWorld::insert_chunk` (on a
compute-pool task, so the insert-time relight never touches the main thread)
and drives coarse rings from the same `Arc<TerrainGenerator>`
(`client-world-sync.md`). `--seed N` on the CLI feeds `TerrainConfig.seed`.

## Test map

- Same seed + coord → identical arrays; different seeds → different height
  fields (`generation_is_deterministic`).
- Every column solid up to `surface_height` with correct strata, air above;
  clamp bounds hold over a wide scan.
- LOD: coarse grid agrees with the Lod0 heightmap per macro-column; the
  topmost solid macro-cell keeps a strata crust across Lod1–Lod3 at the
  vertical chunk that contains the surface
  (`coarse_crust_is_strata_at_every_level`); the coarse silhouette at mountain
  peaks matches Lod0 within one macro-cell
  (`coarse_silhouette_matches_lod0_at_peaks`); valleys never punch fully-air
  columns; `sample_terrain_lod` matches `generate_lod_chunk`.
