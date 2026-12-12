# Terrain (`voxel_core::terrain`)

Deterministic procedural terrain: chunk cell arrays derived purely from
`(TerrainConfig, chunk_coord)`, so generation is thread-safe, seed-replayable,
and never touches `VoxelWorld`.

## `TerrainConfig`

| field | default | meaning |
|---|---|---|
| `seed` | 0 | `noise::Perlin::new(seed)` |
| `base_height` | 16.0 | mean surface height (cells) |
| `amplitude` | 10.0 | hill amplitude |
| `frequency` | 0.02 | noise cycles per cell |
| `min_height` / `max_height` | 1 / 64 | surface clamp (inclusive) |

## Rules

- `surface_height(x, z)`: two Perlin octaves —
  `n = perlin([fx, fz])·0.7 + perlin([4fx, 4fz])·0.3`, then
  `round(base + amplitude·n)` clamped to `[min_height, max_height]`.
- `generate_chunk_cells(coord) -> Vec<CellData>` (flat 32³, `Chunk::index`
  order): for each column, solid `y ∈ [0, h]` with
  - `y == h` → `GRASS` (id 3)
  - `h-3 < y < h` → `DIRT` (id 2) (two below surface)
  - deeper → `STONE` (id 1)
  Above the surface: air. All cells are S1 (`size: 1, anchor_offset: 0`).
- Material ID constants `STONE/DIRT/GRASS` match the client palette
  (`textures::block_color`).

### Coarse sampling (`generate_lod_chunk` / `sample_terrain_lod`)

For LOD rings, chunks never loaded at Lod0 are sampled straight from the
heightmap at macro resolution (`lod.md`): one `surface_height` eval per
macro-column center; a macro-cell is solid when the surface reaches its
vertical center (the bottom cell is always solid). The topmost solid cell of
the column (surface reaches its center but not the next cell's) is `GRASS`
with full skylight — the Lod0 crust survives at every level — the cell below
is `DIRT`, deeper cells are `STONE` and dark, air cells carry `FULL_SKY`.
`sample_terrain_lod(coord, level, seed)` is the free-function
entry point.

The client streams these via `Chunk::with_cells` + `VoxelWorld::insert_chunk`
(see `client-world-sync.md`). `--seed N` on the CLI feeds `TerrainConfig.seed`.

Note: `surface_height` constructs a `Perlin` per call — fine at current
chunk rates; cache a `Perlin` in the config if generation ever hot-paths.

## Test map

- Same seed + coord → identical arrays; different seed → different.
- Every column solid up to `surface_height`, grass exactly at the surface,
  air above (checked over a whole chunk).
- Clamp bounds hold over a 64×64 scan.
- LOD: coarse grid agrees with the Lod0 heightmap per macro-column (solid
  below the surface center, air above), the topmost solid macro-cell keeps
  the grass crust + full skylight across Lod1–Lod3
  (`coarse_crust_is_grass_at_every_level`), valleys near `min_height` never
  punch fully-air columns (`coarse_columns_never_punch_holes`), every
  `LodLevel` produces valid terrain, and `sample_terrain_lod` matches
  `generate_lod_chunk` for the same seed.
