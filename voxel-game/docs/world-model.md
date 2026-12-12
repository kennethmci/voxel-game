# World Model (`voxel_core`: types / chunk / world)

## Coordinate system

All coordinates are 1×1×1 base-unit cells (`glam::IVec3`). A block of size
`S ∈ {1, 2, 4}` at anchor `p` occupies the half-open volume
`[x, x+S) × [y, y+S) × [z, z+S)`.

**Alignment rule:** arbitrary anchors — blocks do NOT align to multiples of
their size. Any anchor is valid if all `S³` cells are air and in bounds.
This is what forces cross-chunk-aware mutation logic and the
`anchor_offset` packing below.

## Block registry (`blocks.rs`)

The authoritative material table: every `block_id` and its physical meaning
lives in ONE module so terrain, chunk, mesher, lighting, raycast and the
client texture table can never disagree. IDs: `0` air, `1..=9` the historical
strata/emissive palette, `10 = WATER`. Pure `const fn` property helpers:
`is_air`, `is_fluid` (water only), `is_opaque` (not air, not fluid),
`is_collidable` (== opaque; players swim through water), `light_opacity`
(`0` air / `2` water / `15` solids), `light_passable`, `light_step_cost`.
`terrain.rs` and `chunk.rs` re-export the IDs (`terrain::STONE`,
`chunk::LANTERN` keep working).

## `CellData` (types.rs) — 4 bytes per cell

| field | type | meaning |
|---|---|---|
| `block_id` | u16 | 0 = air, else material ID |
| `size` | u8 | owning block's extent (1/2/4), 0 when air |
| `anchor_offset` | u8 | bit-packed local offset from owner's min corner: bits 0..2 = dx, 2..4 = dy, 4..6 = dz (each 0..3) |

Every cell of a multi-size block stores the same `block_id`/`size` and its
own packed offset, so **any cell can resolve its owning block's anchor**:
`anchor = cell_pos - cell.unpack_offset()`. This is how raycast hits and
removal find whole blocks without a separate block index.

`CellData::AIR` is the all-zero value; `Default` == air.

## `Chunk` (chunk.rs)

- 32³ cells, flat `Vec<CellData>` indexed `x + y·32 + z·32²`
  (`Chunk::index`, debug-asserts local range).
- `coord` is `floor_div(global, 32)` per axis.
- `light: Box<[u8; CHUNK_VOLUME]>` parallel to the cells: upper nibble
  skylight, lower nibble blocklight (see `docs/lighting.md`). Accessors
  `get_light`/`set_light`/`skylight_of`/`blocklight_of`/`set_skylight`/
  `set_blocklight`/`light_bytes`/`zero_light`. `LightLevel(pub u8)` wraps the
  packed byte. `light_emission(block_id)` gives a material's own emission
  (`LANTERN = 5 → 14`, `GLOWSTONE = 6 → 15`).
- `dirty: bool` set by `set`/`fill_box`/`new`/`with_cells`; consumed by the
  client mesh pipeline. `take_dirty()` reads-and-clears.
- `modified: bool` set by `set` (not by `new`/`with_cells`/`fill_box`);
  marks chunks that diverged from procedural terrain so the LOD manager
  caches a coarse override before releasing Lod0 memory.
- `with_cells(coord, cells)` builds from a pre-generated 32³ array (terrain).
- `fill_box(min, max, data)` fills an inclusive local box. **Does not** touch
  light: bulk writers must call `world.relight_all()` (or `relight_chunk`)
  afterwards.
- No multi-size logic here — chunks are dumb storage.

## `VoxelWorld` (world.rs)

`HashMap<IVec3, Chunk>` + public `min_y`/`max_y` height bounds
(`new()` = `[0, 256)`). Infinite horizontally, bounded vertically.

Coordinate helpers: `chunk_coord` (div_euclid), `local_coord` (rem_euclid),
`block_cells(anchor, size)` iterator over the `S³` cells.

### `place_block(anchor, block_id, size) -> Result<Vec<IVec3>, PlaceError>`

Validates in three passes, error precedence:
1. `OutOfBounds` — any target cell y outside `[min_y, max_y)`
2. `ChunkNotLoaded` — any target chunk missing
3. `Obstructed` — any target cell neither air nor fluid

Atomic: nothing is written on error. On success writes all `S³` cells with
packed offsets, runs `lighting::on_place`, and returns the deduplicated dirty
chunk coords (geometry + light changes merged). **Fluid cells are
replaceable** — placing into water displaces it (build underwater works);
`debug_assert`s `block_id != 0`.
`can_place_block(anchor, size)` is the cheap bool check (bounds + loaded +
air-or-fluid) used for previews.

### `remove_block_at(hit_pos) -> Option<(anchor, size, dirty_chunks)>`

Resolves the owning block via the cell's packed offset, clears all `S³`
cells to air, runs `lighting::on_remove`, and reports the union of geometry-
and light-dirtied chunks. `None` if air/unloaded. Always removes the WHOLE
block (a hit anywhere on a 4×4×4 deletes all 64 cells).

### Dirty marking

`mark_cell_dirty` marks the chunk containing each changed cell, plus any
loaded chunk sharing a face with a boundary cell — so placing a block that
straddles a seam (e.g. anchor x=30, S4 → cells x=30..33 across chunks 0/1)
remeshes both sides, keeping the padded-halo culling correct. Light changes
arrive through the same list via `touch_chunk`.

### Lighting hooks

`insert_chunk` → `lighting::relight_chunk`; `place_block` → `on_place`;
`remove_block_at` → `on_remove`. `relight_all`/`relight_chunk` are public and
also `mark_dirty` the chunks whose light moved. Light accessors:
`get_light`, `skylight_at`, `blocklight_at`, `set_light`, `set_skylight`,
`set_blocklight`. Details in `docs/lighting.md`.

Other API: `is_loaded`, `ensure_chunk`, `insert_chunk`, `remove_chunk` (drops
raw 32³ memory for LOD unloading), `chunk`/`chunk_mut`, `chunk_coords`,
`is_air_at`, `get_cell` (None if unloaded), `dirty_chunk_coords`,
`clear_dirty`, `mark_dirty`.

## Test map (`cargo test -p voxel_core`)

- types: offset pack roundtrip (all 64 combos), `from_u8` rejects 0/3.
- chunk: index uniqueness, get/set dirty semantics, `modified` flag (`set` vs
  `fill_box`), light nibble packing, emission table.
- world: cross-chunk S4 placement + neighbor remesh, overlap rejection,
  full S³ removal, `remove_chunk`, atomicity, height bounds.
