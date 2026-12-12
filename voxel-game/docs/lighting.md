# Lighting (`voxel_core::lighting`)

Two independent 4-bit light channels per cell, propagated with breadth-first
flood fills, updated incrementally on every block edit. Pure Rust, no Bevy.

## Storage

Each chunk carries `light: Box<[u8; CHUNK_VOLUME]>` parallel to its cells:
upper nibble = **skylight**, lower nibble = **blocklight**. `MAX_LIGHT = 15`.
`LightLevel(pub u8)` wraps the packed byte with `skylight()`, `blocklight()`,
`with_skylight(v)`, `with_blocklight(v)`, `is_dark()`.

Light lives in **air** cells. A solid cell stores only its own emission (and
only for blocklight); everything else reads back as 0. Skylight is a property
of the air column; blocklight is a property of the air around an emitter.

`chunk::light_emission(block_id)` maps a material to its blocklight strength:
`LANTERN (5) → 14`, `GLOWSTONE (6) → 15`, everything else 0.

World-level accessors: `get_light(global) -> Option<LightLevel>`,
`skylight_at`, `blocklight_at`, `set_light`, `set_skylight`, `set_blocklight`
(the setters return `false` for unloaded chunks).

## Channels

`Channel::Skylight` / `Channel::Blocklight` select which nibble a pass reads
and writes; the flood/darken machinery is shared.

### Skylight

1. `sky_tops` / `column_top` find, per `(cx, cz)` chunk column, the highest
   loaded chunk top `((c.y + 1) * 32).min(world.max_y)`, so column scans never
   walk into unloaded space above the loaded stack.
2. `scan_column` walks down from the top of the world carrying a running level:
   air cells above (and including the first unobstructed run) get level 15 —
   straight-down skylight does **not** decay through air. **Water decays it:
   each fluid cell the column passes subtracts `light_opacity(WATER) = 2`**, so
   an open-sky ocean surface reads 13 and dims −2 per cell of depth. The scan
   stops at the first opaque cell (fluids are passable and keep the walk
   going). The walk is chunk-wise (one world-map lookup per chunk-column, then
   direct array access per cell), because a per-cell `world.get_cell` walk
   costs ~3 hash lookups per cell and dominated streamed-chunk insertion cost.
3. `flood` then spreads those seeds sideways and upward, so light bends around
   corners and into caves.

Light never enters an unloaded chunk, and never crosses one: a chunk that
isn't loaded is a wall. `light_does_not_leak_through_unloaded_chunks` guards it.

### Blocklight

`emission_seeds` scans every loaded chunk for cells with
`light_emission(block_id) > 0`, seeds them at that level, and floods in all
six directions (water carries blocklight too, at the water step cost).

## Propagation primitives

- `flood(world, channel, queue, touched)` — additive BFS. Each queued
  `(pos, level)` tries to push `level − cost(neighbor)` into every
  **light-passable** neighbor (air or fluid; opaque solids and unloaded cells
  are walls); a neighbor only accepts a strictly higher value than it already
  holds (classic Minecraft-style additive flood fill). The step cost is
  `light_step_cost`: `1` per air cell, `2` per water cell — so the BFS fixed
  point is `max over paths of 15 − Σ costs`, and lateral entry into a pool
  from open-sky air yields 13 at any depth beside the rim.
- `darken(world, channel, seeds, touched)` — removal pass. Drains every seeded
  cell to 0 and collects the still-lit cells on the boundary of the drained
  region; those become the seeds for the re-flood (same passable/cost rules).
- `push_lit` / `push_current` seed a queue from known levels or by re-reading
  the stored value (used when a pass may have drained the position in between).

Every pass records the chunk coords it wrote into `touched`, and `finish`
filters that to loaded chunks: that list is the caller's dirty list.

## Entry points

| call | what it does |
|---|---|
| `relight_all(world)` | zeroes every loaded chunk's light, re-runs both channels from scratch, returns the touched chunks. The sledgehammer; correct by construction. |
| `relight_chunk(world, coord)` | lights one freshly inserted chunk and repairs the light across its borders (used by `insert_chunk`, i.e. terrain streaming). |
| `on_place(world, anchor, size, block_id, touched)` | incremental: zeroes light (keeps own emission) on placed cells, rescans the `(x, z)` footprint for skylight, runs darkness passes for both channels, then re-floods from surviving boundaries and new emitters; records affected chunks in `touched`. |
| `on_remove(world, anchor, size, removed_id, touched)` | incremental: clears freed cells' light, rescans the `(x, z)` footprint for skylight, runs darkness passes for both channels (draining removed emitters' pools), then re-floods from neighboring lit cells and newly exposed sky; records affected chunks in `touched`. |

`VoxelWorld` wires these in so callers cannot forget them:

- `insert_chunk` → `relight_chunk`
- `place_block` → `on_place`
- `remove_block_at` → `on_remove`
- `relight_all` / `relight_chunk` on the world additionally `mark_dirty` the
  chunks whose light changed, so anything that writes cells directly
  (`Chunk::fill_box`, terrain import) still remeshes after a manual relight.

`relight_all` and `relight_chunk` return `Vec<IVec3>` of the chunks whose
light changed; `on_place` and `on_remove` populate the caller's `touched` set,
which `place_block` and `remove_block_at` merge into their returned dirty
list, so a chunk that only got *darker* is remeshed exactly like one that got
geometry.

## Ordering rule for incremental edits

In `on_remove` the darkness pass must run **before** the flood is seeded from
the neighbors, and the flood must re-read their values (`push_current`) rather
than capture them up front — a neighbor that looked lit may itself be drained
by the darkness pass. Getting this backwards leaves stale light behind, which
`incremental_light_matches_a_full_relight` catches immediately.

## Test map

- Skylight: full 15 above the first solid and 0 below it; idempotent relight;
  no leak through unloaded chunks; a late-inserted chunk receives (and returns)
  light across the seam and matches a full rebuild exactly.
- Water: an open-sky pool reads `15 − 2·depth` down its center column (wide
  pools so the vertical sun path dominates), lateral entry from rim air yields
  13 at any depth, and a covered pool stays dark; blocklight dims −2 per water
  cell crossing an ocean.
- Blocklight: −1 per step falloff, emission-radius cutoff, glowstone brighter
  than a lantern, solid cells keep only their own emission.
- Placement: capping a roof hole drains the room behind it; a roof shadows the
  cell under it; an emitter dirties the chunks it lights; an S4 caps its whole
  4×4 footprint and nothing beside it.
- Removal: breaking a ceiling block drops light through the shaft (−1 per cell
  of horizontal seep); breaking a lantern drains its glow and leaves the freed
  cell open to the sky; opening a doorway relights a sealed room.
- Equivalence: 40 randomized place/remove steps, each followed by a
  full-rebuild comparison over every non-dark cell of every loaded chunk.
