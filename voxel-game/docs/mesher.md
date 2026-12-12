# Mesher (`voxel_core::mesher`)

Turns a chunk into a triangle mesh with correct face culling between
mismatched block sizes, continuous UV tiling, and per-vertex baked lighting
(smooth skylight/blocklight + ambient occlusion). Pure: operates on
`PaddedChunk` snapshots, no world access, thread-safe.

## Two passes: opaque + water

`mesh_padded_split(&padded) -> ChunkMeshes { opaque, water }` runs the greedy
cover twice, once per `Pass`:

| pass | owns a face when… | a neighbor hides the face when… |
|---|---|---|
| `Opaque` | `is_opaque(cell)` | `is_opaque(neighbor)` |
| `Water` | `is_fluid(cell)` | `!is_air(neighbor)` |

So opaque faces expose against air **and water** (a lake bed is visible
through the ocean), while water-water and water-solid contacts are interior
and culled (a flat ocean merges to exactly **1 quad per chunk**). The
opaque-only entry points (`mesh_padded`, `mesh_chunk`, `mesh_lod`) keep their
old signatures; `mesh_chunk_split` / `mesh_lod_split` return `ChunkMeshes`.
`LightGrid::solid_at` means **opaque** everywhere, so water never occludes AO
corners or dilutes smooth-light averages.

Water `+Y` faces sink by `WATER_TOP_RECESS = 0.12` below the cell top when air
is above (a meniscus so shorelines read as a surface, not full cubes); side
faces stay flush, and coarse water gets no recess/skirt interplay.

## Step 1 — `PaddedChunk::from_world(world, coord)`

Copies the chunk's 32³ cells **and their packed light bytes** plus a 1-cell
halo from the 26 neighbors into two flat 34³ arrays (`index = x + y·34 +
z·34²`, padded coords `0..34`, inner cells at `p + 1`). Unloaded neighbor
cells read as air whose light extrapolates from the nearest boundary column of
the chunk (air above terrain stays sky-lit and the top 1–2 surface blocks pick
up sky light from the air cell above them, while sealed subterranean interiors
stay dark) so the outer edge of the Lod0 ring never paints a black seam against
Lod1. The halo is what lets a block straddling a chunk seam cull faces
correctly on BOTH sides, and it is also what makes the light sampled at a chunk
border correct.

`PaddedChunk::get(p)` → `CellData`, `PaddedChunk::get_light(p)` → `LightLevel`.

## Step 2 — `mesh_padded`: greedy sub-face cover

For each of the 6 face directions and each of the 32 planes along that
direction's normal axis:

1. Build a 32×32 grid: `block_id` where the cell is non-air AND its neighbor
   along the face normal is air; 0 ("not exposed") otherwise. Adjacent solid
   cells — same block or a different neighboring block — cull internal faces
   automatically.
2. For every exposed cell, compute the **four corner light values** of its
   sub-face (see Step 3) and cache them.
3. Greedy rectangle cover, scanning v then u: seed at the first unclaimed
   exposed cell, grow right while `block_id` matches, the cell is unclaimed,
   **and the new cell's four corner lights are mutually equal and equal to the
   seed's**; then grow down while every cell in the next row satisfies the
   same test. Claim the rectangle and emit one quad.

Merge condition is **same face + same `block_id` + uniform, equal corner
light**. Flat, evenly lit terrain still collapses (a 32×32 grass plain under
open sky is 1 quad per face), but any light gradient — an AO corner, a
torch's falloff, a cave's darkness — forces the rectangle to split, all the
way down to 1×1 sub-faces. That is deliberate: one quad can only interpolate
its corner values, so merging across a gradient would smear it.

## Step 3 — per-corner light (`corner_light`)

Light is computed **per sub-face corner**, not on a shared vertex grid,
because the ambient-occlusion test depends on which cell owns the vertex (the
`forward` air cell differs per owning sub-face).

For a corner of a sub-face whose air side is `forward`:

- `side1 = forward ± u_axis`, `side2 = forward ± v_axis`,
  `corner = forward ± both`. The sign points toward the corner being shaded.
- **AO level:** `0` if `side1 && side2` (two occluders on the same edge crush
  it completely), else `3 − (side1 + side2 + corner)` solid count → `0..=3`,
  mapped by `AO_CURVE = [0.45, 0.65, 0.82, 1.0]`.
- **Smooth light:** average `skylight` and `blocklight` over the four cells
  `{forward, side1, side2, corner}`, **skipping solids** (a solid cell has no
  light to contribute). Each channel is then divided by `MAX_LIGHT` and
  multiplied by the AO factor.

`push_quad` emits the four vertices with `color = [sky·ao, block·ao,
face_shade, ao]` (carrying the raw `ao` factor in alpha so the block material
can fade micro-scale AO smoothly over distance) and picks the triangulation
diagonal from the corner AO:
`[0,1,2, 2,3,0]` when `ao0 + ao2 > ao1 + ao3`, else `[1,2,3, 3,0,1]`, so the
diagonal always runs between the two *brighter* corners and the AO gradient
never cuts across a disagreement.

`face_shade(dir)`: `+Y = 1.0`, `±Z = 0.82`, `±X = 0.70`, `−Y = 0.55`. It is
stored per vertex (channel B) rather than computed in the shader, so the
client's material stays a single multiply.

## UV rules

- Per-face `u`/`v` axes come from `FACE_SPECS` (e.g. +X face: u=z, v=y);
  the normal axis is `3 - u_axis - v_axis`.
- A quad's UV base is the **min-corner cell's anchor offset** along u/v;
  the rectangle grows by whole units: `uv = base + corner_offset · dim`.
- A full S×S block face therefore spans `[0, S]` (min corner always has
  in-plane offset 0).
- **Why merged quads render identically to unmerged sub-faces:** the
  per-cell texture coordinate under merging is `base + (pos − min)`, which
  differs from the cell's own `[offset, offset+1]` mapping by an *integer*
  at every point. With `ImageAddressMode::Repeat`, integer UV shifts are
  texture-identical. (Requires nearest sampling for exactness; linear
  filtering would still be fine at integer texel boundaries.)

## Vertex/index layout

`ChunkMesh { vertices: Vec<MeshVertex>, indices: Vec<u32> }`, triangle
lists, quads as 4 consecutive CCW-from-outside vertices + either
`[0,1,2, 2,3,0]` or `[1,2,3, 3,0,1]` (see Step 3).
`MeshVertex { position [f32;3] (local chunk space 0..32), normal, uv
[f32;2], block_id: u16, color [f32;4] }`. The client positions the chunk
entity at `coord * 32`, maps `block_id` → texture-array layer, and uses
`color` as the lighting input (see `docs/rendering-and-assets.md`).
`ChunkMesh::colors()` returns one `[f32;4]` per vertex for the client.

`mesh_chunk(world, coord)` = snapshot + mesh convenience (used by tests and
the smoke harness).

## LOD pass: `mesh_lod` (coarse macro-grids)

Distant chunks are meshed from `LodChunk` macro-grids (`voxel_core::lod`)
with the same greedy cover, at `scale = level.step()`:

- `LightGrid` is a small trait (`solid_at` / `light_at` at padded coords)
  implemented by both `PaddedChunk` and `PaddedLodGrid`, so `corner_light`,
  AO and smooth light are shared verbatim.
- `PaddedLodGrid::from_chunk(&LodChunk, [Option<&LodChunk>; 4])` builds a
  `(dim+2)³` snapshot with horizontal halos from same-level neighbors in
  `LOD_SIDES` order (`+X, −X, +Z, −Z`); missing neighbors read as sky-lit
  air (distant terrain is open country — dark halo air would paint black
  seams along every chunk boundary). The halo culls faces shared between
  same-level ring neighbors exactly (no coplanar z-fighting inside a ring).
- `mesh_lod(&grid, &LodMeshOptions { scale, skirts })` merges on
  `(block_id, light)` equality and multiplies positions and UVs by `scale`,
  so a coarse quad tiles the texture like its full-detail equivalent and flat
  coarse terrain collapses to one quad per macro-face. `corner_light` runs
  with AO disabled (`ao = 1.0`; macro-scale AO would model `scale`-wide
  crevices), and faces keep raw `face_shade` in channel B — the block material
  fades both Lod0 AO and directional side-face contrast continuously with
  camera distance so coarse and fine rings meet with identical shading.
- **Border skirts**: for each side flagged in `skirts` (facing a finer ring),
  the bottommost exposed cell of a boundary column (air outward AND air
  below, or `y == 0`) extrudes a downward quad hanging `SKIRT_DROP · scale`
  below its bottom edge — sealing T-junction cracks where the finer surface
  sits lower.
- **Seam nudge**: every vertex on a skirted boundary plane (boundary wall,
  skirt, top/bottom, and perpendicular side edges) is offset outward by
  `SEAM_NUDGE` (0.05), keeping the coarse chunk watertight while overlapping
  the adjacent finer ring to defeat both coplanar z-fighting and T-junction
  cracks along the seam.

## Test map

- Culling gates: S2-against-S4 and 4×S1-against-S4 expose 12 sub-faces
  (measured via `covered_area`, merge-invariant); cross-chunk seam block
  culls across the halo (0 area on the seam plane).
- Merge gates (built on a lit world, asserting per face plane because a
  shaded underside legitimately stays subdivided): lone S4 merges each evenly
  lit face to 1 quad with all 16 underside sub-faces still covered; lone S1 →
  6; adjacent S1 pair merges each face; row of four S1 merges; merge stops at
  block-id boundaries; a lantern's falloff splits a wall into >1 quad.
- UV gates: S4 face = single quad spanning [0,4] with integer UVs; S2 →
  [0,2]; S1 → unit.
- Light gates: colors are 1-per-vertex and normalized; open sky lands in
  channel R at 1.0 with G at 0; face shade follows direction; corners beside
  geometry are darker than open ground and never below `AO_CURVE[0]`; a
  sealed lantern box lights only channel G; both triangulation diagonals
  occur once AO varies.
- Winding: every triangle's geometric normal matches its vertex normal.
- Water gates: pass separation (water cells emit only in the water pass and
  vice versa); water-water and water-solid contacts cull (flat ocean = 1 top
  quad per chunk); the `+Y` face of a water cell under air sinks by
  `WATER_TOP_RECESS` while side faces stay flush; a lake bed keeps its opaque
  faces exposed against water; water never acts as an AO occluder; the LOD
  split pass emits scaled water quads.
- LOD gates: a lone macro-cell yields 6 scaled quads with UVs spanning
  `0..scale`; greedy merge collapses an 8×8×4 solid box to 6 macro-face
  quads; a skirted boundary column emits a skirt quad hanging `0.5·scale`
  below the run's bottom edge (only the bottommost exposed cell, so runs
  don't stack coplanar skirts); skirted boundary faces land on plane
  `32 + SEAM_NUDGE`; a same-level halo neighbor culls the shared boundary
  face that the bare grid draws.
