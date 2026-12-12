# Raycast (`voxel_core::raycast`)

3D DDA voxel traversal (Amanatides & Woo) with multi-size anchor
resolution. Used for block interaction and the selection gizmo.

## `raycast(world, origin, direction, max_distance) -> Option<RaycastHit>`

Algorithm:
1. `dir = direction.normalize_or_zero()`; zero → None.
2. Start cell = `origin.floor()`. If the origin cell is solid → **None**
   (camera buried in geometry; no meaningful entry face).
3. Standard DDA: per-axis `step = sign(dir)`, `t_delta = 1/|dir|` (∞ on
   zero axes), `t_max` = distance to the next boundary per axis. Loop:
   advance across the nearest boundary (track which axis), bail if
   `t > max_distance`, step the cell, and test it.
4. The entry face is opposite the travel axis: `face_normal = -step_axis`.
5. On the first non-air cell, `resolve_hit` recovers the owning block:
   `block_anchor = hit_cell - cell.unpack_offset()`, size via
   `BlockSize::from_u8`.

Unloaded chunks read as air (rays pass through ungenerated space).

`RaycastHit { hit_cell, block_anchor, block_size, block_id, face_normal }`.

## `RaycastFilter` / `raycast_filtered`

`RaycastFilter { hit_fluids: bool }` decides which cells stop the ray:
`hit_fluids = false` (the default used by `raycast`) treats fluid cells as
pass-through, so interaction rays cross water and players can break/place
blocks underwater without the water blocking their aim; `raycast_filtered`
takes an explicit filter for callers that want to target the water surface
itself.

## `placement_anchor(hit, selected_size) -> IVec3`

Anchor for placing a fresh block of the selected size flush against the
struck face:
- positive face normal: `hit_cell + face_normal`
- negative face normal: `hit_cell + face_normal * selected_size` (grows
  back toward the ray origin)

Because anchors are arbitrary (no size alignment), the same formula works
for S1/S2/S4 against any block size; `place_block` still validates air/
bounds/loaded and can reject with `Obstructed` etc.

## Test map

- S4 anchor resolution across chunk seams (hit a sub-cell, get the whole
  block's anchor + size + id + face).
- Misses: empty world, and blocks beyond `max_distance`.
- Unloaded chunks treated as air.
- `placement_anchor` verified for all 6 faces × all 3 sizes.
- S4 negative-face offset; diagonal corner-adjacent hits.
