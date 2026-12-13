//! Dual-channel light propagation.
//!
//! Every cell carries two 4-bit channels (see [`LightLevel`]):
//!
//! * **skylight** — exposure to the sky. A column scan paints `15` into every
//!   air cell above the first light-blocking cell; water transmits skylight
//!   with a `-2` attenuation per cell of depth (see
//!   [`light_opacity`](crate::blocks::light_opacity)), so sunlit lakes glow
//!   brightly at the shallows and darken naturally toward the bottom. The
//!   remainder of the world is lit by a 6-way BFS.
//! * **blocklight** — light from emissive blocks ([`light_emission`]), seeded
//!   from the emitting blocks themselves and spread by the same BFS.
//!
//! Propagation runs over *loaded*, light-passable cells (air and fluids; see
//! [`light_passable`](crate::blocks::light_passable)): an unloaded neighbor or
//! an opaque solid is not passable, so light never leaks into the void, and it
//! is recomputed for a chunk when that chunk's neighbors arrive
//! ([`relight_chunk`]). Each BFS step costs the target cell's
//! [`light_step_cost`](crate::blocks::light_step_cost) — 1 through air, 2
//! through water.
//!
//! Three entry points cover every mutation path:
//!
//! | change | entry point |
//! |---|---|
//! | bulk load / full rebuild | [`relight_all`] |
//! | a chunk is inserted (terrain streaming) | [`relight_chunk`] |
//! | `place_block` / `remove_block_at` | [`on_place`] / [`on_remove`] |
//!
//! The incremental passes are local: a darkness pass drains exactly the cells
//! whose light lost its supporting path, and a flood-fill re-lit pass flows the
//! surviving boundary back in. Cost is proportional to the region that actually
//! changes, not to the world.

use std::collections::{HashMap, HashSet, VecDeque};

use glam::IVec3;

use crate::blocks;
use crate::chunk::{light_emission, LightLevel, MAX_LIGHT};
use crate::types::{BlockSize, CHUNK_SIZE};
use crate::world::VoxelWorld;

/// The six cardinal steps used by every flood-fill.
const NEIGHBORS: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

/// Horizontal steps: vertical skylight comes from the column scan, so the BFS
/// only needs to seed cells that can light a *side* neighbor.
const HORIZONTAL: [IVec3; 4] = [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z];

/// Which of the two packed nibbles a propagation pass drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Skylight,
    Blocklight,
}

/// Chunks whose light changed, collected while a pass runs.
type Touched = HashSet<IVec3>;

// -- Channel accessors ------------------------------------------------------

#[inline]
fn level_of(world: &VoxelWorld, pos: IVec3, ch: Channel) -> u8 {
    match ch {
        Channel::Skylight => world.skylight_at(pos),
        Channel::Blocklight => world.blocklight_at(pos),
    }
}

#[inline]
fn set_level_of(world: &mut VoxelWorld, pos: IVec3, ch: Channel, val: u8, touched: &mut Touched) {
    let changed = match ch {
        Channel::Skylight => world.set_skylight(pos, val),
        Channel::Blocklight => world.set_blocklight(pos, val),
    };
    if changed {
        touched.insert(VoxelWorld::chunk_coord(pos));
    }
}

#[inline]
fn touch(touched: &mut Touched, pos: IVec3) {
    touched.insert(VoxelWorld::chunk_coord(pos));
}

// -- Column skylight --------------------------------------------------------

/// Highest loaded cell `y + 1` per chunk column, clamped to `max_y`. Scanning a
/// column never walks into unloaded space above the loaded stack.
fn sky_tops(world: &VoxelWorld) -> HashMap<(i32, i32), i32> {
    let mut tops: HashMap<(i32, i32), i32> = HashMap::new();
    for c in world.chunk_coords() {
        let key = (c.x, c.z);
        let top = ((c.y + 1) * CHUNK_SIZE as i32).min(world.max_y);
        let e = tops.entry(key).or_insert(i32::MIN);
        *e = (*e).max(top);
    }
    tops
}

#[inline]
fn column_top(world: &VoxelWorld, tops: &HashMap<(i32, i32), i32>, x: i32, z: i32) -> i32 {
    let key = (
        x.div_euclid(CHUNK_SIZE as i32),
        z.div_euclid(CHUNK_SIZE as i32),
    );
    tops.get(&key).copied().unwrap_or(world.min_y).min(world.max_y)
}

/// What one column scan changed.
struct ColumnScan {
    /// Cells newly raised (air to full skylight, water to its attenuated
    /// depth level).
    lit: Vec<IVec3>,
    /// Cells whose skylight was cleared, with the level they lost.
    darkened: Vec<(IVec3, u8)>,
}

/// Recomputes direct sky exposure for the column `(x, z)`.
///
/// Air above the first light-blocking cell becomes `15`; water transmits the
/// running sky level with `-light_opacity` per cell (so the first water cell
/// under open sky stores `13`, the next `11`, ... until the column goes dark);
/// the remainder keeps whatever the BFS gave it, except a stale `15` (the
/// column just lost its path to the sky) which is cleared and reported so the
/// darkness pass can drain what it used to light.
///
/// The walk is chunk-wise (topmost chunk first): one world-map lookup per
/// chunk-column, then direct array access per cell. Walking cell-by-cell
/// through `world.get_cell` costs ~3 hash lookups per cell and dominated the
/// cost of every streamed chunk insertion.
fn scan_column(
    world: &mut VoxelWorld,
    x: i32,
    z: i32,
    top: i32,
    touched: &mut Touched,
) -> ColumnScan {
    let mut scan = ColumnScan { lit: Vec::new(), darkened: Vec::new() };
    if top <= world.min_y {
        return scan;
    }
    let cs = CHUNK_SIZE as i32;
    let (cx, cz) = (x.div_euclid(cs), z.div_euclid(cs));
    let local_xz = IVec3::new(x.rem_euclid(cs), 0, z.rem_euclid(cs));
    // Running skylight level while descending: `15` under open sky, attenuated
    // by `light_opacity` per water cell, `0` below the first opaque solid.
    let mut level: u8 = MAX_LIGHT;
    for cy in ((world.min_y).div_euclid(cs)..=(top - 1).div_euclid(cs)).rev() {
        let ccoord = IVec3::new(cx, cy, cz);
        let y_lo = world.min_y.max(cy * cs);
        let y_hi = top.min((cy + 1) * cs);
        let Some(chunk) = world.chunk_mut(ccoord) else { continue };
        let mut changed = false;
        for y in (y_lo..y_hi).rev() {
            let local = local_xz + IVec3::Y * y.rem_euclid(cs);
            let pos = IVec3::new(x, y, z);
            let old = chunk.get_light(local).skylight();
            let id = chunk.get(local).block_id;
            let opacity = blocks::light_opacity(id);
            if opacity >= MAX_LIGHT {
                // Opaque solid: caps the column and stores nothing.
                if old != 0 {
                    chunk.set_skylight(local, 0);
                    changed = true;
                    scan.darkened.push((pos, old));
                }
                level = 0;
            } else if blocks::is_fluid(id) {
                // Water transmits skylight, dimming as it carries it down.
                level = level.saturating_sub(opacity);
                if old != level {
                    chunk.set_skylight(local, level);
                    changed = true;
                    if level > 0 {
                        scan.lit.push(pos);
                    } else if old > 0 {
                        scan.darkened.push((pos, old));
                    }
                }
            } else if level == MAX_LIGHT {
                if old != MAX_LIGHT {
                    chunk.set_skylight(local, MAX_LIGHT);
                    changed = true;
                    scan.lit.push(pos);
                }
            } else if old == MAX_LIGHT {
                chunk.set_skylight(local, 0);
                changed = true;
                scan.darkened.push((pos, old));
            }
        }
        if changed {
            touched.insert(ccoord);
        }
    }
    scan
}

#[inline]
fn split_coord(pos: IVec3) -> (IVec3, IVec3) {
    let cs = CHUNK_SIZE as i32;
    (
        IVec3::new(pos.x.div_euclid(cs), pos.y.div_euclid(cs), pos.z.div_euclid(cs)),
        IVec3::new(pos.x.rem_euclid(cs), pos.y.rem_euclid(cs), pos.z.rem_euclid(cs)),
    )
}

/// Keeps the spec's seeding rule: a lit cell only needs to enter the BFS if at
/// least one cardinal neighbor is loaded, light-passable, and dark enough to
/// brighten from it.
fn needs_spread(world: &VoxelWorld, pos: IVec3, ch: Channel, val: u8) -> bool {
    if val <= 1 {
        return false;
    }
    match ch {
        Channel::Blocklight => true,
        Channel::Skylight => {
            let dirs: &[IVec3] = if val == MAX_LIGHT { &HORIZONTAL } else { &NEIGHBORS };
            for &d in dirs {
                let npos = pos + d;
                let (ncoord, nlocal) = split_coord(npos);
                let Some(nchunk) = world.chunk(ncoord) else { continue };
                let id = nchunk.get(nlocal).block_id;
                if !blocks::light_passable(id) {
                    continue;
                }
                let next = val.saturating_sub(blocks::light_step_cost(id));
                if next > 0 && nchunk.get_light(nlocal).skylight() < next {
                    return true;
                }
            }
            false
        }
    }
}

// -- Flood fills ------------------------------------------------------------

/// Additive 6-way BFS. Each `(pos, level)` seed already stores `level`; light
/// flows into light-passable cells (air and fluids) holding less, dropping by
/// the target cell's step cost each move (1 through air, 2 through water).
/// Because light only ever rises, seeds may arrive in any order and a plain
/// FIFO queue suffices.
fn flood(world: &mut VoxelWorld, ch: Channel, queue: &mut VecDeque<(IVec3, u8)>, touched: &mut Touched) {
    while let Some((pos, level)) = queue.pop_front() {
        if level <= 1 {
            continue;
        }
        for d in NEIGHBORS {
            let npos = pos + d;
            let (ncoord, nlocal) = split_coord(npos);
            let Some(nchunk) = world.chunk_mut(ncoord) else { continue };
            let id = nchunk.get(nlocal).block_id;
            if !blocks::light_passable(id) {
                continue;
            }
            let next = level.saturating_sub(blocks::light_step_cost(id));
            if next == 0 {
                continue;
            }
            let cur = match ch {
                Channel::Skylight => nchunk.get_light(nlocal).skylight(),
                Channel::Blocklight => nchunk.get_light(nlocal).blocklight(),
            };
            if cur >= next {
                continue;
            }
            let changed = match ch {
                Channel::Skylight => nchunk.set_skylight(nlocal, next),
                Channel::Blocklight => nchunk.set_blocklight(nlocal, next),
            };
            if changed {
                touched.insert(ncoord);
            }
            queue.push_back((npos, next));
        }
    }
}

/// Drains light that can no longer be reached.
///
/// Each `(pos, old_level)` seed is a cell whose light was just zeroed. A
/// passable neighbor holding *less than the seed minus its step cost* could
/// only have been lit through it, so it is zeroed and queued in turn; a
/// neighbor holding at least as much as the seed could have supplied has its
/// own support and is returned as a re-lit seed. (Draining is deliberately
/// conservative — anything over-drained flows back in from the boundary.)
///
/// Returns the surviving boundary (positions, current values are re-read by the
/// caller so stale entries are harmless).
fn darken(
    world: &mut VoxelWorld,
    ch: Channel,
    queue: &mut VecDeque<(IVec3, u8)>,
    touched: &mut Touched,
) -> Vec<IVec3> {
    let mut boundary = Vec::new();
    while let Some((pos, level)) = queue.pop_front() {
        for d in NEIGHBORS {
            let npos = pos + d;
            let Some(cell) = world.get_cell(npos) else { continue };
            if !blocks::light_passable(cell.block_id) {
                continue;
            }
            let neighbor = level_of(world, npos, ch);
            if neighbor == 0 {
                continue;
            }
            // `npos` could have been lit through `pos` iff its value is at
            // most `level - cost(npos)`; anything higher has other support.
            if neighbor.saturating_add(blocks::light_step_cost(cell.block_id)) <= level {
                set_level_of(world, npos, ch, 0, touched);
                queue.push_back((npos, neighbor));
            } else {
                boundary.push(npos);
            }
        }
    }
    boundary
}

/// Pushes every position in `positions` that still holds light, with its
/// current value (boundary seeds captured before the darkness pass may still
/// have been drained afterwards).
fn push_current(world: &VoxelWorld, ch: Channel, positions: &[IVec3], queue: &mut VecDeque<(IVec3, u8)>) {
    for &pos in positions {
        let val = level_of(world, pos, ch);
        if val > 0 {
            queue.push_back((pos, val));
        }
    }
}

fn push_lit(world: &VoxelWorld, ch: Channel, positions: &[IVec3], queue: &mut VecDeque<(IVec3, u8)>) {
    for &pos in positions {
        let val = level_of(world, pos, ch);
        if needs_spread(world, pos, ch, val) {
            queue.push_back((pos, val));
        }
    }
}

/// Seeds from every emissive block in `coords`, stamping the emitter's own
/// blocklight nibble on the way (solid cells keep their emission so removal can
/// undo it).
fn emission_seeds(world: &mut VoxelWorld, coords: &[IVec3], touched: &mut Touched) -> VecDeque<(IVec3, u8)> {
    let mut queue = VecDeque::new();
    for &coord in coords {
        let Some(chunk) = world.chunk(coord) else { continue };
        let origin = coord * CHUNK_SIZE as i32;
        for lz in 0..CHUNK_SIZE as i32 {
            for ly in 0..CHUNK_SIZE as i32 {
                for lx in 0..CHUNK_SIZE as i32 {
                    let emission = light_emission(chunk.get(IVec3::new(lx, ly, lz)).block_id);
                    if emission > 0 {
                        queue.push_back((origin + IVec3::new(lx, ly, lz), emission));
                    }
                }
            }
        }
    }
    for &(pos, emission) in queue.iter() {
        if world.set_blocklight(pos, emission) {
            touch(touched, pos);
        }
    }
    queue
}

/// Seeds around the 6 face-adjacent neighbor planes of `coord` so light already
/// present in loaded neighbors flows into freshly inserted cells. Uses one
/// chunk lookup per face (6 lookups instead of 13k) and only seeds cells that
/// can actually brighten their immediate neighbor inside `coord`.
fn shell_seeds(world: &VoxelWorld, coord: IVec3, ch: Channel, queue: &mut VecDeque<(IVec3, u8)>) {
    let Some(center) = world.chunk(coord) else { return };
    let cs = CHUNK_SIZE as i32;
    let origin = coord * cs;
    let last = cs - 1;

    // 6 face-adjacent neighbors: (delta, fixed_axis, neighbor_coord_on_axis, center_coord_on_axis)
    let faces = [
        (IVec3::X, 0usize, 0i32, last),
        (IVec3::NEG_X, 0usize, last, 0i32),
        (IVec3::Y, 1usize, 0i32, last),
        (IVec3::NEG_Y, 1usize, last, 0i32),
        (IVec3::Z, 2usize, 0i32, last),
        (IVec3::NEG_Z, 2usize, last, 0i32),
    ];

    for (delta, axis, n_fixed, c_fixed) in faces {
        let ncoord = coord + delta;
        let Some(nchunk) = world.chunk(ncoord) else { continue };
        let norigin = ncoord * cs;
        for u in 0..cs {
            for v in 0..cs {
                let (nlocal, clocal) = match axis {
                    0 => (IVec3::new(n_fixed, u, v), IVec3::new(c_fixed, u, v)),
                    1 => (IVec3::new(u, n_fixed, v), IVec3::new(u, c_fixed, v)),
                    _ => (IVec3::new(u, v, n_fixed), IVec3::new(u, v, c_fixed)),
                };
                let nval = match ch {
                    Channel::Skylight => nchunk.get_light(nlocal).skylight(),
                    Channel::Blocklight => nchunk.get_light(nlocal).blocklight(),
                };
                if nval <= 1 {
                    continue;
                }
                let cid = center.get(clocal).block_id;
                if !blocks::light_passable(cid) {
                    continue;
                }
                let next = nval.saturating_sub(blocks::light_step_cost(cid));
                if next == 0 {
                    continue;
                }
                let cval = match ch {
                    Channel::Skylight => center.get_light(clocal).skylight(),
                    Channel::Blocklight => center.get_light(clocal).blocklight(),
                };
                if cval < next {
                    let _ = origin;
                    queue.push_back((norigin + nlocal, nval));
                }
            }
        }
    }
}

/// Turns collected touches into the caller's dirty list.
fn finish(world: &VoxelWorld, touched: Touched) -> Vec<IVec3> {
    touched.into_iter().filter(|&c| world.is_loaded(c)).collect()
}

// -- Public entry points ----------------------------------------------------

/// Recomputes both channels from scratch over every loaded chunk.
pub fn relight_all(world: &mut VoxelWorld) -> Vec<IVec3> {
    let coords = world.chunk_coords();
    let mut touched: Touched = HashSet::new();
    for &coord in &coords {
        if let Some(chunk) = world.chunk_mut(coord) {
            chunk.zero_light();
        }
    }

    let tops = sky_tops(world);
    let mut sky_lit: Vec<IVec3> = Vec::new();
    for &coord in &coords {
        let origin = coord * CHUNK_SIZE as i32;
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let (x, z) = (origin.x + lx, origin.z + lz);
                sky_lit.extend(scan_column(world, x, z, column_top(world, &tops, x, z), &mut touched).lit);
            }
        }
    }

    let mut sky_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_lit(world, Channel::Skylight, &sky_lit, &mut sky_queue);
    let mut block_queue = emission_seeds(world, &coords, &mut touched);

    flood(world, Channel::Skylight, &mut sky_queue, &mut touched);
    flood(world, Channel::Blocklight, &mut block_queue, &mut touched);
    finish(world, touched)
}

/// Lights one freshly inserted chunk (terrain streaming) and repairs the light
/// of already-loaded neighbors around it.
pub fn relight_chunk(world: &mut VoxelWorld, coord: IVec3) -> Vec<IVec3> {
    let mut touched: Touched = HashSet::new();
    // A freshly inserted chunk is dark; start from a known-zero field so stale
    // light from a replaced chunk cannot survive.
    world
        .chunk_mut(coord)
        .expect("relight_chunk requires a loaded chunk")
        .zero_light();

    // Highest loaded y+1 in this single chunk column (no full-world HashMap).
    let cs = CHUNK_SIZE as i32;
    let col_top = world
        .chunk_coords()
        .into_iter()
        .filter(|c| c.x == coord.x && c.z == coord.z)
        .map(|c| ((c.y + 1) * cs).min(world.max_y))
        .max()
        .unwrap_or(world.min_y)
        .min(world.max_y);
    let origin = coord * cs;
    let mut sky_lit: Vec<IVec3> = Vec::new();
    for lz in 0..cs {
        for lx in 0..cs {
            let (x, z) = (origin.x + lx, origin.z + lz);
            sky_lit.extend(scan_column(world, x, z, col_top, &mut touched).lit);
        }
    }

    let mut sky_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_lit(world, Channel::Skylight, &sky_lit, &mut sky_queue);
    shell_seeds(world, coord, Channel::Skylight, &mut sky_queue);

    let mut block_queue = emission_seeds(world, &[coord], &mut touched);
    shell_seeds(world, coord, Channel::Blocklight, &mut block_queue);

    flood(world, Channel::Skylight, &mut sky_queue, &mut touched);
    flood(world, Channel::Blocklight, &mut block_queue, &mut touched);
    finish(world, touched)
}

/// Incremental update after `place_block` wrote `block_id` over the volume at
/// `anchor`. The cells' stored light is still the pre-placement value, so it
/// doubles as the darkness seed.
pub fn on_place(
    world: &mut VoxelWorld,
    anchor: IVec3,
    size: BlockSize,
    block_id: u16,
    touched: &mut Touched,
) {
    let emission = light_emission(block_id);
    let mut sky_dark: VecDeque<(IVec3, u8)> = VecDeque::new();
    let mut block_dark: VecDeque<(IVec3, u8)> = VecDeque::new();

    for pos in VoxelWorld::block_cells(anchor, size) {
        let old = world.get_light(pos).unwrap_or(LightLevel::ZERO);
        // Solid cells hold nothing but their own emission.
        if world.set_light(pos, LightLevel::ZERO.with_blocklight(emission)) {
            touch(touched, pos);
        }
        if old.skylight() > 0 {
            sky_dark.push_back((pos, old.skylight()));
        }
        if old.blocklight() > 0 {
            block_dark.push_back((pos, old.blocklight()));
        }
    }

    // The new volume may have cut the sky off from the columns underneath it.
    let tops = sky_tops(world);
    let mut sky_lit: Vec<IVec3> = Vec::new();
    for pos in footprint(anchor, size) {
        let scan = scan_column(world, pos.x, pos.z, column_top(world, &tops, pos.x, pos.z), touched);
        sky_dark.extend(scan.darkened);
        sky_lit.extend(scan.lit);
    }

    let sky_boundary = darken(world, Channel::Skylight, &mut sky_dark, touched);
    let block_boundary = darken(world, Channel::Blocklight, &mut block_dark, touched);

    let mut sky_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_current(world, Channel::Skylight, &sky_boundary, &mut sky_queue);
    push_lit(world, Channel::Skylight, &sky_lit, &mut sky_queue);
    flood(world, Channel::Skylight, &mut sky_queue, touched);

    let mut block_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_current(world, Channel::Blocklight, &block_boundary, &mut block_queue);
    if emission > 0 {
        for pos in VoxelWorld::block_cells(anchor, size) {
            block_queue.push_back((pos, emission));
        }
    }
    flood(world, Channel::Blocklight, &mut block_queue, touched);
}

/// Incremental update after `remove_block_at` cleared the volume at `anchor`.
pub fn on_remove(
    world: &mut VoxelWorld,
    anchor: IVec3,
    size: BlockSize,
    removed_id: u16,
    touched: &mut Touched,
) {
    let cells: Vec<IVec3> = VoxelWorld::block_cells(anchor, size).collect();
    let emission = light_emission(removed_id);

    let mut block_dark: VecDeque<(IVec3, u8)> = VecDeque::new();
    for &pos in &cells {
        let old = world.get_light(pos).unwrap_or(LightLevel::ZERO);
        if world.set_light(pos, LightLevel::ZERO) {
            touch(touched, pos);
        }
        // Breaking an emitter drains the pool of light it was feeding.
        if emission > 0 && old.blocklight() > 0 {
            block_dark.push_back((pos, old.blocklight()));
        }
    }

    let tops = sky_tops(world);
    let mut sky_lit: Vec<IVec3> = Vec::new();
    let mut sky_dark: VecDeque<(IVec3, u8)> = VecDeque::new();
    for pos in footprint(anchor, size) {
        let scan = scan_column(world, pos.x, pos.z, column_top(world, &tops, pos.x, pos.z), touched);
        sky_dark.extend(scan.darkened);
        sky_lit.extend(scan.lit);
    }

    // Everything bordering the cleared box (solid or air) can pour light in.
    // Positions only: the darkness pass may still drain them, so the flood
    // re-reads their values afterwards.
    let mut sky_seeds: Vec<IVec3> = Vec::new();
    let mut block_seeds: Vec<IVec3> = Vec::new();
    for &pos in &cells {
        for d in NEIGHBORS {
            let npos = pos + d;
            if cells.contains(&npos) || !world.is_loaded(VoxelWorld::chunk_coord(npos)) {
                continue;
            }
            if world.skylight_at(npos) > 0 {
                sky_seeds.push(npos);
            }
            if world.blocklight_at(npos) > 0 {
                block_seeds.push(npos);
            }
        }
    }
    sky_seeds.extend(sky_lit);

    darken(world, Channel::Skylight, &mut sky_dark, touched);
    let block_boundary = darken(world, Channel::Blocklight, &mut block_dark, touched);

    let mut sky_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_current(world, Channel::Skylight, &sky_seeds, &mut sky_queue);
    let mut block_queue: VecDeque<(IVec3, u8)> = VecDeque::new();
    push_current(world, Channel::Blocklight, &block_seeds, &mut block_queue);
    push_current(world, Channel::Blocklight, &block_boundary, &mut block_queue);

    flood(world, Channel::Skylight, &mut sky_queue, touched);
    flood(world, Channel::Blocklight, &mut block_queue, touched);
}

/// The `(x, z)` columns a block volume occupies, deduplicated.
fn footprint(anchor: IVec3, size: BlockSize) -> Vec<IVec3> {
    let s = size.extent();
    let mut out = Vec::with_capacity((s * s) as usize);
    for dz in 0..s {
        for dx in 0..s {
            let p = IVec3::new(anchor.x + dx, 0, anchor.z + dz);
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chunk, GLOWSTONE, LANTERN};
    use crate::types::{CellData, CHUNK_SIZE};

    const STONE: u16 = 1;

    /// World of `coords` with a solid stone floor filling `y = 0..=3`.
    fn floored(coords: &[IVec3]) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for &c in coords {
            world.ensure_chunk(c);
            world
                .chunk_mut(c)
                .unwrap()
                .fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 3, 31), CellData {
                    block_id: STONE,
                    size: 1,
                    anchor_offset: 0,
                });
        }
        world.relight_all();
        world
    }

    /// Every non-dark cell, for comparing incremental updates against a rebuild.
    fn snapshot(world: &VoxelWorld) -> Vec<(IVec3, LightLevel)> {
        let mut out = Vec::new();
        for coord in world.chunk_coords() {
            let chunk = world.chunk(coord).unwrap();
            let origin = coord * CHUNK_SIZE as i32;
            for z in 0..CHUNK_SIZE as i32 {
                for y in 0..CHUNK_SIZE as i32 {
                    for x in 0..CHUNK_SIZE as i32 {
                        let local = IVec3::new(x, y, z);
                        let level = chunk.get_light(local);
                        if !level.is_dark() {
                            out.push((origin + local, level));
                        }
                    }
                }
            }
        }
        out.sort_by_key(|(p, l)| (p.x, p.y, p.z, l.0));
        out
    }

    // -- Column skylight ------------------------------------------------------

    #[test]
    fn air_above_the_first_solid_is_full_skylight() {
        let world = floored(&[IVec3::ZERO]);
        for y in 4..32 {
            assert_eq!(world.skylight_at(IVec3::new(5, y, 5)), MAX_LIGHT, "y={y}");
        }
        // The floor itself and the cells under it stay dark: nothing can reach
        // them from the side.
        for y in 0..4 {
            assert_eq!(world.skylight_at(IVec3::new(5, y, 5)), 0, "y={y}");
        }
    }

    #[test]
    fn relight_is_idempotent() {
        let mut world = floored(&[IVec3::ZERO]);
        world.place_block(IVec3::new(10, 4, 10), LANTERN, BlockSize::S1).unwrap();
        let once = snapshot(&world);
        world.relight_all();
        assert_eq!(once, snapshot(&world), "relighting twice must not drift");
    }

    #[test]
    fn light_does_not_leak_through_unloaded_chunks() {
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        world.relight_all();
        // The neighbor chunk is not loaded, so nothing may be lit out there.
        assert_eq!(world.skylight_at(IVec3::new(40, 20, 40)), 0);
        assert_eq!(world.skylight_at(IVec3::new(5, 20, 5)), MAX_LIGHT);
    }

    #[test]
    fn a_chunk_arriving_late_gets_light_from_its_neighbors() {
        // Left chunk is loaded and lit; the right chunk arrives afterwards and
        // must receive (and send back) the light across the seam.
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        let stone = CellData { block_id: STONE, size: 1, anchor_offset: 0 };
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 3, 31), stone);
        // Shaft bored down through the floor right at the seam.
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .fill_box(IVec3::new(31, 2, 10), IVec3::new(31, 3, 10), CellData::AIR);
        world.relight_all();
        assert_eq!(world.skylight_at(IVec3::new(31, 2, 10)), MAX_LIGHT);

        // The neighbor is a solid wall with one tunnel bored at y = 2, so the
        // only light it can ever hold enters through the seam.
        let mut right = Chunk::new(IVec3::X);
        right.fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 31, 31), stone);
        right.fill_box(IVec3::new(0, 2, 9), IVec3::new(31, 2, 11), CellData::AIR);
        world.insert_chunk(right);

        assert!(world.skylight_at(IVec3::new(32, 2, 10)) > 0, "seam cell must be lit");
        assert!(
            world.skylight_at(IVec3::new(32, 2, 10))
                > world.skylight_at(IVec3::new(40, 2, 10)),
            "light must fall off along the tunnel"
        );
        assert_eq!(
            snapshot(&world),
            {
                world.relight_all();
                snapshot(&world)
            },
            "inserting a chunk must leave light exactly where a rebuild would"
        );
    }

    // -- Blocklight -----------------------------------------------------------

    #[test]
    fn lantern_lights_its_neighborhood_with_falloff() {
        let mut world = floored(&[IVec3::ZERO]);
        let pos = IVec3::new(16, 5, 16);
        world.place_block(pos, LANTERN, BlockSize::S1).unwrap();

        assert_eq!(world.blocklight_at(pos), light_emission(LANTERN));
        assert_eq!(world.blocklight_at(pos + IVec3::X), 13);
        assert_eq!(world.blocklight_at(pos + IVec3::X * 2), 12);
        // Emission 14 reaches 14 cells away, and no further.
        assert_eq!(world.blocklight_at(pos + IVec3::X * 14), 0);
        // Skylight is untouched by an emitter.
        assert_eq!(world.skylight_at(pos + IVec3::X), MAX_LIGHT);
    }

    #[test]
    fn glowstone_is_brighter_than_a_lantern() {
        let mut world = floored(&[IVec3::ZERO]);
        world.place_block(IVec3::new(16, 5, 16), GLOWSTONE, BlockSize::S1).unwrap();
        assert_eq!(world.blocklight_at(IVec3::new(16, 5, 16)), MAX_LIGHT);
        assert_eq!(world.blocklight_at(IVec3::new(16, 5, 10)), 9);
    }

    #[test]
    fn solid_cells_only_keep_their_own_emission() {
        let mut world = floored(&[IVec3::ZERO]);
        world.place_block(IVec3::new(16, 4, 16), LANTERN, BlockSize::S1).unwrap();
        // The floor cell directly under the lantern stores no light of its own.
        assert!(world.get_light(IVec3::new(16, 3, 16)).unwrap().is_dark());
        // The lantern keeps exactly its emission, and nothing else.
        assert_eq!(
            world.get_light(IVec3::new(16, 4, 16)),
            Some(LightLevel::ZERO.with_blocklight(light_emission(LANTERN)))
        );
    }

    /// Stone shell around the box `[min, max]` (walls, roof, and floor plane),
    /// leaving the inside as air. Returns the interior cell at the center.
    fn sealed_box(world: &mut VoxelWorld, min: IVec3, max: IVec3) -> IVec3 {
        for y in min.y..=max.y {
            for x in min.x..=max.x {
                for z in min.z..=max.z {
                    let shell = x == min.x
                        || x == max.x
                        || z == min.z
                        || z == max.z
                        || y == max.y;
                    if shell {
                        world.place_block(IVec3::new(x, y, z), STONE, BlockSize::S1).unwrap();
                    }
                }
            }
        }
        IVec3::new((min.x + max.x) / 2, min.y + 1, (min.z + max.z) / 2)
    }

    // -- Water attenuation ------------------------------------------------------

    /// A `w × w` water pool, `depth` cells deep, sitting on the floor with its
    /// surface at `surface_y`, min corner at `(x0, z0)`. Wide enough that the
    /// interior columns see no lateral open-sky air at depth.
    fn pool(world: &mut VoxelWorld, x0: i32, z0: i32, surface_y: i32, w: i32, depth: i32) {
        for x in x0..x0 + w {
            for z in z0..z0 + w {
                for y in surface_y - depth..surface_y {
                    world.place_block(IVec3::new(x, y, z), blocks::WATER, BlockSize::S1).unwrap();
                }
            }
        }
    }

    #[test]
    fn skylight_attenuates_two_per_water_cell() {
        let mut world = floored(&[IVec3::ZERO]);
        // A 12x12 pool, 6 cells deep (y = 4..10), surface at y = 9. Wide
        // enough that in the center column the vertical sun path always beats
        // the lateral path sneaking in through the pool's air-lit rim.
        pool(&mut world, 10, 10, 10, 12, 6);
        // Air above the surface stays full sky.
        assert_eq!(world.skylight_at(IVec3::new(16, 10, 16)), MAX_LIGHT);
        // Center column: each cell of depth costs 2 — 13 at the surface
        // (y = 9), then 11, 9, 7, 5, 3 down to the floor.
        for (i, y) in (4..10).rev().enumerate() {
            assert_eq!(
                world.skylight_at(IVec3::new(16, y, 16)),
                13 - 2 * i as u8,
                "water cell y={y} (depth {} from the surface)",
                i + 1
            );
        }
        // The floor under the pool stays dark: nothing reaches it.
        assert_eq!(world.skylight_at(IVec3::new(16, 3, 16)), 0);
    }

    #[test]
    fn deep_water_goes_dark_and_shallows_stay_bright() {
        let mut world = floored(&[IVec3::ZERO]);
        // A 16x16 pool, 10 cells deep: 13, 11, ..., 1, then dark.
        pool(&mut world, 8, 8, 14, 16, 10);
        assert_eq!(world.skylight_at(IVec3::new(16, 13, 16)), 13, "shallowest is brightest");
        assert_eq!(world.skylight_at(IVec3::new(16, 7, 16)), 1, "last lit depth");
        assert_eq!(world.skylight_at(IVec3::new(16, 6, 16)), 0, "deep water goes dark");
        assert_eq!(world.skylight_at(IVec3::new(16, 4, 16)), 0, "the bottom stays dark");
    }

    #[test]
    fn removing_water_restores_full_skylight_below() {
        let mut world = floored(&[IVec3::ZERO]);
        pool(&mut world, 16, 16, 8, 6, 4);
        assert!(world.skylight_at(IVec3::new(19, 7, 19)) < MAX_LIGHT, "water dims");
        // Break the interior surface cell: the freed cell is open sky again.
        world.remove_block_at(IVec3::new(19, 7, 19)).unwrap();
        assert_eq!(world.skylight_at(IVec3::new(19, 7, 19)), MAX_LIGHT);
        assert_eq!(
            snapshot(&world),
            {
                world.relight_all();
                snapshot(&world)
            },
            "breaking water must match a full relight"
        );
    }

    // -- Incremental placement ------------------------------------------------

    #[test]
    fn placing_a_block_caps_the_shaft_below_it() {
        let mut world = floored(&[IVec3::ZERO]);
        let inside = sealed_box(&mut world, IVec3::new(10, 4, 10), IVec3::new(16, 8, 16));
        let hole = IVec3::new(13, 8, 13);
        world.remove_block_at(hole).unwrap();
        assert!(world.skylight_at(inside) > 0, "the open roof hole lights the room");

        world.place_block(hole, STONE, BlockSize::S1).unwrap();
        assert_eq!(world.skylight_at(hole), 0, "a solid cell stores nothing");
        assert_eq!(
            world.skylight_at(inside),
            0,
            "capping the hole must drain everything it was lighting"
        );
    }

    #[test]
    fn placing_a_block_shadows_the_ground_behind_a_wall() {
        let mut world = floored(&[IVec3::ZERO]);
        // A one-block-high covered porch: light enters from the +X side.
        for z in 8..12 {
            world.place_block(IVec3::new(8, 4, z), STONE, BlockSize::S1).unwrap();
        }
        let deep = IVec3::new(4, 4, 10);
        let open = IVec3::new(7, 4, 10);
        assert_eq!(world.skylight_at(open), MAX_LIGHT);
        world.place_block(IVec3::new(4, 5, 10), STONE, BlockSize::S1).unwrap();
        assert!(
            world.skylight_at(deep) < MAX_LIGHT,
            "roof must shadow the cell under it"
        );
    }

    #[test]
    fn placing_an_emitter_lights_the_neighborhood() {
        let mut world = floored(&[IVec3::ZERO]);
        let dirty = world
            .place_block(IVec3::new(16, 4, 16), LANTERN, BlockSize::S1)
            .unwrap();
        assert!(dirty.contains(&IVec3::ZERO), "lit chunk must remesh: {dirty:?}");
        assert_eq!(world.blocklight_at(IVec3::new(16, 5, 16)), 13);
    }

    #[test]
    fn s4_placement_occludes_its_whole_footprint() {
        let mut world = floored(&[IVec3::ZERO]);
        world.place_block(IVec3::new(10, 4, 10), STONE, BlockSize::S4).unwrap();
        // Every column under the 4x4 footprint is capped.
        for dz in 0..4 {
            for dx in 0..4 {
                let p = IVec3::new(10 + dx, 3, 10 + dz);
                assert_eq!(world.skylight_at(p), 0, "cell {p} under the block");
            }
        }
        // And the cells beside it are untouched.
        assert_eq!(world.skylight_at(IVec3::new(14, 4, 10)), MAX_LIGHT);
    }

    // -- Incremental removal --------------------------------------------------

    #[test]
    fn breaking_a_ceiling_block_drops_light_through() {
        let mut world = floored(&[IVec3::ZERO]);
        let inside = sealed_box(&mut world, IVec3::new(10, 4, 10), IVec3::new(16, 8, 16));
        assert_eq!(world.skylight_at(inside), 0, "sealed box stays dark");

        let hole = IVec3::new(13, 8, 13);
        world.remove_block_at(hole).unwrap();
        assert_eq!(world.skylight_at(hole), MAX_LIGHT, "the hole is open sky");
        assert_eq!(
            world.skylight_at(inside),
            MAX_LIGHT,
            "the whole column under the hole is unobstructed sky"
        );
        let corner = IVec3::new(11, 5, 11);
        let spread = world.skylight_at(corner);
        assert!(
            spread > 0 && spread < MAX_LIGHT,
            "light must seep sideways out of the shaft, got {spread}"
        );
    }

    #[test]
    fn breaking_a_lantern_drains_its_light() {
        let mut world = floored(&[IVec3::ZERO]);
        let pos = IVec3::new(16, 5, 16);
        world.place_block(pos, LANTERN, BlockSize::S1).unwrap();
        assert_eq!(world.blocklight_at(pos + IVec3::X), 13);
        let dirty = world.remove_block_at(pos).unwrap();
        assert!(dirty.2.contains(&IVec3::ZERO), "darkened chunk must remesh");
        assert_eq!(world.blocklight_at(pos), 0, "nothing else emits");
        assert_eq!(world.blocklight_at(pos + IVec3::X * 5), 0);
        // The freed cell is open sky now, so it gains skylight while losing the
        // warm channel — exactly what breaking a torch should look like.
        assert_eq!(world.skylight_at(pos), MAX_LIGHT);
    }

    #[test]
    fn removal_relights_a_sealed_room_through_its_door() {
        let mut world = floored(&[IVec3::ZERO]);
        // Hollow 6x4x6 room of stone with a door on +X, then knock out the
        // interior so it is a real room.
        for y in 4..8 {
            for x in 10..16 {
                for z in 10..16 {
                    let edge = x == 10 || x == 15 || z == 10 || z == 15 || y == 7;
                    if edge {
                        world.place_block(IVec3::new(x, y, z), STONE, BlockSize::S1).unwrap();
                    }
                }
            }
        }
        let inside = IVec3::new(12, 5, 12);
        assert_eq!(world.skylight_at(inside), 0, "sealed room stays dark");
        // Open a doorway.
        world.remove_block_at(IVec3::new(15, 5, 12)).unwrap();
        assert!(
            world.skylight_at(inside) > 0,
            "doorway must light the room: {}",
            world.skylight_at(inside)
        );
    }

    // -- Equivalence: incremental must equal a full rebuild -------------------

    /// The whole point of the incremental passes: after any edit sequence, the
    /// stored light must match what a from-scratch relight would produce.
    #[test]
    fn incremental_light_matches_a_full_relight() {
        let mut world = floored(&[IVec3::ZERO]);
        let mut rng: u32 = 0x1234_5678;
        let mut next = move |mask: u32| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 16) % mask
        };

        for step in 0..40 {
            let x = 2 + next(28) as i32;
            let z = 2 + next(28) as i32;
            let y = 4 + next(12) as i32;
            let size = BlockSize::ALL[next(3) as usize];
            // Water included: placing/removing translucent fluid cells must
            // keep the incremental passes exactly equal to a from-scratch
            // relight, attenuation and all.
            let id = [STONE, LANTERN, GLOWSTONE, blocks::WATER][next(4) as usize];
            if next(3) == 0 {
                let _ = world.place_block(IVec3::new(x, y, z), id, size);
            } else {
                let _ = world.remove_block_at(IVec3::new(x, y, z));
            }
            let incremental = snapshot(&world);
            world.relight_all();
            let rebuilt = snapshot(&world);
            assert_eq!(
                incremental, rebuilt,
                "divergence after step {step} (x={x} y={y} z={z} size={size:?} id={id})"
            );
        }
    }

    #[test]
    fn dirty_lists_report_every_chunk_whose_light_changed() {
        let mut world = floored(&[IVec3::ZERO, IVec3::X]);
        // A lantern right against the seam lights both chunks.
        let dirty = world
            .place_block(IVec3::new(31, 5, 5), LANTERN, BlockSize::S1)
            .unwrap();
        assert!(dirty.contains(&IVec3::ZERO), "{dirty:?}");
        assert!(dirty.contains(&IVec3::X), "neighbor must re-mesh too: {dirty:?}");
        assert_eq!(world.blocklight_at(IVec3::new(33, 5, 5)), 12);
    }

    // -- Vertical chunk stacks (mountain streaming) --------------------------

    #[test]
    fn out_of_order_vertical_chunk_insertion_matches_relight_all() {
        // Terrain columns now span several vertical chunks, and streaming may
        // land them in any order (cy = 0, then cy = 2, then cy = 1). Skylight
        // must still converge to exactly what a from-scratch relight gives.
        let gen = crate::terrain::TerrainConfig { seed: 9, ..Default::default() }.generator();
        // Find a chunk column that actually holds a mountain (spans >= 3
        // vertical chunks) so the test exercises a real vertical stack.
        let column = (0..16)
            .flat_map(|x| (0..16).map(move |z| (x, z)))
            .find(|&(x, z)| gen.column_max_bound(x, z) >= 96)
            .expect("seed 9 must contain a mountain column near the origin");
        let column = IVec3::new(column.0, 0, column.1);
        let mut chunks = Vec::new();
        for cy in 0..=gen.y_chunk_max() {
            if let Some(cells) = gen.generate_chunk_cells(column + IVec3::new(0, cy, 0)) {
                chunks.push(Chunk::with_cells(column + IVec3::new(0, cy, 0), cells));
            }
        }
        assert!(chunks.len() >= 3, "mountain column must span several vertical chunks");

        // Insert in a scrambled vertical order: bottom, top, then the middle.
        let mut world = VoxelWorld::new();
        let mut order: Vec<usize> = vec![0, chunks.len() - 1];
        order.extend((1..chunks.len() - 1).rev());
        for i in order {
            world.insert_chunk(chunks[i].clone());
        }
        let incremental = snapshot(&world);
        world.relight_all();
        assert_eq!(
            incremental,
            snapshot(&world),
            "out-of-order vertical insertion must match a full relight"
        );
    }
}

