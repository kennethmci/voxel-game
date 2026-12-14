//! Chunk map with cross-chunk multi-size placement and removal.
//!
//! Because a 2x2x2 or 4x4x4 block placed near a chunk edge (e.g. `x = 30`)
//! spans into neighboring chunks, all mutation operations live on
//! [`VoxelWorld`] rather than on individual chunks.
//!
//! The chunk map is infinite horizontally but bounded vertically
//! (`min_y..max_y`, exclusive upper bound).

use std::collections::{HashMap, HashSet};

use glam::IVec3;

use crate::blocks;
use crate::chunk::{Chunk, LightLevel};
use crate::lighting;
use crate::types::{BlockSize, CellData, CHUNK_SIZE};

const AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceError {
    /// One or more target chunks are not loaded.
    ChunkNotLoaded,
    /// One or more target cells are neither air nor a replaceable fluid.
    Obstructed,
    /// One or more target cells are outside the world height bounds.
    OutOfBounds,
}

/// Infinite-horizontal chunk map with cross-chunk mutation rules.
pub struct VoxelWorld {
    chunks: HashMap<IVec3, Chunk>,
    /// Inclusive minimum world y.
    pub min_y: i32,
    /// Exclusive maximum world y.
    pub max_y: i32,
}

impl Default for VoxelWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelWorld {
    pub fn new() -> Self {
        Self { chunks: HashMap::new(), min_y: 0, max_y: 256 }
    }

    // -- Coordinate helpers -------------------------------------------------

    /// Chunk coordinate containing a global cell coordinate (floor division).
    #[inline]
    pub fn chunk_coord(global: IVec3) -> IVec3 {
        IVec3::new(
            global.x.div_euclid(CHUNK_SIZE as i32),
            global.y.div_euclid(CHUNK_SIZE as i32),
            global.z.div_euclid(CHUNK_SIZE as i32),
        )
    }

    /// Local (0..32) cell coordinate of a global cell coordinate.
    #[inline]
    pub fn local_coord(global: IVec3) -> IVec3 {
        IVec3::new(
            global.x.rem_euclid(CHUNK_SIZE as i32),
            global.y.rem_euclid(CHUNK_SIZE as i32),
            global.z.rem_euclid(CHUNK_SIZE as i32),
        )
    }

    /// All `S^3` global cell coordinates of the volume anchored at `anchor`.
    pub fn block_cells(anchor: IVec3, size: BlockSize) -> impl Iterator<Item = IVec3> {
        let s = size.extent();
        (0..s).flat_map(move |dx| {
            (0..s).flat_map(move |dy| {
                (0..s).map(move |dz| anchor + IVec3::new(dx, dy, dz))
            })
        })
    }

    // -- Chunk access -------------------------------------------------------

    #[inline]
    pub fn is_loaded(&self, coord: IVec3) -> bool {
        self.chunks.contains_key(&coord)
    }

    /// Coordinates of all chunks whose mesh needs rebuilding.
    pub fn dirty_chunk_coords(&self) -> Vec<IVec3> {
        self.chunks
            .iter()
            .filter(|(_, c)| c.dirty)
            .map(|(coord, _)| *coord)
            .collect()
    }

    /// Clears a chunk's dirty flag (called once its fresh mesh is applied).
    pub fn clear_dirty(&mut self, coord: IVec3) {
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.dirty = false;
        }
    }

    /// Creates an empty chunk if absent (used by terrain generation and tests).
    pub fn ensure_chunk(&mut self, coord: IVec3) -> &mut Chunk {
        self.chunks.entry(coord).or_insert_with(|| Chunk::new(coord))
    }

    /// Creates and initializes skylight on an empty chunk if absent, so sparse
    /// player-built structures light up with full sky illumination immediately.
    pub fn ensure_chunk_lit(&mut self, coord: IVec3) {
        if !self.is_loaded(coord) {
            self.insert_chunk(Chunk::new(coord));
        }
    }

    /// Inserts a pre-built chunk (e.g. from terrain generation), replacing any
    /// existing chunk and marking it dirty for remeshing. The chunk arrives
    /// dark, so its light is computed here before it can be meshed.
    pub fn insert_chunk(&mut self, chunk: Chunk) {
        let coord = chunk.coord;
        self.chunks.insert(coord, chunk);
        lighting::relight_chunk(self, coord);
    }

    /// Drops a chunk's raw 32³ memory (used by LOD unloading once a coarser
    /// representation is on screen). Returns the removed chunk, if any.
    pub fn remove_chunk(&mut self, coord: IVec3) -> Option<Chunk> {
        self.chunks.remove(&coord)
    }

    #[inline]
    pub fn chunk(&self, coord: IVec3) -> Option<&Chunk> {
        self.chunks.get(&coord)
    }

    #[inline]
    pub fn chunk_mut(&mut self, coord: IVec3) -> Option<&mut Chunk> {
        self.chunks.get_mut(&coord)
    }

    /// Cell at a global coordinate, or `None` if its chunk is unloaded.
    #[inline]
    pub fn get_cell(&self, global: IVec3) -> Option<CellData> {
        self.chunks
            .get(&Self::chunk_coord(global))
            .map(|c| c.get(Self::local_coord(global)))
    }

    /// Coordinates of every loaded chunk.
    pub fn chunk_coords(&self) -> Vec<IVec3> {
        self.chunks.keys().copied().collect()
    }

    /// `true` when the cell exists and is air. Unloaded reads as not-air so
    /// light propagation never floods into the void.
    #[inline]
    pub fn is_air_at(&self, global: IVec3) -> bool {
        self.get_cell(global).is_some_and(|c| c.is_air())
    }

    // -- Light access -------------------------------------------------------

    /// Packed dual-channel light at a global cell, or `None` when unloaded.
    #[inline]
    pub fn get_light(&self, global: IVec3) -> Option<LightLevel> {
        self.chunks
            .get(&Self::chunk_coord(global))
            .map(|c| c.get_light(Self::local_coord(global)))
    }

    /// Skylight nibble at a global cell (`0` when unloaded).
    #[inline]
    pub fn skylight_at(&self, global: IVec3) -> u8 {
        self.chunks
            .get(&Self::chunk_coord(global))
            .map_or(0, |c| c.skylight_of(Self::local_coord(global)))
    }

    /// Blocklight nibble at a global cell (`0` when unloaded).
    #[inline]
    pub fn blocklight_at(&self, global: IVec3) -> u8 {
        self.chunks
            .get(&Self::chunk_coord(global))
            .map_or(0, |c| c.blocklight_of(Self::local_coord(global)))
    }

    /// Writes packed light, marking the chunk dirty when it changed.
    #[inline]
    pub fn set_light(&mut self, global: IVec3, level: LightLevel) -> bool {
        match self.chunks.get_mut(&Self::chunk_coord(global)) {
            Some(c) => c.set_light(Self::local_coord(global), level),
            None => false,
        }
    }

    /// Writes the skylight nibble only.
    #[inline]
    pub fn set_skylight(&mut self, global: IVec3, val: u8) -> bool {
        match self.chunks.get_mut(&Self::chunk_coord(global)) {
            Some(c) => c.set_skylight(Self::local_coord(global), val),
            None => false,
        }
    }

    /// Writes the blocklight nibble only.
    #[inline]
    pub fn set_blocklight(&mut self, global: IVec3, val: u8) -> bool {
        match self.chunks.get_mut(&Self::chunk_coord(global)) {
            Some(c) => c.set_blocklight(Self::local_coord(global), val),
            None => false,
        }
    }

    /// Recomputes both light channels over every loaded chunk from scratch.
    /// Returns the chunks whose light changed (all of them, in practice) and
    /// marks them dirty, so callers that wrote cells directly still remesh.
    pub fn relight_all(&mut self) -> Vec<IVec3> {
        let changed = lighting::relight_all(self);
        self.mark_dirty(&changed);
        changed
    }

    /// Relights one chunk plus whatever light flows across its borders.
    pub fn relight_chunk(&mut self, coord: IVec3) -> Vec<IVec3> {
        let changed = lighting::relight_chunk(self, coord);
        self.mark_dirty(&changed);
        changed
    }

    /// Flags every listed chunk for remeshing.
    pub fn mark_dirty(&mut self, coords: &[IVec3]) {
        for &coord in coords {
            if let Some(chunk) = self.chunks.get_mut(&coord) {
                chunk.dirty = true;
            }
        }
    }

    // -- Mutation -----------------------------------------------------------

    /// `true` iff every cell of the `size` volume at `anchor` is air or a
    /// replaceable fluid (water), its chunks are loaded, and it lies within
    /// the world height bounds.
    pub fn can_place_block(&self, anchor: IVec3, size: BlockSize) -> bool {
        for pos in Self::block_cells(anchor, size) {
            if pos.y < self.min_y || pos.y >= self.max_y {
                return false;
            }
            let Some(chunk) = self.chunks.get(&Self::chunk_coord(pos)) else {
                return false;
            };
            let id = chunk.get(Self::local_coord(pos)).block_id;
            if !blocks::is_air(id) && !blocks::is_fluid(id) {
                return false;
            }
        }
        true
    }

    /// Writes `CellData` into all `S^3` cells with their packed
    /// `anchor_offset`, marking every touched chunk (plus loaded chunks
    /// sharing a face with a boundary cell) dirty. Returns the deduplicated
    /// dirty chunk coordinates. Atomic: on error nothing is written.
    ///
    /// The new volume also occludes and (when emissive) emits light, so the
    /// incremental lighting pass runs before the dirty list is returned.
    pub fn place_block(
        &mut self,
        anchor: IVec3,
        block_id: u16,
        size: BlockSize,
    ) -> Result<Vec<IVec3>, PlaceError> {
        debug_assert_ne!(block_id, 0, "block_id 0 is air");
        let extent = size.extent();

        // Validate first so placement is all-or-nothing. Error precedence:
        // bounds, then unloaded chunks, then obstruction.
        for pos in Self::block_cells(anchor, size) {
            if pos.y < self.min_y || pos.y >= self.max_y {
                return Err(PlaceError::OutOfBounds);
            }
        }
        for pos in Self::block_cells(anchor, size) {
            if !self.chunks.contains_key(&Self::chunk_coord(pos)) {
                return Err(PlaceError::ChunkNotLoaded);
            }
        }
        for pos in Self::block_cells(anchor, size) {
            let id = self.get_cell(pos).unwrap().block_id;
            // Fluids (water) are displaced by placement, so building or
            // filling underwater works like air.
            if !blocks::is_air(id) && !blocks::is_fluid(id) {
                return Err(PlaceError::Obstructed);
            }
        }

        let mut dirty = Vec::new();
        for dx in 0..extent {
            for dy in 0..extent {
                for dz in 0..extent {
                    let pos = anchor + IVec3::new(dx, dy, dz);
                    let data = CellData {
                        block_id,
                        size: extent as u8,
                        anchor_offset: CellData::pack_offset(dx as u8, dy as u8, dz as u8)
                            | CellData::FLAG_PLAYER_PLACED,
                    };
                    let chunk = self
                        .chunks
                        .get_mut(&Self::chunk_coord(pos))
                        .expect("chunk validated above");
                    chunk.set(Self::local_coord(pos), data);
                    self.mark_cell_dirty(pos, &mut dirty);
                }
            }
        }

        let mut touched: HashSet<IVec3> = HashSet::new();
        lighting::on_place(self, anchor, size, block_id, &mut touched);
        for coord in touched {
            self.touch_chunk(coord, &mut dirty);
        }
        Ok(dirty)
    }

    /// Ensures every chunk overlapped by `[anchor, anchor + size)` (plus the
    /// `+Y` neighbor chunk when the top cell sits on `ly == CHUNK_SIZE - 1`)
    /// exists and is sky-lit, then calls [`Self::place_block`]. Used by
    /// sparse player building on top of GPU-driven terrain.
    pub fn place_block_sparse(
        &mut self,
        anchor: IVec3,
        block_id: u16,
        size: BlockSize,
    ) -> Result<Vec<IVec3>, PlaceError> {
        let extent = size.extent();
        for pos in Self::block_cells(anchor, size) {
            if pos.y < self.min_y || pos.y >= self.max_y {
                return Err(PlaceError::OutOfBounds);
            }
        }
        let cmin = Self::chunk_coord(anchor);
        let cmax = Self::chunk_coord(anchor + IVec3::splat(extent - 1));
        let top_global_y = anchor.y + extent - 1;
        let top_plus_y = if top_global_y + 1 < self.max_y
            && top_global_y.rem_euclid(CHUNK_SIZE as i32) == CHUNK_SIZE as i32 - 1
        {
            1
        } else {
            0
        };
        for cz in cmin.z..=cmax.z {
            for cy in cmin.y..=(cmax.y + top_plus_y) {
                for cx in cmin.x..=cmax.x {
                    self.ensure_chunk_lit(IVec3::new(cx, cy, cz));
                }
            }
        }
        self.place_block(anchor, block_id, size)
    }

    /// Breaks the whole block occupying `hit_pos`: resolves the owning block's
    /// anchor via its packed offset, clears all `S^3` cells back to air, and
    /// returns `(anchor, size, dirty_chunks)`. `None` if the cell is air or
    /// unloaded.
    pub fn remove_block_at(&mut self, hit_pos: IVec3) -> Option<(IVec3, BlockSize, Vec<IVec3>)> {
        let cell = self.get_cell(hit_pos)?;
        if cell.is_air() {
            return None;
        }
        let size = BlockSize::from_u8(cell.size)?;
        let anchor = hit_pos - cell.unpack_offset();

        let mut dirty = Vec::new();
        for pos in Self::block_cells(anchor, size) {
            let chunk = self
                .chunks
                .get_mut(&Self::chunk_coord(pos))
                .expect("cells of a placed block always live in loaded chunks");
            chunk.set(Self::local_coord(pos), CellData::AIR);
            self.mark_cell_dirty(pos, &mut dirty);
        }

        let mut touched: HashSet<IVec3> = HashSet::new();
        lighting::on_remove(self, anchor, size, cell.block_id, &mut touched);
        for coord in touched {
            self.touch_chunk(coord, &mut dirty);
        }
        Some((anchor, size, dirty))
    }

    /// Marks the chunk containing `cell` dirty, plus any loaded chunk sharing
    /// a face with it when the cell sits on a chunk boundary (their meshes
    /// contain faces adjacent to this cell).
    fn mark_cell_dirty(&mut self, cell: IVec3, dirty: &mut Vec<IVec3>) {
        let coord = Self::chunk_coord(cell);
        let local = Self::local_coord(cell);
        self.touch_chunk(coord, dirty);
        for (i, axis) in AXES.iter().enumerate() {
            let l = local[i];
            if l == 0 {
                self.touch_chunk(coord - *axis, dirty);
            } else if l == CHUNK_SIZE as i32 - 1 {
                self.touch_chunk(coord + *axis, dirty);
            }
        }
    }

    fn touch_chunk(&mut self, coord: IVec3, dirty: &mut Vec<IVec3>) {
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.dirty = true;
            if !dirty.contains(&coord) {
                dirty.push(coord);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_with_chunks(coords: &[IVec3]) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for &c in coords {
            world.ensure_chunk(c);
        }
        world
    }

    fn assert_all_air(world: &VoxelWorld, anchor: IVec3, size: BlockSize) {
        for p in VoxelWorld::block_cells(anchor, size) {
            assert!(world.get_cell(p).unwrap().is_air(), "cell {p} should be air");
        }
    }

    // -- Gate (a): 4x4x4 placement across chunk seams ------------------------

    #[test]
    fn place_s4_across_chunk_seam() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::X]);
        let anchor = IVec3::new(30, 4, 0); // spans x = 30..34, crossing x = 32
        let dirty = world.place_block(anchor, 1, BlockSize::S4).unwrap();

        assert!(dirty.contains(&IVec3::ZERO), "chunk 0 dirty: {dirty:?}");
        assert!(dirty.contains(&IVec3::X), "chunk 1 dirty: {dirty:?}");
        assert_eq!(dirty.len(), dirty.iter().collect::<std::collections::HashSet<_>>().len());

        // Anchor cell stores zero offset and carries the player-placed flag.
        let c = world.get_cell(anchor).unwrap();
        assert_eq!((c.block_id, c.size, c.unpack_offset()), (1, 4, IVec3::ZERO));
        assert!(c.is_player_placed());

        // Far corner lives in the neighbor chunk and resolves back to anchor.
        let far = IVec3::new(33, 7, 3);
        let c = world.get_cell(far).unwrap();
        assert_eq!(c.block_id, 1);
        assert_eq!(c.unpack_offset(), IVec3::new(3, 3, 3));
        assert_eq!(far - c.unpack_offset(), anchor);

        for p in VoxelWorld::block_cells(anchor, BlockSize::S4) {
            assert!(!world.get_cell(p).unwrap().is_air(), "cell {p} should be solid");
        }
    }

    #[test]
    fn place_s2_across_negative_chunk_seam() {
        // Anchor (-2, 4, 30) spans x = -2..0 (chunk x = -1) and z = 30..32
        // stays in chunk z = 0. Also exercises floor-division coords.
        let mut world = world_with_chunks(&[IVec3::new(-1, 0, 0)]);
        let anchor = IVec3::new(-2, 4, 30);
        world.place_block(anchor, 7, BlockSize::S2).unwrap();
        for p in VoxelWorld::block_cells(anchor, BlockSize::S2) {
            let c = world.get_cell(p).unwrap();
            assert_eq!(c.block_id, 7);
            assert_eq!(p - c.unpack_offset(), anchor);
        }
    }

    // -- Gate (b): overlap rejection ------------------------------------------

    #[test]
    fn reject_s4_when_single_cell_blocks_corner() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::X]);
        // A lone 1x1 in the far corner of the intended 4x4x4 volume.
        world.place_block(IVec3::new(33, 7, 3), 2, BlockSize::S1).unwrap();

        let anchor = IVec3::new(30, 4, 0);
        assert!(!world.can_place_block(anchor, BlockSize::S4));
        assert_eq!(world.place_block(anchor, 1, BlockSize::S4), Err(PlaceError::Obstructed));

        // Atomicity: nothing of the 4x4x4 was written.
        for p in VoxelWorld::block_cells(anchor, BlockSize::S4) {
            if p != IVec3::new(33, 7, 3) {
                assert!(world.get_cell(p).unwrap().is_air(), "cell {p} must stay air");
            }
        }
    }

    #[test]
    fn reject_when_chunk_unloaded() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        assert_eq!(
            world.place_block(IVec3::new(30, 4, 0), 1, BlockSize::S4),
            Err(PlaceError::ChunkNotLoaded)
        );
        assert!(!world.can_place_block(IVec3::new(30, 4, 0), BlockSize::S4));
    }

    #[test]
    fn placement_displaces_water_but_not_solid() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        // A water block occupies (10, 10, 10).
        world.place_block(IVec3::new(10, 10, 10), blocks::WATER, BlockSize::S1).unwrap();
        assert_eq!(world.get_cell(IVec3::new(10, 10, 10)).unwrap().block_id, blocks::WATER);
        // Placing stone into the water cell succeeds: the water is displaced.
        world.place_block(IVec3::new(10, 10, 10), 1, BlockSize::S1).unwrap();
        assert_eq!(world.get_cell(IVec3::new(10, 10, 10)).unwrap().block_id, 1);
        // Placing into a solid cell is still rejected.
        assert_eq!(
            world.place_block(IVec3::new(10, 10, 10), 2, BlockSize::S1),
            Err(PlaceError::Obstructed)
        );
        // An S4 volume whose cells are all water (or air) succeeds.
        for y in 20..24 {
            world.place_block(IVec3::new(4, y, 4), blocks::WATER, BlockSize::S1).unwrap();
        }
        assert!(world.can_place_block(IVec3::new(4, 20, 4), BlockSize::S4));
        world.place_block(IVec3::new(4, 20, 4), 1, BlockSize::S4).unwrap();
        // Breaking a water block works like any other block.
        let mut w2 = world_with_chunks(&[IVec3::ZERO]);
        w2.place_block(IVec3::new(2, 2, 2), blocks::WATER, BlockSize::S1).unwrap();
        let (anchor, size, _) = w2.remove_block_at(IVec3::new(2, 2, 2)).unwrap();
        assert_eq!((anchor, size.extent()), (IVec3::new(2, 2, 2), 1));
        assert!(w2.get_cell(IVec3::new(2, 2, 2)).unwrap().is_air());
    }

    #[test]
    fn reject_out_of_height_bounds() {        // max_y = 256: cells y = 252..256 live in chunk y = 7.
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::new(0, 7, 0)]);
        // y = 253..257 spills past the ceiling.
        assert_eq!(
            world.place_block(IVec3::new(0, 253, 0), 1, BlockSize::S4),
            Err(PlaceError::OutOfBounds)
        );
        // y = 252..256 fits exactly.
        world.place_block(IVec3::new(0, 252, 0), 1, BlockSize::S4).unwrap();
        // Below the floor.
        assert_eq!(
            world.place_block(IVec3::new(0, -1, 0), 1, BlockSize::S1),
            Err(PlaceError::OutOfBounds)
        );
    }

    // -- Gate (c): full S^3 cleanup when breaking any sub-cell ----------------

    #[test]
    fn remove_s4_clears_full_volume_from_far_chunk_cell() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::X]);
        let anchor = IVec3::new(30, 4, 0);
        world.place_block(anchor, 1, BlockSize::S4).unwrap();

        // Break from a cell inside the *neighbor* chunk.
        let (resolved, size, dirty) = world.remove_block_at(IVec3::new(32, 5, 2)).unwrap();
        assert_eq!(resolved, anchor);
        assert_eq!(size, BlockSize::S4);
        assert!(dirty.contains(&IVec3::ZERO) && dirty.contains(&IVec3::X));
        assert_all_air(&world, anchor, BlockSize::S4);
    }

    #[test]
    fn remove_s2_from_any_subcell_clears_all_four() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        let anchor = IVec3::new(10, 10, 10);
        world.place_block(anchor, 5, BlockSize::S2).unwrap();

        let (resolved, size, _) = world.remove_block_at(IVec3::new(11, 11, 11)).unwrap();
        assert_eq!(resolved, anchor);
        assert_eq!(size, BlockSize::S2);
        assert_all_air(&world, anchor, BlockSize::S2);
    }

    #[test]
    fn remove_air_returns_none() {
        let world = world_with_chunks(&[IVec3::ZERO]);
        let mut world = world;
        assert_eq!(world.remove_block_at(IVec3::new(1, 1, 1)).map(|(a, _, _)| a), None);
        // Unloaded chunk also yields None.
        assert_eq!(world.remove_block_at(IVec3::new(100, 1, 100)).map(|(a, _, _)| a), None);
    }

    #[test]
    fn remove_chunk_drops_memory() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        assert!(world.is_loaded(IVec3::ZERO));
        let removed = world.remove_chunk(IVec3::ZERO).unwrap();
        assert_eq!(removed.coord, IVec3::ZERO);
        assert!(!world.is_loaded(IVec3::ZERO));
        assert!(world.remove_chunk(IVec3::ZERO).is_none(), "double-remove is a no-op");
    }

    // -- Dirty propagation to face-adjacent chunks ----------------------------

    #[test]
    fn dirty_list_includes_face_adjacent_boundary_chunks() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::NEG_Z]);
        // Cell at local z = 0 shares its -Z face with chunk (0, 0, -1).
        let dirty = world.place_block(IVec3::new(5, 5, 0), 1, BlockSize::S1).unwrap();
        assert!(dirty.contains(&IVec3::ZERO));
        assert!(dirty.contains(&IVec3::NEG_Z), "face-adjacent chunk must remesh: {dirty:?}");
    }

    #[test]
    fn take_dirty_flag_roundtrip() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(1, 1, 1), 1, BlockSize::S1).unwrap();
        assert!(world.chunk_mut(IVec3::ZERO).unwrap().take_dirty());
        assert!(!world.chunk_mut(IVec3::ZERO).unwrap().take_dirty());
    }

    #[test]
    fn place_block_sparse_creates_lit_chunks_and_removes_cleanly() {
        let mut world = VoxelWorld::new();
        // Place an S4 block spanning chunks (0, 0, 0) and (0, 1, 0) at y = 30.
        let anchor = IVec3::new(4, 30, 4);
        let dirty = world.place_block_sparse(anchor, 1, BlockSize::S4).unwrap();
        assert!(dirty.contains(&IVec3::new(0, 0, 0)));
        assert!(dirty.contains(&IVec3::new(0, 1, 0)));
        // Air immediately above the placed block must have full skylight.
        assert_eq!(world.skylight_at(IVec3::new(4, 34, 4)), 15);
        assert_eq!(world.skylight_at(IVec3::new(3, 31, 4)), 15);

        let (resolved, size, _) = world.remove_block_at(IVec3::new(5, 33, 5)).unwrap();
        assert_eq!(resolved, anchor);
        assert_eq!(size, BlockSize::S4);
        assert_all_air(&world, anchor, BlockSize::S4);
    }
}
