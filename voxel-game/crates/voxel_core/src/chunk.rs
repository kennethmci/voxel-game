//! Flat 32x32x32 chunk storage.
//!
//! A chunk stores `CHUNK_VOLUME` [`CellData`] cells indexed as
//! `x + y * CHUNK_SIZE + z * CHUNK_SIZE^2`, plus a parallel array of packed
//! [`LightLevel`] bytes at the same indices. Multi-size placement and removal
//! logic that can span chunk boundaries lives on
//! [`VoxelWorld`](crate::world::VoxelWorld), not here.

use glam::IVec3;

use crate::types::{CellData, CHUNK_SIZE, CHUNK_VOLUME};

/// Highest light level a channel can carry (both channels are 4-bit).
pub const MAX_LIGHT: u8 = 15;

/// Emissive material IDs live in the central [`crate::blocks`] registry;
/// re-exported here for the historical `chunk::LANTERN` spelling. A lantern is
/// the player-placeable torch equivalent; glowstone is a brighter natural
/// block.
pub use crate::blocks::{GLOWSTONE, LANTERN};

/// Light a solid block emits into its neighbors (`0..=15`). Air and ordinary
/// opaque solids emit nothing.
#[inline]
pub fn light_emission(block_id: u16) -> u8 {
    match block_id {
        LANTERN => 14,
        GLOWSTONE => 15,
        _ => 0,
    }
}

/// One cell's packed dual-channel light: upper nibble is `skylight` (sun/sky
/// exposure), lower nibble is `blocklight` (emissive sources).
///
/// Stored raw as a `u8` in [`Chunk`]; the wrapper only exists to keep the
/// nibble juggling in one place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LightLevel(pub u8);

impl LightLevel {
    pub const ZERO: Self = Self(0);
    /// Fully exposed to the sky, no block light.
    pub const FULL_SKY: Self = Self(MAX_LIGHT << 4);

    /// Sun/sky exposure (`0..=15`).
    #[inline]
    pub fn skylight(self) -> u8 {
        self.0 >> 4
    }

    /// Light from emissive blocks (`0..=15`).
    #[inline]
    pub fn blocklight(self) -> u8 {
        self.0 & 0x0F
    }

    /// Copy with `val` as the new skylight nibble (clamped to 4 bits).
    #[inline]
    pub fn with_skylight(self, val: u8) -> Self {
        Self((self.0 & 0x0F) | ((val & 0x0F) << 4))
    }

    /// Copy with `val` as the new blocklight nibble (clamped to 4 bits).
    #[inline]
    pub fn with_blocklight(self, val: u8) -> Self {
        Self((self.0 & 0xF0) | (val & 0x0F))
    }

    /// Per-channel maximum; used when merging light from several sources.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        self.with_skylight(self.skylight().max(other.skylight()))
            .with_blocklight(self.blocklight().max(other.blocklight()))
    }

    #[inline]
    pub fn is_dark(self) -> bool {
        self.0 == 0
    }
}

/// A 32x32x32 region of the world with flat 1x1x1 cell storage.
#[derive(Clone)]
pub struct Chunk {
    /// Chunk coordinates (`floor_div(global, CHUNK_SIZE)`).
    pub coord: IVec3,
    /// Flat cell storage.
    cells: Vec<CellData>,
    /// Flat packed-light storage, parallel to `cells` (see [`LightLevel`]).
    light: Box<[u8; CHUNK_VOLUME]>,
    /// Set whenever cells or light change; the client rebuilds dirty chunks'
    /// meshes.
    pub dirty: bool,
    /// Set once a cell write (`set`) mutates the terrain — i.e. the chunk
    /// diverges from pure procedural generation. Drives LOD override caching
    /// when the chunk's Lod0 memory is released.
    pub modified: bool,
}

impl Chunk {
    pub fn new(coord: IVec3) -> Self {
        Self {
            coord,
            cells: vec![CellData::AIR; CHUNK_VOLUME],
            light: Box::new([0; CHUNK_VOLUME]),
            dirty: true,
            modified: false,
        }
    }

    /// Builds a chunk from pre-generated cells (e.g. terrain generation).
    /// Light starts dark; [`crate::lighting`] fills it in when the chunk is
    /// inserted into a world.
    pub fn with_cells(coord: IVec3, cells: Vec<CellData>) -> Self {
        debug_assert_eq!(cells.len(), CHUNK_VOLUME);
        Self {
            coord,
            cells,
            light: Box::new([0; CHUNK_VOLUME]),
            dirty: true,
            modified: false,
        }
    }

    /// Flat index of a local (0..32) coordinate.
    #[inline]
    pub fn index(local: IVec3) -> usize {
        debug_assert!(
            (0..CHUNK_SIZE as i32).contains(&local.x)
                && (0..CHUNK_SIZE as i32).contains(&local.y)
                && (0..CHUNK_SIZE as i32).contains(&local.z)
        );
        local.x as usize
            + local.y as usize * CHUNK_SIZE
            + local.z as usize * CHUNK_SIZE * CHUNK_SIZE
    }

    #[inline]
    pub fn get(&self, local: IVec3) -> CellData {
        self.cells[Self::index(local)]
    }

    #[inline]
    pub fn set(&mut self, local: IVec3, data: CellData) {
        self.cells[Self::index(local)] = data;
        self.dirty = true;
        self.modified = true;
    }

    /// Packed light at a local coordinate.
    #[inline]
    pub fn get_light(&self, local: IVec3) -> LightLevel {
        LightLevel(self.light[Self::index(local)])
    }

    /// Writes packed light, marking the chunk dirty when the value changed.
    /// Returns `true` if anything changed.
    #[inline]
    pub fn set_light(&mut self, local: IVec3, level: LightLevel) -> bool {
        let i = Self::index(local);
        if self.light[i] == level.0 {
            return false;
        }
        self.light[i] = level.0;
        self.dirty = true;
        true
    }

    /// Raw light bytes (index order matches [`Chunk::get`]).
    #[inline]
    pub fn light_bytes(&self) -> &[u8] {
        &self.light[..]
    }

    /// Clears every light byte, marking the chunk dirty. Used by full relight.
    pub fn zero_light(&mut self) {
        for b in self.light.iter_mut() {
            *b = 0;
        }
        self.dirty = true;
    }

    /// Sets the blocklight nibble of one cell to `emission` (leaving skylight
    /// untouched) and returns whether it changed.
    #[inline]
    pub fn set_blocklight(&mut self, local: IVec3, val: u8) -> bool {
        let i = Self::index(local);
        let next = LightLevel(self.light[i]).with_blocklight(val);
        if self.light[i] == next.0 {
            return false;
        }
        self.light[i] = next.0;
        self.dirty = true;
        true
    }

    /// Sets the skylight nibble of one cell (leaving blocklight untouched) and
    /// returns whether it changed.
    #[inline]
    pub fn set_skylight(&mut self, local: IVec3, val: u8) -> bool {
        let i = Self::index(local);
        let next = LightLevel(self.light[i]).with_skylight(val);
        if self.light[i] == next.0 {
            return false;
        }
        self.light[i] = next.0;
        self.dirty = true;
        true
    }

    /// Current skylight nibble of one cell.
    #[inline]
    pub fn skylight_of(&self, local: IVec3) -> u8 {
        self.get_light(local).skylight()
    }

    /// Current blocklight nibble of one cell.
    #[inline]
    pub fn blocklight_of(&self, local: IVec3) -> u8 {
        self.get_light(local).blocklight()
    }

    /// Fills the inclusive local box `[min, max]` with `data`. Used by terrain
    /// generation. Coordinates must be in `0..32`.
    pub fn fill_box(&mut self, min: IVec3, max: IVec3, data: CellData) {
        for z in max.z.min(min.z)..=max.z {
            for y in max.y.min(min.y)..=max.y {
                for x in max.x.min(min.x)..=max.x {
                    self.cells[Self::index(IVec3::new(x, y, z))] = data;
                }
            }
        }
        self.dirty = true;
    }

    /// Returns `true` (once) if the chunk was modified since the last call.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        let d = self.dirty;
        self.dirty = false;
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_is_unique_per_local_coord() {
        let mut seen = vec![false; CHUNK_VOLUME];
        for z in 0..CHUNK_SIZE as i32 {
            for y in 0..CHUNK_SIZE as i32 {
                for x in 0..CHUNK_SIZE as i32 {
                    let i = Chunk::index(IVec3::new(x, y, z));
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
        }
    }

    #[test]
    fn get_set_roundtrip_marks_dirty() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        assert!(chunk.get(IVec3::new(5, 6, 7)).is_air());
        chunk.set(
            IVec3::new(5, 6, 7),
            CellData { block_id: 3, size: 1, anchor_offset: 0 },
        );
        assert_eq!(chunk.get(IVec3::new(5, 6, 7)).block_id, 3);
        assert!(chunk.take_dirty());
        assert!(!chunk.take_dirty());
    }

    #[test]
    fn cell_writes_mark_modified_bulk_fills_do_not() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        assert!(!chunk.modified, "fresh chunks match procedural generation");
        chunk.fill_box(IVec3::new(0, 0, 0), IVec3::new(4, 4, 4), CellData {
            block_id: 1,
            size: 1,
            anchor_offset: 0,
        });
        assert!(!chunk.modified, "bulk terrain writes are not player edits");
        chunk.set(IVec3::new(9, 9, 9), CellData { block_id: 1, size: 1, anchor_offset: 0 });
        assert!(chunk.modified, "place/remove go through `set` and diverge from terrain");
    }

    // -- Dual-channel light packing ------------------------------------------

    #[test]
    fn light_nibbles_are_independent() {
        let l = LightLevel::ZERO.with_skylight(11).with_blocklight(9);
        assert_eq!((l.skylight(), l.blocklight()), (11, 9));
        assert_eq!(l.0, (11 << 4) | 9);
        // Writing one channel never disturbs the other.
        assert_eq!(l.with_skylight(2).blocklight(), 9);
        assert_eq!(l.with_blocklight(3).skylight(), 11);
        assert_eq!(LightLevel::FULL_SKY.skylight(), MAX_LIGHT);
        assert_eq!(LightLevel::FULL_SKY.blocklight(), 0);
    }

    #[test]
    fn light_values_clamp_to_four_bits() {
        assert_eq!(LightLevel::ZERO.with_skylight(99).skylight(), 3);
        assert_eq!(LightLevel::ZERO.with_blocklight(200).blocklight(), 8);
    }

    #[test]
    fn light_max_is_per_channel() {
        let a = LightLevel::ZERO.with_skylight(12).with_blocklight(1);
        let b = LightLevel::ZERO.with_skylight(4).with_blocklight(7);
        assert_eq!(a.max(b), LightLevel::ZERO.with_skylight(12).with_blocklight(7));
    }

    #[test]
    fn chunk_light_starts_dark_and_tracks_dirty() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        assert!(chunk.get_light(IVec3::splat(3)).is_dark());
        assert!(!chunk.set_light(IVec3::splat(3), LightLevel::ZERO), "no-op write");
        let lit = LightLevel::FULL_SKY.with_blocklight(4);
        assert!(chunk.set_light(IVec3::splat(3), lit));
        assert_eq!(chunk.get_light(IVec3::splat(3)), lit);
        assert!(chunk.take_dirty());
        // Channel setters patch one nibble at a time.
        assert!(chunk.set_skylight(IVec3::splat(3), 6));
        assert_eq!(chunk.get_light(IVec3::splat(3)), LightLevel::ZERO.with_skylight(6).with_blocklight(4));
        assert!(chunk.set_blocklight(IVec3::splat(3), 0));
        assert_eq!(chunk.get_light(IVec3::splat(3)).skylight(), 6);
        chunk.zero_light();
        assert!(chunk.light_bytes().iter().all(|&b| b == 0));
        assert!(chunk.take_dirty());
    }

    #[test]
    fn light_and_cell_arrays_share_indexing() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        let p = IVec3::new(31, 0, 31);
        chunk.set_light(p, LightLevel::FULL_SKY);
        assert_eq!(chunk.light_bytes()[Chunk::index(p)], LightLevel::FULL_SKY.0);
    }

    #[test]
    fn only_emissive_ids_emit_light() {
        assert_eq!(light_emission(LANTERN), 14);
        assert_eq!(light_emission(GLOWSTONE), 15);
        for id in [0, 1, 2, 3, 4, 7, 100] {
            assert_eq!(light_emission(id), 0, "id {id} must not emit");
        }
        assert!(light_emission(LANTERN) <= MAX_LIGHT);
    }
}
