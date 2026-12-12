//! Multi-tier level-of-detail (LOD) representation for distant terrain.
//!
//! Distant chunks are downsampled into coarser power-of-two voxel grids: a
//! `LodN` chunk covers the same 32³ world volume as a full-detail chunk but
//! stores `(32 / step)³` macro-cells, each representing a `step³` block of
//! base units. Because the macro-grid is structurally a chunk whose unit size
//! is `step`, the client can mesh it with the same greedy mesher at
//! `scale = step` (see [`crate::mesher::mesh_lod`]).
//!
//! Two paths populate a [`LodChunk`]:
//!
//! * **Downsampling** ([`LodChunk::from_chunk`] / [`LodChunk::downsample`])
//!   folds an existing finer grid — a player-modified or already-loaded chunk —
//!   into the coarser one with a surface-biased dominant-material rule so
//!   distant hills keep their grass tops instead of averaging to stone grey.
//! * **Direct coarse sampling**
//!   ([`crate::terrain::TerrainGenerator::generate_lod_chunk`) evaluates the
//!   procedural heightmap at macro resolution for chunks never loaded at Lod0.
//!
//! [`ChunkOverrideMap`] remembers player-modified chunks after their Lod0
//! memory is released, so built megastructures stay visible in the coarse
//! rings.

use std::collections::{HashMap, HashSet};

use glam::IVec3;

use crate::chunk::{Chunk, LightLevel};
use crate::types::{CellData, CHUNK_SIZE, CHUNK_VOLUME};

/// Squared Euclidean XZ distance (in chunks²) between two chunk columns.
#[inline]
pub const fn column_distance_sq(center: IVec3, coord: IVec3) -> i32 {
    let dx = coord.x - center.x;
    let dz = coord.z - center.z;
    dx * dx + dz * dz
}

/// True when `coord` lies inside the circular LOD disk of `radius` chunks
/// around `center` (`sqrt(dx² + dz²) <= radius + 0.5`, equivalent in integer
/// arithmetic to `dx² + dz² <= radius² + radius` so rasterized circles stay
/// round without single-chunk axial spikes).
#[inline]
pub const fn in_lod_disk(center: IVec3, coord: IVec3, radius: i32) -> bool {
    if radius < 0 {
        return false;
    }
    column_distance_sq(center, coord) <= radius * radius + radius
}

/// Exact number of chunk columns inside [`in_lod_disk`] for `radius`.
pub const fn lod_disk_count(radius: i32) -> usize {
    if radius < 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut dz = -radius;
    while dz <= radius {
        let mut dx = -radius;
        while dx <= radius {
            if dx * dx + dz * dz <= radius * radius + radius {
                count += 1;
            }
            dx += 1;
        }
        dz += 1;
    }
    count
}

/// One level of the concentric LOD rings. `Lod0` is the full-detail 32³ grid;
/// each step down halves the grid resolution.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LodLevel {
    /// Full detail: 32³ cells, each 1×1×1 base units.
    Lod0 = 0,
    /// Half resolution: 16³ macro-cells, each 2×2×2 base units.
    Lod1 = 1,
    /// Quarter resolution: 8³ macro-cells, each 4×4×4 base units.
    Lod2 = 2,
    /// Eighth resolution: 4³ macro-cells, each 8×8×8 base units.
    Lod3 = 3,
}

impl LodLevel {
    pub const ALL: [LodLevel; 4] =
        [LodLevel::Lod0, LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3];

    /// Edge length in base units of one macro-cell at this level (1, 2, 4, 8).
    #[inline]
    pub fn step(self) -> usize {
        1 << (self as usize)
    }

    /// Macro-grid edge length: `CHUNK_SIZE / step` (32, 16, 8, 4).
    #[inline]
    pub fn grid_dim(self) -> usize {
        CHUNK_SIZE / self.step()
    }

    /// Reverse of `level as u8`. Returns `None` for out-of-range values.
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Lod0),
            1 => Some(Self::Lod1),
            2 => Some(Self::Lod2),
            3 => Some(Self::Lod3),
            _ => None,
        }
    }
}

/// One macro-cell of a [`LodChunk`]: material plus packed dual-channel light
/// (upper nibble skylight, lower nibble blocklight — same packing as
/// [`LightLevel`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LodCell {
    /// 0 = Air, otherwise the dominant block material ID.
    pub block_id: u16,
    /// Packed light: `sky << 4 | block`.
    pub light: u8,
}

impl LodCell {
    #[inline]
    pub fn is_air(self) -> bool {
        self.block_id == 0
    }

    #[inline]
    pub fn skylight(self) -> u8 {
        self.light >> 4
    }

    #[inline]
    pub fn blocklight(self) -> u8 {
        self.light & 0x0F
    }

    #[inline]
    pub fn light_level(self) -> LightLevel {
        LightLevel(self.light)
    }

    #[inline]
    pub fn new(block_id: u16, light: LightLevel) -> Self {
        Self { block_id, light: light.0 }
    }
}

/// A chunk downsampled to `level.grid_dim()³` macro-cells covering the same
/// 32³ world volume as a full-detail [`Chunk`].
#[derive(Clone, Debug, PartialEq)]
pub struct LodChunk {
    pub level: LodLevel,
    /// Macro-grid edge length (`level.grid_dim()`).
    pub dim: usize,
    /// Flat cell storage, indexed `x + y * dim + z * dim²`.
    pub cells: Vec<LodCell>,
}

/// Percentage (of the `S³` sub-volume) of non-air cells required for a
/// macro-cell to be considered solid when downsampling. The top-layer rule in
/// [`LodChunk::downsample`] relaxes this for thin surface layers.
pub const SURFACE_SOLID_PERCENT: u32 = 25;

impl LodChunk {
    /// All-air grid at `level`.
    pub fn new(level: LodLevel) -> Self {
        let dim = level.grid_dim();
        Self { level, dim, cells: vec![LodCell::default(); dim * dim * dim] }
    }

    #[inline]
    pub fn index(&self, p: IVec3) -> usize {
        debug_assert!(
            (0..self.dim as i32).contains(&p.x)
                && (0..self.dim as i32).contains(&p.y)
                && (0..self.dim as i32).contains(&p.z)
        );
        p.x as usize + p.y as usize * self.dim + p.z as usize * self.dim * self.dim
    }

    #[inline]
    pub fn get(&self, p: IVec3) -> LodCell {
        self.cells[self.index(p)]
    }

    #[inline]
    pub fn set(&mut self, p: IVec3, cell: LodCell) {
        let i = self.index(p);
        self.cells[i] = cell;
    }

    /// Path A: fold a full-detail chunk (cells + light) down to `level`.
    pub fn from_chunk(chunk: &Chunk, level: LodLevel) -> LodChunk {
        let mut fine = LodChunk {
            level: LodLevel::Lod0,
            dim: CHUNK_SIZE,
            cells: Vec::with_capacity(CHUNK_VOLUME),
        };
        for z in 0..CHUNK_SIZE as i32 {
            for y in 0..CHUNK_SIZE as i32 {
                for x in 0..CHUNK_SIZE as i32 {
                    let local = IVec3::new(x, y, z);
                    let cell: CellData = chunk.get(local);
                    fine.cells.push(LodCell {
                        block_id: cell.block_id,
                        light: chunk.get_light(local).0,
                    });
                }
            }
        }
        fine.downsample(level)
    }

    /// Coarsen this grid to a coarser `target` level (identity when equal).
    ///
    /// Dominant-material rule (surface-biased): a macro-cell is solid when its
    /// `S³` source sub-volume is at least [`SURFACE_SOLID_PERCENT`] non-air, or
    /// its top source layer contains any solid cell (keeps thin surface layers
    /// continuous). A solid macro-cell takes the most frequent block ID within
    /// the **topmost solid layer** of the sub-volume, so a 1-unit grass crust
    /// wins over the stone beneath it and distant hills stay green.
    ///
    /// Light aggregation: skylight is the maximum over the sub-volume's air
    /// cells (falling back to all cells when fully solid, so deep macro-cells
    /// stay dark), blocklight the maximum over every cell, keeping lit builds
    /// and sun-exposed surfaces bright.
    pub fn downsample(&self, target: LodLevel) -> LodChunk {
        assert!(
            target as u8 >= self.level as u8,
            "cannot downsample {} to finer level {}",
            self.level as u8,
            target as u8
        );
        if target == self.level {
            return self.clone();
        }
        let f = target.step() / self.level.step();
        let mut out = LodChunk::new(target);
        let volume = (f * f * f) as u32;

        for tz in 0..target.grid_dim() as i32 {
            for ty in 0..target.grid_dim() as i32 {
                for tx in 0..target.grid_dim() as i32 {
                    let base = IVec3::new(tx * f as i32, ty * f as i32, tz * f as i32);
                    let mut solid = 0u32;
                    let mut top_layer_solid = false;
                    let mut air_sky = 0u8;
                    let mut any_air = false;
                    let mut all_sky = 0u8;
                    let mut block = 0u8;

                    for dz in 0..f as i32 {
                        for dy in 0..f as i32 {
                            for dx in 0..f as i32 {
                                let c = self.get(base + IVec3::new(dx, dy, dz));
                                if dy == f as i32 - 1 && !c.is_air() {
                                    top_layer_solid = true;
                                }
                                if c.is_air() {
                                    any_air = true;
                                    air_sky = air_sky.max(c.skylight());
                                } else {
                                    solid += 1;
                                }
                                all_sky = all_sky.max(c.skylight());
                                block = block.max(c.blocklight());
                            }
                        }
                    }

                    let sky = if any_air { air_sky } else { all_sky };
                    let light = LightLevel::ZERO.with_skylight(sky).with_blocklight(block);
                    let solid_enough = solid * 100 >= volume * SURFACE_SOLID_PERCENT;
                    if !solid_enough && !top_layer_solid {
                        // Air macro-cell: keep the aggregated light so the
                        // mesher's corner averaging sees the right sky level.
                        out.set(
                            IVec3::new(tx, ty, tz),
                            LodCell { block_id: 0, light: light.0 },
                        );
                        continue;
                    }

                    // Most frequent block ID in the topmost solid layer.
                    let mut block_id = 0u16;
                    'layers: for dy in (0..f as i32).rev() {
                        let mut tally: Vec<(u16, u32)> = Vec::new();
                        for dz in 0..f as i32 {
                            for dx in 0..f as i32 {
                                let c = self.get(base + IVec3::new(dx, dy, dz));
                                if c.is_air() {
                                    continue;
                                }
                                match tally.iter_mut().find(|(id, _)| *id == c.block_id) {
                                    Some((_, n)) => *n += 1,
                                    None => tally.push((c.block_id, 1)),
                                }
                            }
                        }
                        if let Some((best, _)) =
                            tally.iter().max_by_key(|(_, n)| *n)
                        {
                            block_id = *best;
                            break 'layers;
                        }
                    }
                    out.set(IVec3::new(tx, ty, tz), LodCell { block_id, light: light.0 });
                }
            }
        }
        out
    }
}

/// Persistent cache of player-modified chunk representations coarser than
/// Lod0. Once a chunk's raw 32³ memory is released (it drifted beyond the
/// Lod0 radius), its downsampled grid lives here so player-built
/// megastructures remain visible in the Lod1–Lod3 rings.
#[derive(Default)]
pub struct ChunkOverrideMap {
    entries: HashMap<(IVec3, LodLevel), LodChunk>,
    modified: HashSet<IVec3>,
}

impl ChunkOverrideMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Flags a chunk as player-modified without caching a representation.
    pub fn mark_modified(&mut self, coord: IVec3) {
        self.modified.insert(coord);
    }

    pub fn is_modified(&self, coord: IVec3) -> bool {
        self.modified.contains(&coord)
    }

    /// Caches `chunk` as the representation of `coord` at its own level and
    /// invalidates any coarser cached grids derived from older data.
    pub fn insert(&mut self, coord: IVec3, chunk: LodChunk) {
        let level = chunk.level;
        self.entries.insert((coord, level), chunk);
        self.modified.insert(coord);
        for coarser in (level as u8 + 1)..=LodLevel::Lod3 as u8 {
            if let Some(l) = LodLevel::from_u8(coarser) {
                self.entries.remove(&(coord, l));
            }
        }
    }

    pub fn get(&self, coord: IVec3, level: LodLevel) -> Option<&LodChunk> {
        self.entries.get(&(coord, level))
    }

    /// Cached representation at `level`, derived by downsampling a finer
    /// cached level when the exact one is missing (and caching the result).
    pub fn cached(&mut self, coord: IVec3, level: LodLevel) -> Option<LodChunk> {
        if let Some(c) = self.entries.get(&(coord, level)) {
            return Some(c.clone());
        }
        for finer in (0..level as u8).rev() {
            let l = LodLevel::from_u8(finer)?;
            if let Some(src) = self.entries.get(&(coord, l)) {
                let derived = src.downsample(level);
                self.entries.insert((coord, level), derived.clone());
                return Some(derived);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::MAX_LIGHT;

    /// Stone column `y = 0..=30` with a 1-unit grass crust at `y = 31`, fully
    /// sky-lit at the surface — the canonical "distant hill" cross-section.
    fn grass_on_stone_chunk() -> Chunk {
        let mut chunk = Chunk::new(IVec3::ZERO);
        let stone = CellData { block_id: crate::terrain::STONE, size: 1, anchor_offset: 0 };
        let grass = CellData { block_id: crate::terrain::GRASS, size: 1, anchor_offset: 0 };
        chunk.fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 30, 31), stone);
        chunk.fill_box(IVec3::new(0, 31, 0), IVec3::new(31, 31, 31), grass);
        for z in 0..CHUNK_SIZE as i32 {
            for x in 0..CHUNK_SIZE as i32 {
                chunk.set_light(IVec3::new(x, 31, z), LightLevel::FULL_SKY);
            }
        }
        chunk
    }

    #[test]
    fn test_lod_downsampling_surface_bias() {
        let chunk = grass_on_stone_chunk();
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            let lod = LodChunk::from_chunk(&chunk, level);
            assert_eq!(lod.level, level);
            assert_eq!(lod.dim, level.grid_dim());
            let top = level.grid_dim() as i32 - 1;
            for z in 0..lod.dim as i32 {
                for x in 0..lod.dim as i32 {
                    let cell = lod.get(IVec3::new(x, top, z));
                    assert_eq!(
                        cell.block_id,
                        crate::terrain::GRASS,
                        "{level:?} top macro-cell ({x},{top},{z}) must keep the grass crust"
                    );
                    assert_eq!(cell.skylight(), MAX_LIGHT, "surface stays sky-lit at {level:?}");
                }
            }
            // Deep macro-cells stay stone and dark.
            let deep = lod.get(IVec3::new(1, 1, 1));
            assert_eq!(deep.block_id, crate::terrain::STONE);
            assert_eq!(deep.skylight(), 0);
        }
    }

    #[test]
    fn downsampling_chains_through_intermediate_levels() {
        let chunk = grass_on_stone_chunk();
        let lod1 = LodChunk::from_chunk(&chunk, LodLevel::Lod1);
        let via_lod1 = lod1.downsample(LodLevel::Lod2);
        let direct = LodChunk::from_chunk(&chunk, LodLevel::Lod2);
        assert_eq!(via_lod1.cells, direct.cells);
    }

    #[test]
    fn sparse_cells_fall_below_the_solid_threshold() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        // One lone cell inside the (4,4,4) Lod2 macro-cell: 1/64 < 25%.
        chunk.set(
            IVec3::new(16, 16, 16),
            CellData { block_id: 1, size: 1, anchor_offset: 0 },
        );
        let lod = LodChunk::from_chunk(&chunk, LodLevel::Lod2);
        assert!(lod.get(IVec3::new(4, 4, 4)).is_air(), "1/64 fill must not survive downsampling");
        // The same cell does survive at Lod1 (1/8 = 12.5%... also below 25%,
        // but it sits in the top layer of its 2³ sub-volume? No: y=16 is the
        // *bottom* of its Lod1 cell — so it is dropped there too).
        let lod1 = LodChunk::from_chunk(&chunk, LodLevel::Lod1);
        assert!(lod1.get(IVec3::new(8, 8, 8)).is_air());
    }

    #[test]
    fn top_layer_rule_keeps_thin_surfaces() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        // A 1-unit grass layer exactly on a Lod2 sub-volume top (y = 31).
        chunk.fill_box(IVec3::new(0, 31, 0), IVec3::new(31, 31, 31), CellData {
            block_id: crate::terrain::GRASS,
            size: 1,
            anchor_offset: 0,
        });
        let lod = LodChunk::from_chunk(&chunk, LodLevel::Lod2);
        let top = lod.get(IVec3::new(0, 7, 0));
        assert_eq!(top.block_id, crate::terrain::GRASS, "top-layer solids must not vanish");
    }

    #[test]
    fn downsampling_preserves_water_surfaces() {
        // Stone floor `y = 0..=27` under a 4-unit water column `y = 28..=31`:
        // the topmost macro-cell of every column must come out as WATER at
        // every level, so distant oceans keep their surface.
        let mut chunk = Chunk::new(IVec3::ZERO);
        let stone = CellData { block_id: crate::terrain::STONE, size: 1, anchor_offset: 0 };
        let water = CellData { block_id: crate::blocks::WATER, size: 1, anchor_offset: 0 };
        chunk.fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 27, 31), stone);
        chunk.fill_box(IVec3::new(0, 28, 0), IVec3::new(31, 31, 31), water);
        for z in 0..CHUNK_SIZE as i32 {
            for x in 0..CHUNK_SIZE as i32 {
                chunk.set_light(IVec3::new(x, 31, z), LightLevel::ZERO.with_skylight(13));
            }
        }
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            let lod = LodChunk::from_chunk(&chunk, level);
            let top = level.grid_dim() as i32 - 1;
            for z in 0..lod.dim as i32 {
                for x in 0..lod.dim as i32 {
                    let cell = lod.get(IVec3::new(x, top, z));
                    assert_eq!(
                        cell.block_id,
                        crate::blocks::WATER,
                        "{level:?} top macro-cell ({x},{top},{z}) must keep the water surface"
                    );
                }
            }
        }
    }

    #[test]
    fn light_aggregation_keeps_brightest_channel_values() {
        let mut chunk = Chunk::new(IVec3::ZERO);
        chunk.set(
            IVec3::new(8, 8, 8),
            CellData { block_id: crate::chunk::LANTERN, size: 1, anchor_offset: 0 },
        );
        chunk.set_light(IVec3::new(8, 8, 8), LightLevel::ZERO.with_blocklight(14));
        let lod = LodChunk::from_chunk(&chunk, LodLevel::Lod1);
        assert_eq!(lod.get(IVec3::new(4, 4, 4)).blocklight(), 14, "lantern glow survives downsampling");
    }

    #[test]
    fn override_map_caches_and_derives_coarser_levels() {
        let chunk = grass_on_stone_chunk();
        let mut map = ChunkOverrideMap::new();
        assert!(!map.is_modified(IVec3::ZERO));

        let lod1 = LodChunk::from_chunk(&chunk, LodLevel::Lod1);
        map.insert(IVec3::ZERO, lod1.clone());
        assert!(map.is_modified(IVec3::ZERO));
        assert_eq!(map.get(IVec3::ZERO, LodLevel::Lod1).unwrap().cells, lod1.cells);

        // A coarser level is derived on demand from the cached finer grid.
        let derived = map.cached(IVec3::ZERO, LodLevel::Lod2).unwrap();
        assert_eq!(derived, lod1.downsample(LodLevel::Lod2));
        assert!(map.cached(IVec3::X, LodLevel::Lod2).is_none(), "unknown coord has no override");

        // Inserting a finer grid invalidates the stale coarser derivation.
        let fresh = LodChunk::from_chunk(&chunk, LodLevel::Lod0).downsample(LodLevel::Lod1);
        map.insert(IVec3::ZERO, fresh.clone());
        assert_eq!(map.get(IVec3::ZERO, LodLevel::Lod1).unwrap().cells, fresh.cells);
        assert!(map.get(IVec3::ZERO, LodLevel::Lod2).is_none(), "stale Lod2 cache invalidated");
    }

    #[test]
    fn lod_level_geometry() {
        assert_eq!(LodLevel::ALL.map(|l| l.step()), [1, 2, 4, 8]);
        assert_eq!(LodLevel::ALL.map(|l| l.grid_dim()), [32, 16, 8, 4]);
        for l in LodLevel::ALL {
            assert_eq!(LodLevel::from_u8(l as u8), Some(l));
        }
        assert_eq!(LodLevel::from_u8(4), None);
    }

    #[test]
    fn circular_lod_disk_is_symmetric_and_matches_count() {
        let center = IVec3::new(-3, 0, 5);
        for r in [0, 1, 6, 8, 16] {
            let mut actual = 0usize;
            for dz in -(r + 2)..=(r + 2) {
                for dx in -(r + 2)..=(r + 2) {
                    let c = center + IVec3::new(dx, 0, dz);
                    if in_lod_disk(center, c, r) {
                        actual += 1;
                        // 8-way rotational/mirror symmetry around `center`.
                        assert!(in_lod_disk(center, center + IVec3::new(-dx, 0, dz), r));
                        assert!(in_lod_disk(center, center + IVec3::new(dz, 0, dx), r));
                    }
                }
            }
            assert_eq!(actual, lod_disk_count(r), "disk count mismatch at r={r}");
        }
        // Diagonal square corners lie outside the disk (`8² + 8² = 128 > 72`).
        assert!(in_lod_disk(IVec3::ZERO, IVec3::new(8, 0, 0), 8));
        assert!(!in_lod_disk(IVec3::ZERO, IVec3::new(8, 0, 8), 8));
    }
}
