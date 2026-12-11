//! Deterministic procedural terrain generation.
//!
//! Pure `voxel_core`: chunk cells are generated from a [`TerrainConfig`] and
//! a chunk coordinate, so the same seed always yields the same world and
//! generation can run on any thread without touching `VoxelWorld`.

use glam::IVec3;
use noise::{NoiseFn, Perlin};

use crate::chunk::Chunk;
use crate::types::{CellData, CHUNK_SIZE, CHUNK_VOLUME};

/// Material IDs emitted by the terrain generator.
pub const STONE: u16 = 1;
pub const DIRT: u16 = 2;
pub const GRASS: u16 = 3;

/// Deterministic two-octave Perlin heightmap configuration.
#[derive(Clone, Debug)]
pub struct TerrainConfig {
    pub seed: u32,
    /// Mean surface height in cells.
    pub base_height: f64,
    /// Hill amplitude in cells.
    pub amplitude: f64,
    /// Noise frequency (cycles per cell).
    pub frequency: f64,
    /// Surface height clamp (inclusive).
    pub min_height: i32,
    pub max_height: i32,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            base_height: 16.0,
            amplitude: 10.0,
            frequency: 0.02,
            min_height: 1,
            max_height: 64,
        }
    }
}

impl TerrainConfig {
    /// Deterministic surface height (y of the topmost solid cell) at the
    /// world column `(x, z)`.
    pub fn surface_height(&self, x: i32, z: i32) -> i32 {
        let perlin = Perlin::new(self.seed);
        let fx = x as f64 * self.frequency;
        let fz = z as f64 * self.frequency;
        let n = perlin.get([fx, fz]) * 0.7 + perlin.get([fx * 4.0, fz * 4.0]) * 0.3;
        let h = (self.base_height + self.amplitude * n).round() as i32;
        h.clamp(self.min_height, self.max_height)
    }

    /// Flat 32^3 cell array for the chunk at `coord`: solid up to the surface
    /// height, grass on top, dirt for the two below it, stone deeper.
    pub fn generate_chunk_cells(&self, coord: IVec3) -> Vec<CellData> {
        let origin = coord * CHUNK_SIZE as i32;
        let mut cells = vec![CellData::AIR; CHUNK_VOLUME];
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let h = self.surface_height(origin.x + lx, origin.z + lz);
                for ly in 0..=h {
                    let block_id = if ly == h {
                        GRASS
                    } else if ly + 3 > h {
                        DIRT
                    } else {
                        STONE
                    };
                    let i = Chunk::index(IVec3::new(lx, ly, lz));
                    cells[i] = CellData { block_id, size: 1, anchor_offset: 0 };
                }
            }
        }
        cells
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic() {
        let cfg = TerrainConfig { seed: 42, ..TerrainConfig::default() };
        let a = cfg.generate_chunk_cells(IVec3::new(0, 0, 0));
        let b = cfg.generate_chunk_cells(IVec3::new(0, 0, 0));
        assert_eq!(a, b);
        let other = TerrainConfig { seed: 43, ..TerrainConfig::default() }.generate_chunk_cells(IVec3::new(0, 0, 0));
        assert_ne!(a, other);
    }

    #[test]
    fn columns_are_solid_up_to_surface_height() {
        let cfg = TerrainConfig::default();
        let cells = cfg.generate_chunk_cells(IVec3::new(2, 0, -1));
        let origin = IVec3::new(2, 0, -1) * CHUNK_SIZE as i32;
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let h = cfg.surface_height(origin.x + lx, origin.z + lz);
                for ly in 0..CHUNK_SIZE as i32 {
                    let cell = cells[Chunk::index(IVec3::new(lx, ly, lz))];
                    if ly <= h {
                        assert!(!cell.is_air(), "({lx},{ly},{lz}) below surface must be solid");
                        if ly == h {
                            assert_eq!(cell.block_id, GRASS);
                        }
                    } else {
                        assert!(cell.is_air(), "({lx},{ly},{lz}) above surface must be air");
                    }
                }
            }
        }
    }

    #[test]
    fn surface_height_respects_clamp_bounds() {
        let cfg = TerrainConfig { seed: 7, min_height: 5, max_height: 20, ..TerrainConfig::default() };
        for x in 0..64 {
            for z in 0..64 {
                let h = cfg.surface_height(x, z);
                assert!((5..=20).contains(&h), "height {h} out of clamp bounds");
            }
        }
    }
}
