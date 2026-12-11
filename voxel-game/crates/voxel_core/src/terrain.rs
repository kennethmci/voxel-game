//! Deterministic procedural terrain generation.
//!
//! Pure `voxel_core`: chunk cells are generated from a [`TerrainConfig`] and
//! a chunk coordinate, so the same seed always yields the same world and
//! generation can run on any thread without touching `VoxelWorld`.

use glam::IVec3;
use noise::{NoiseFn, Perlin};

use crate::chunk::{Chunk, MAX_LIGHT};
use crate::lod::{LodCell, LodChunk, LodLevel};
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

    /// Path B: evaluate the heightmap directly at `level`'s macro resolution
    /// for the chunk at `coord`, instead of generating 32³ cells and throwing
    /// most away. One height sample per macro-column (at its center), solid
    /// when the surface reaches the macro-cell's center — the bottom cell of
    /// every column is always solid, so a column is never fully air where the
    /// Lod0 surface exists. Centering the test keeps the quantized surface
    /// height unbiased (±s/2); a bottom-edge test biases every ring upward by
    /// up to its step, and since coarser rings bias more, they would poke
    /// above the finer ring along the whole boundary (pale fogged slivers).
    ///
    /// Approximate column skylight is baked in while generating: air macro-
    /// cells and the topmost solid macro-cell of each column (the one whose
    /// center is at or below the surface) carry full skylight and the grass
    /// crust — exactly like the Lod0 surface — while deeper cells go dark.
    /// Enough for distant valleys and cliff tops to shade correctly once
    /// meshed.
    pub fn generate_lod_chunk(&self, coord: IVec3, level: LodLevel) -> LodChunk {
        let origin = coord * CHUNK_SIZE as i32;
        let s = level.step() as i32;
        let dim = level.grid_dim();
        let mut chunk = LodChunk::new(level);
        for gz in 0..dim as i32 {
            for gx in 0..dim as i32 {
                // Sample the heightmap once per macro-column, at its center.
                let wx = origin.x + gx * s + s / 2;
                let wz = origin.z + gz * s + s / 2;
                let h = self.surface_height(wx, wz);
                for gy in 0..dim as i32 {
                    let y0 = gy * s;
                    let center = y0 + s / 2;
                    let cell = if gy > 0 && h < center {
                        // Fully above the surface: air, fully sky-exposed.
                        LodCell {
                            block_id: 0,
                            light: crate::chunk::LightLevel::FULL_SKY.0,
                        }
                    } else {
                        // Solid: the surface reaches this cell's center (the
                        // bottom cell is always solid — terrain fills from
                        // y = 0, so a column is never empty). Centering the
                        // test on the cell keeps the surface height unbiased
                        // (±s/2 instead of 0..+s): a bottom-edge test biases
                        // every ring upward by up to its step, and since the
                        // coarser (farther) ring has the bigger bias, it
                        // systematically pokes above the finer ring along
                        // the whole boundary — pale fogged slivers.
                        // The topmost solid cell — surface reaches its center
                        // but not the next cell's — is the column's surface:
                        // grass + full sky, exactly like the Lod0 crust. The
                        // cell just below it keeps a dirt band, stone deeper.
                        let surface = h < center + s;
                        let block_id = if surface {
                            GRASS
                        } else if h < center + 2 * s {
                            DIRT
                        } else {
                            STONE
                        };
                        let sky = if surface { MAX_LIGHT } else { 0 };
                        LodCell {
                            block_id,
                            light: crate::chunk::LightLevel::ZERO.with_skylight(sky).0,
                        }
                    };
                    chunk.set(IVec3::new(gx, gy, gz), cell);
                }
            }
        }
        chunk
    }
}

/// Path B entry point: coarse terrain sample of `chunk_coord` at `level` for
/// a world seeded with `seed`, without ever materializing the Lod0 grid.
pub fn sample_terrain_lod(chunk_coord: IVec3, level: LodLevel, seed: u64) -> LodChunk {
    let config = TerrainConfig { seed: seed as u32, ..TerrainConfig::default() };
    config.generate_lod_chunk(chunk_coord, level)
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

    // -- Coarse (LOD) sampling --------------------------------------------------

    #[test]
    fn lod_sampling_is_deterministic_and_matches_lod0_shape() {
        let cfg = TerrainConfig { seed: 11, ..TerrainConfig::default() };
        let coord = IVec3::new(3, 0, -2);
        let a = cfg.generate_lod_chunk(coord, LodLevel::Lod1);
        let b = cfg.generate_lod_chunk(coord, LodLevel::Lod1);
        assert_eq!(a.cells, b.cells);
        assert_eq!(sample_terrain_lod(coord, LodLevel::Lod1, 11).cells, a.cells);

        // The coarse grid agrees with the Lod0 heightmap per macro-column:
        // every cell whose center is at or below the surface is solid (plus
        // the always-solid bottom cell), everything above is air.
        let origin = coord * CHUNK_SIZE as i32;
        let s = LodLevel::Lod1.step() as i32;
        for gz in 0..a.dim as i32 {
            for gx in 0..a.dim as i32 {
                let h = cfg.surface_height(origin.x + gx * s + s / 2, origin.z + gz * s + s / 2);
                for gy in 0..a.dim as i32 {
                    let cell = a.get(IVec3::new(gx, gy, gz));
                    let center = gy * s + s / 2;
                    if gy > 0 && h < center {
                        assert!(cell.is_air(), "({gx},{gy},{gz}) above surface must be air");
                        assert_eq!(cell.skylight(), MAX_LIGHT, "air carries full skylight");
                    } else {
                        assert!(!cell.is_air(), "({gx},{gy},{gz}) below surface must be solid");
                    }
                }
                // No column is ever fully air while the surface exists in it,
                // and the topmost solid macro-cell keeps the grass crust.
                let top = (0..a.dim as i32)
                    .rev()
                    .find(|&gy| !a.get(IVec3::new(gx, gy, gz)).is_air());
                let gy = top.expect("column with a surface must have a solid macro-cell");
                let cell = a.get(IVec3::new(gx, gy, gz));
                assert!(
                    gy == 0 || gy * s + s / 2 <= h,
                    "crust cell center must be at/below the surface"
                );
                assert_eq!(cell.block_id, GRASS, "surface macro-cell keeps the grass crust");
                assert_eq!(cell.skylight(), MAX_LIGHT);
            }
        }
    }

    #[test]
    fn coarse_crust_is_grass_at_every_level() {
        // The surface/material tests inside `generate_lod_chunk` must stay
        // consistent with its solidity test at *every* step size: a surface
        // test tuned for Lod1 silently gave Lod2/Lod3 columns a dirt crust
        // (red speckles across the distant terrain) while Lod1 tests passed.
        let cfg = TerrainConfig { seed: 11, ..TerrainConfig::default() };
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            for cz in -4..4 {
                for cx in -4..4 {
                    let coord = IVec3::new(cx, 0, cz);
                    let chunk = cfg.generate_lod_chunk(coord, level);
                    for gz in 0..chunk.dim as i32 {
                        for gx in 0..chunk.dim as i32 {
                            let top = (0..chunk.dim as i32)
                                .rev()
                                .find(|&gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air());
                            let cell = chunk.get(IVec3::new(gx, top.unwrap(), gz));
                            assert_eq!(
                                cell.block_id,
                                GRASS,
                                "{level:?} ({cx},{cz}) column ({gx},{gz}) lost its grass crust"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_columns_never_punch_holes() {
        // Valleys clamped near min_height used to fall below the lowest
        // macro-cell *center* at Lod2/Lod3, leaving fully-air macro-columns —
        // black holes punched through the distant terrain.
        let cfg = TerrainConfig { seed: 5, ..TerrainConfig::default() };
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            let s = level.step() as i32;
            for cz in -6..6 {
                for cx in -6..6 {
                    let coord = IVec3::new(cx, 0, cz);
                    let chunk = cfg.generate_lod_chunk(coord, level);
                    let origin = coord * CHUNK_SIZE as i32;
                    for gz in 0..chunk.dim as i32 {
                        for gx in 0..chunk.dim as i32 {
                            let h = cfg.surface_height(
                                origin.x + gx * s + s / 2,
                                origin.z + gz * s + s / 2,
                            );
                            let solid = (0..chunk.dim as i32)
                                .any(|gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air());
                            assert!(
                                solid,
                                "{level:?} column ({gx},{gz}) of {coord:?} (h={h}) is fully air"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lod_sampling_covers_every_level() {        let cfg = TerrainConfig { seed: 3, ..TerrainConfig::default() };
        for level in LodLevel::ALL {
            let chunk = cfg.generate_lod_chunk(IVec3::new(-1, 0, 5), level);
            assert_eq!(chunk.dim, level.grid_dim());
            assert_eq!(chunk.cells.len(), level.grid_dim().pow(3));
            assert!(
                chunk.cells.iter().any(|c| !c.is_air()),
                "{level:?} chunk must contain terrain"
            );
        }
    }
}
