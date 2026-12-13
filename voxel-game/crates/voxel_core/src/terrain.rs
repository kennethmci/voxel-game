//! Deterministic procedural terrain generation.
//!
//! Pure `voxel_core`: chunk cells are generated from a [`TerrainConfig`] and a
//! chunk coordinate, so the same seed always yields the same world and
//! generation can run on any thread without touching `VoxelWorld`.
//!
//! The generator composes four cached noise fields — continentalness, erosion,
//! a ridged multifractal (peaks & valleys), and a domain warp — through
//! data-driven spline tables into dramatic high-relief landscapes: soaring
//! mountains, sheer cliffs, terraced mesas, and deep valleys dipping below
//! [`TerrainConfig::sea_level`], up to [`TerrainConfig::max_height`].
//! [`TerrainGenerator`] is cheap to share (`Arc`) and allocates nothing per
//! call beyond the returned chunk.

use glam::IVec3;
use noise::{NoiseFn, Perlin};

use crate::chunk::{Chunk, MAX_LIGHT};
use crate::lod::{LodCell, LodChunk, LodLevel};
use crate::types::{CellData, CHUNK_SIZE, CHUNK_VOLUME};

/// Material IDs emitted by the terrain generator now live in the central
/// [`crate::blocks`] registry; re-exported here so `terrain::STONE` and
/// friends stay the familiar spelling for terrain consumers and tests.
pub use crate::blocks::{CLIFF_ROCK, DIRT, GRASS, SAND, SNOW, STONE, WATER};

/// Surface slope (|dh| per cell) above which rock is exposed as cliff face.
pub const CLIFF_SLOPE: f32 = 1.35;
/// Surface slope above which moderate slopes read as scree/gravel.
pub const SCREE_SLOPE: f32 = 0.95;

/// Vertical band (cells) around the surface in which 3D overhang carving runs.
const OVERHANG_BAND: i32 = 12;
/// Safety margin on [`TerrainGenerator::column_max_bound`] covering
/// between-sample height error (overhangs only ever *remove* cells).
const COLUMN_BOUND_MARGIN: i32 = 20;

/// Domain-warp frequency (cycles per cell).
const WARP_FREQUENCY: f64 = 0.0025;
/// High-frequency surface bump frequency and amplitude (cells).
const DETAIL_FREQUENCY: f64 = 0.03;
const DETAIL_AMPLITUDE: f64 = 2.5;
/// Ridged multifractal octave count and its share of the height span.
const RIDGE_OCTAVES: usize = 4;
const RIDGE_GAIN: f64 = 0.24;
/// Mesa/plateau terrace step in cells.
const TERRACE_STEP: f64 = 24.0;
/// Continentalness above which a column counts as `Highland` biome.
const HIGHLAND_CONTINENT: f64 = 0.35;

/// Data-driven spline: sorted `(x, y)` control points interpolated with a
/// smoothstep between neighbors and clamped at the ends. Designers tune
/// mountain height, cliff steepness, and plateau width by editing the tables,
/// not the noise code.
pub fn sample_spline(points: &[(f64, f64)], t: f64) -> f64 {
    debug_assert!(points.windows(2).all(|w| w[0].0 < w[1].0), "spline x must ascend");
    if points.is_empty() {
        return 0.0;
    }
    if t <= points[0].0 {
        return points[0].1;
    }
    for w in points.windows(2) {
        if t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0);
            let s = u * u * (3.0 - 2.0 * u);
            return w[0].1 + (w[1].1 - w[0].1) * s;
        }
    }
    points[points.len() - 1].1
}

/// Continentalness → normalized elevation (fraction of `[min_height,
/// max_height]`). Deep basins sink below sea level, highlands climb toward
/// the alpine band where the ridged multifractal takes over.
pub const CONTINENT_SPLINE: &[(f64, f64)] = &[
    (-1.00, 0.00),
    (-0.55, 0.06),
    (-0.30, 0.16),
    (-0.10, 0.215),
    (0.10, 0.26),
    (0.35, 0.36),
    (0.60, 0.55),
    (0.85, 0.78),
    (1.00, 0.90),
];

/// Coarse terrain biome classification (vegetation and weather plans query
/// this instead of re-deriving noise).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BiomeKind {
    /// Low ground at or below sea level (future lakes/oceans).
    #[default]
    Basin,
    /// Gentle low country above the waterline.
    Lowland,
    /// Elevated rolling ground below the alpine band.
    Highland,
    /// Slope too steep for soil (`slope > CLIFF_SLOPE`).
    Cliff,
    /// Above the snow line.
    AlpinePeak,
}

/// Everything the rest of the engine needs to know about one world column:
/// height, slope, the raw noise drivers, and the resulting biome. Pure query
/// — vegetation/weather placement reads this instead of duplicating noise.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColumnSample {
    /// Topmost solid cell y.
    pub height: i32,
    /// Gradient magnitude of the height field (cells of rise per cell of run).
    pub slope: f32,
    /// Sharpened ridged multifractal value `[0, 1]`.
    pub ridge: f64,
    /// Raw continentalness `[-1, 1]`.
    pub continent: f64,
    /// Raw erosion `[0, 1]` (1 = flattened/terrained).
    pub erosion: f64,
    /// Coarse biome classification.
    pub biome: BiomeKind,
}

/// Multi-noise terrain configuration. All frequencies are cycles per cell.
#[derive(Clone, Debug)]
pub struct TerrainConfig {
    pub seed: u32,
    /// Surface height clamp (inclusive). `min_height` should stay `>= 4` so
    /// every Lod3 macro-cell center on the ground floor is solid.
    pub min_height: i32,
    pub max_height: i32,
    /// Waterline for future water volumes; valleys and basins dip below it,
    /// and beaches/scree form within a couple of cells above it.
    pub sea_level: i32,
    /// Snow caps form at or above this y (weather: rain turns to snow here).
    pub snow_line_y: i32,
    /// Very-low-frequency continent field: basins vs highlands vs ranges.
    pub continent_frequency: f64,
    /// Low-frequency erosion field: flattens/terraces where high.
    pub erosion_frequency: f64,
    /// Medium-frequency ridged peaks-and-valleys field.
    pub ridge_frequency: f64,
    /// Domain-warp displacement amplitude in cells (curves mountain chains).
    pub warp_amplitude: f64,
    /// Carve ledges/overhangs into steep slopes with 3D noise.
    pub overhangs: bool,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            min_height: 4,
            max_height: 220,
            sea_level: 48,
            snow_line_y: 176,
            continent_frequency: 0.0018,
            erosion_frequency: 0.004,
            ridge_frequency: 0.006,
            warp_amplitude: 48.0,
            overhangs: true,
        }
    }
}

impl TerrainConfig {
    /// Build the cached-noise generator for this config.
    pub fn generator(&self) -> TerrainGenerator {
        TerrainGenerator::new(self.clone())
    }

    /// Convenience one-shot surface height (builds a generator per call —
    /// hot paths hold an [`Arc<TerrainGenerator>`] instead).
    pub fn surface_height(&self, x: i32, z: i32) -> i32 {
        self.generator().surface_height(x, z)
    }

    /// Convenience one-shot Lod0 chunk generation.
    pub fn generate_chunk_cells(&self, coord: IVec3) -> Option<Vec<CellData>> {
        self.generator().generate_chunk_cells(coord)
    }

    /// Convenience one-shot coarse chunk generation.
    pub fn generate_lod_chunk(&self, coord: IVec3, level: LodLevel) -> Option<LodChunk> {
        self.generator().generate_lod_chunk(coord, level)
    }
}

/// Derive a distinct sub-seed per noise field from the world seed
/// (splitmix-style finalizer so unrelated fields decorrelate).
fn sub_seed(seed: u32, salt: u32) -> u32 {
    let mut z = seed.wrapping_add(0x9E37_79B9).wrapping_mul(salt.wrapping_add(0x85EBCA6B));
    z ^= z >> 16;
    z = z.wrapping_mul(0x27D4_EB2D);
    z ^= z >> 15;
    z.wrapping_mul(0x1656_67B1) ^ (z >> 12)
}

/// Cached-noise terrain generator: all `Perlin` fields are constructed once
/// from the config seed, so per-column sampling allocates nothing and pays no
/// construction cost. Thread-safe (`Send + Sync`); share it via `Arc`.
pub struct TerrainGenerator {
    pub config: TerrainConfig,
    continent: Perlin,
    erosion: Perlin,
    ridge: Perlin,
    warp: Perlin,
    detail: Perlin,
    overhang: Perlin,
}

/// Raw noise drivers for one column before spline remapping.
struct RawColumn {
    height: f64,
    continent: f64,
    ridge: f64,
    erosion: f64,
}

impl TerrainGenerator {
    pub fn new(config: TerrainConfig) -> Self {
        let seed = config.seed;
        Self {
            config,
            continent: Perlin::new(sub_seed(seed, 1)),
            erosion: Perlin::new(sub_seed(seed, 2)),
            ridge: Perlin::new(sub_seed(seed, 3)),
            warp: Perlin::new(sub_seed(seed, 4)),
            detail: Perlin::new(sub_seed(seed, 5)),
            overhang: Perlin::new(sub_seed(seed, 6)),
        }
    }

    /// Highest vertical chunk index a column stack can ever reach.
    pub fn y_chunk_max(&self) -> i32 {
        self.config.max_height / CHUNK_SIZE as i32
    }

    /// Ridged multifractal `r = (1 - |fbm|)²` in `[0, 1]`: sharp crests where
    /// the fbm crosses zero, valleys pushed toward 0.
    fn ridged(&self, fx: f64, fz: f64) -> f64 {
        let mut fbm = 0.0;
        let mut amp = 1.0;
        let mut norm = 0.0;
        let mut freq = 1.0;
        for _ in 0..RIDGE_OCTAVES {
            fbm += self.ridge.get([fx * freq, fz * freq]) * amp;
            norm += amp;
            amp *= 0.5;
            freq *= 2.0;
        }
        let r = 1.0 - (fbm / norm).abs();
        r * r
    }

    /// The full height pipeline for one column: domain warp → continent /
    /// erosion / ridge fields → spline remap → erosion terracing → clamp.
    fn raw_f64(&self, fx: f64, fz: f64) -> RawColumn {
        let c = &self.config;
        // Domain warp: bend the sampling grid so mountain chains curve
        // organically instead of aligning to the grid axes.
        let wx = fx + self.warp.get([fx * WARP_FREQUENCY, fz * WARP_FREQUENCY]) * c.warp_amplitude;
        let wz =
            fz + self.warp.get([fx * WARP_FREQUENCY + 53.7, fz * WARP_FREQUENCY - 91.3]) * c.warp_amplitude;

        let continent = self.continent.get([wx * c.continent_frequency, wz * c.continent_frequency]);
        let erosion = (self.erosion.get([wx * c.erosion_frequency, wz * c.erosion_frequency]) + 1.0) * 0.5;
        let ridge = self.ridged(wx * c.ridge_frequency, wz * c.ridge_frequency);

        let span = (c.max_height - c.min_height) as f64;
        let base = c.min_height as f64 + span * sample_spline(CONTINENT_SPLINE, continent);
        // Mountains only where continentalness is high enough; erosion
        // flattens (mesas/plateaus) where it is strong.
        let mountain = smoothstep(0.05, 0.65, continent);
        let amplitude = span * RIDGE_GAIN * mountain * (1.0 - 0.8 * erosion);
        let mut height = base + ridge * amplitude;
        height += self.detail.get([wx * DETAIL_FREQUENCY, wz * DETAIL_FREQUENCY]) * DETAIL_AMPLITUDE;
        // Terracing: strong erosion in mountainous ground snaps the height
        // toward mesa steps anchored at sea level.
        let terrace_amount = erosion * erosion * mountain;
        if terrace_amount > 0.001 {
            let sea = f64::from(c.sea_level);
            let terrace = sea + ((height - sea) / TERRACE_STEP).round() * TERRACE_STEP;
            height += (terrace - height) * terrace_amount;
        }
        RawColumn {
            height: height.clamp(c.min_height as f64, c.max_height as f64),
            continent,
            ridge,
            erosion,
        }
    }

    fn raw(&self, x: i32, z: i32) -> RawColumn {
        self.raw_f64(f64::from(x), f64::from(z))
    }

    /// Continuous deterministic surface height at any floating-point world
    /// coordinate `(x, z)` (used by Surface Nets for smooth slopes and by
    /// slope-anchored 3D vegetation/detail scatter).
    #[inline]
    pub fn surface_height_f32(&self, x: f32, z: f32) -> f32 {
        self.raw_f64(f64::from(x), f64::from(z)).height as f32
    }

    /// Continuous deterministic height + strata surface material ID at `(x, z)`.
    /// Evaluates the slope via central differences at `radius` world units.
    pub fn surface_height_and_material_f32(&self, x: f32, z: f32, radius: f32) -> (f32, u16) {
        let fx = f64::from(x);
        let fz = f64::from(z);
        let r = f64::from(radius.max(0.5));
        let raw = self.raw_f64(fx, fz);
        let dx = (self.raw_f64(fx + r, fz).height - self.raw_f64(fx - r, fz).height) / (2.0 * r);
        let dz = (self.raw_f64(fx, fz + r).height - self.raw_f64(fx, fz - r).height) / (2.0 * r);
        let slope = (dx * dx + dz * dz).sqrt() as f32;
        let h_i32 = raw.height.round() as i32;
        let sample = ColumnSample {
            height: h_i32,
            slope,
            continent: raw.continent,
            ridge: raw.ridge,
            erosion: raw.erosion,
            biome: BiomeKind::default(),
        };
        let mat = self.surface_material(&sample);
        (raw.height as f32, mat)
    }

    /// High-frequency deterministic 3D micro-detail noise in `[-1, 1]` for
    /// 0.5 m near-field rock/soil micro-displacement.
    #[inline]
    pub fn micro_detail_3d(&self, x: f32, y: f32, z: f32) -> f32 {
        self.overhang
            .get([f64::from(x) * 0.22, f64::from(y) * 0.22, f64::from(z) * 0.22]) as f32
    }

    /// Deterministic surface height (y of the topmost solid cell) at the
    /// world column `(x, z)`.
    pub fn surface_height(&self, x: i32, z: i32) -> i32 {
        self.raw(x, z).height.round() as i32
    }

    /// Full column query: height, finite-difference slope, raw drivers, and
    /// biome. Five height evaluations per call (center + four neighbors).
    pub fn sample_column(&self, x: i32, z: i32) -> ColumnSample {
        self.sample_column_at(x, z, 2)
    }

    /// [`Self::sample_column`] with a configurable slope finite-difference
    /// radius. Coarse (LOD) generation uses `radius = step` so the crust
    /// material reflects the slope at macro-cell scale instead of jittering
    /// per column (which scattered grey cliff speckles over green hills).
    pub fn sample_column_at(&self, x: i32, z: i32, radius: i32) -> ColumnSample {
        let raw = self.raw(x, z);
        let r = radius.max(1);
        let dx = (self.surface_height(x + r, z) - self.surface_height(x - r, z)) as f64
            / (2.0 * r as f64);
        let dz = (self.surface_height(x, z + r) - self.surface_height(x, z - r)) as f64
            / (2.0 * r as f64);
        let slope = (dx * dx + dz * dz).sqrt() as f32;
        let height = raw.height.round() as i32;
        let biome = if height >= self.config.snow_line_y {
            BiomeKind::AlpinePeak
        } else if slope > CLIFF_SLOPE {
            BiomeKind::Cliff
        } else if height <= self.config.sea_level {
            BiomeKind::Basin
        } else if raw.continent > HIGHLAND_CONTINENT {
            BiomeKind::Highland
        } else {
            BiomeKind::Lowland
        };
        ColumnSample {
            height,
            slope,
            ridge: raw.ridge,
            continent: raw.continent,
            erosion: raw.erosion,
            biome,
        }
    }

    /// Elevation & slope-aware surface material for one column.
    pub fn surface_material(&self, s: &ColumnSample) -> u16 {
        if s.height >= self.config.snow_line_y && s.slope <= CLIFF_SLOPE {
            SNOW
        } else if s.slope > CLIFF_SLOPE {
            CLIFF_ROCK
        } else if s.slope > SCREE_SLOPE {
            SAND
        } else if s.height <= self.config.sea_level + 2 {
            SAND
        } else {
            GRASS
        }
    }

    /// Material band just below the surface crust (rock mass under cliffs and
    /// snow, dirt under grass, sand under beaches).
    fn subsurface_material(surface: u16) -> u16 {
        match surface {
            GRASS => DIRT,
            SAND => SAND,
            _ => CLIFF_ROCK,
        }
    }

    /// `true` when 3D noise carves this cell out of a steep slope, leaving
    /// ledges and overhangs. Removal-only, so `height` stays a hard ceiling on
    /// solid cells and vertical air-chunk culling stays exact.
    fn carved(&self, x: i32, y: i32, z: i32, height: i32, slope: f32) -> bool {
        if !self.config.overhangs || slope <= CLIFF_SLOPE || height - y > OVERHANG_BAND {
            return false;
        }
        self.overhang.get([
            f64::from(x) * 0.05,
            f64::from(y) * 0.05,
            f64::from(z) * 0.05,
        ]) < -0.3
    }

    /// Conservative upper bound on any solid *or water* cell in chunk column
    /// `(cx, cz)`: the max surface height over a 5×5 grid across the chunk
    /// footprint plus a margin for between-sample error, floored at the sea
    /// line so water-filled chunks are never skipped. Cheap pre-check so
    /// streaming never spawns tasks for chunks strictly above the terrain.
    pub fn column_max_bound(&self, cx: i32, cz: i32) -> i32 {
        let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
        let mut max_h = self.config.min_height.max(self.config.sea_level);
        for i in 0..5 {
            for j in 0..5 {
                let x = origin.x + (i * (CHUNK_SIZE as i32 - 1)) / 4;
                let z = origin.z + (j * (CHUNK_SIZE as i32 - 1)) / 4;
                max_h = max_h.max(self.surface_height(x, z));
            }
        }
        (max_h + COLUMN_BOUND_MARGIN).min(self.config.max_height)
    }

    /// Flat 32³ cell array for the chunk at `coord`: solid up to the surface
    /// height with elevation & slope-aware strata (snow caps, exposed cliff
    /// rock, scree/beach sand, grass lowlands over dirt over stone), plus
    /// carved overhangs on steep slopes, plus [`WATER`] filling every column
    /// from its surface up to [`TerrainConfig::sea_level`] (basins become
    /// lakes; the sand-capped basin floor makes them read as shores). Returns
    /// `None` when the whole chunk sits above the local terrain *and* above
    /// sea level (sky chunk) so callers can skip allocation, insertion, and
    /// meshing entirely.
    ///
    /// One [`ColumnSample`] per `(lx, lz)` — 1,024 samples per chunk, not
    /// 32,768.
    pub fn generate_chunk_cells(&self, coord: IVec3) -> Option<Vec<CellData>> {
        let origin = coord * CHUNK_SIZE as i32;
        let bottom = coord.y * CHUNK_SIZE as i32;
        let sea = self.config.sea_level;
        let mut samples = vec![ColumnSample::default(); CHUNK_SIZE * CHUNK_SIZE];
        let mut max_h = i32::MIN;
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let s = self.sample_column(origin.x + lx, origin.z + lz);
                max_h = max_h.max(s.height);
                samples[lx as usize + lz as usize * CHUNK_SIZE] = s;
            }
        }
        // A chunk is empty only when no column reaches within 2 cells of its
        // bottom (the +2 margin ensures the smooth Surface Nets surface at
        // `h + 1.0` never gets clipped at a vertical chunk boundary like y=64)
        // *and* it sits above the waterline.
        if max_h + 2 < bottom && bottom > sea {
            return None;
        }
        let mut cells = vec![CellData::AIR; CHUNK_VOLUME];
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let s = &samples[lx as usize + lz as usize * CHUNK_SIZE];
                let h = s.height;
                if h >= bottom {
                    let top = h.min(bottom + CHUNK_SIZE as i32 - 1);
                    let surface = self.surface_material(s);
                    let band = Self::subsurface_material(surface);
                    for ly in bottom..=top {
                        if self.carved(origin.x + lx, ly, origin.z + lz, h, s.slope) {
                            continue;
                        }
                        let depth = h - ly;
                        let block_id = if depth == 0 {
                            surface
                        } else if depth <= 3 {
                            band
                        } else {
                            STONE
                        };
                        let i = Chunk::index(IVec3::new(lx, ly - bottom, lz));
                        cells[i] = CellData { block_id, size: 1, anchor_offset: 0 };
                    }
                }
                // Water: everything from the surface (or chunk bottom) up to
                // the sea line in a sub-sea column. Carved-out cells below the
                // surface stay air — water only sits above the heightmap.
                if h < sea {
                    let wtop = sea.min(bottom + CHUNK_SIZE as i32 - 1);
                    for ly in (h + 1).max(bottom)..=wtop {
                        let i = Chunk::index(IVec3::new(lx, ly - bottom, lz));
                        if cells[i].is_air() {
                            cells[i] = CellData { block_id: WATER, size: 1, anchor_offset: 0 };
                        }
                    }
                }
            }
        }
        Some(cells)
    }

    /// Path B: evaluate the heightmap directly at `level`'s macro resolution
    /// for the chunk at `coord`, instead of generating 32³ cells and throwing
    /// most away. One [`ColumnSample`] per macro-column (at its center),
    /// solid when the surface reaches the macro-cell's center — the bottom
    /// cell of the `cy = 0` chunk is always solid, so a ground column is
    /// never fully air where the Lod0 surface exists. Centering the test
    /// keeps the quantized surface height unbiased (±s/2); a bottom-edge test
    /// biases every ring upward by up to its step, and since coarser rings
    /// bias more, they would poke above the finer ring along the whole
    /// boundary (pale fogged slivers).
    ///
    /// The same strata rules as Lod0 pick the crust material (snow, cliff
    /// rock, sand, grass) at macro resolution, so distant peaks are white and
    /// distant cliffs are grey. Sub-sea columns fill with [`WATER`] macro-cells
    /// up to the sea line, mirroring [`Self::generate_chunk_cells`] so the
    /// distant ocean surface stays visible (and one merged quad) in every ring.
    /// Approximate column skylight is baked in while generating: air macro-cells
    /// and the topmost solid macro-cell of each column carry full skylight,
    /// water dims `-2` per macro-cell of depth like the Lod0 light, and deeper
    /// solids go dark.
    ///
    /// Returns `None` when the entire 32³ macro-volume is air (sky stacks),
    /// saving the mesh task and the render entity.
    pub fn generate_lod_chunk(&self, coord: IVec3, level: LodLevel) -> Option<LodChunk> {
        let origin = coord * CHUNK_SIZE as i32;
        let s = level.step() as i32;
        let dim = level.grid_dim();
        let sea = self.config.sea_level;
        let mut chunk = LodChunk::new(level);
        let mut any_filled = false;
        for gz in 0..dim as i32 {
            for gx in 0..dim as i32 {
                // Sample the heightmap once per macro-column, at its center.
                // The slope finite-difference radius matches the macro-cell
                // step so the crust material sees the slope at macro scale
                // (a per-column slope would scatter cliff speckles on hills).
                let wx = origin.x + gx * s + s / 2;
                let wz = origin.z + gz * s + s / 2;
                let sample = self.sample_column_at(wx, wz, s);
                let h = sample.height;
                let surface = self.surface_material(&sample);
                let band = Self::subsurface_material(surface);
                // Topmost macro-cell whose center sits at or below the sea
                // line: the coarse water surface of this column, if it is a
                // sub-sea column at all.
                let top_water = if h < sea {
                    (0..dim as i32)
                        .rev()
                        .find(|&gy| origin.y + gy * s + s / 2 <= sea)
                } else {
                    None
                };
                for gy in 0..dim as i32 {
                    let center = origin.y + gy * s + s / 2;
                    // Solid: the surface reaches this cell's center. The
                    // ground-floor bottom cell is always solid (terrain fills
                    // from y = 0), so a ground column is never empty.
                    let solid = h >= center || (coord.y == 0 && gy == 0);
                    let cell = if !solid {
                        if let Some(tw) = top_water {
                            if gy <= tw {
                                // Water column from the seabed up to the sea
                                // line; skylight dims 2 per macro-cell of
                                // depth, exactly like the Lod0 water light at
                                // 1-cell resolution.
                                any_filled = true;
                                let depth = (tw - gy + 1) as u8;
                                let sky = MAX_LIGHT.saturating_sub(2 * depth);
                                LodCell {
                                    block_id: WATER,
                                    light: crate::chunk::LightLevel::ZERO.with_skylight(sky).0,
                                }
                            } else {
                                // Above the coarse sea line: air, sky-exposed.
                                LodCell {
                                    block_id: 0,
                                    light: crate::chunk::LightLevel::FULL_SKY.0,
                                }
                            }
                        } else {
                            // Fully above the surface: air, fully sky-exposed.
                            LodCell {
                                block_id: 0,
                                light: crate::chunk::LightLevel::FULL_SKY.0,
                            }
                        }
                    } else {
                        any_filled = true;
                        // The topmost solid cell — surface reaches its center
                        // but not the next cell's — is the column's surface:
                        // strata crust + full sky, exactly like the Lod0
                        // crust. The cell just below keeps a band, stone
                        // deeper.
                        let at_surface = h < center + s;
                        let block_id = if at_surface {
                            surface
                        } else if h < center + 2 * s {
                            band
                        } else {
                            STONE
                        };
                        let sky = if at_surface { MAX_LIGHT } else { 0 };
                        LodCell {
                            block_id,
                            light: crate::chunk::LightLevel::ZERO.with_skylight(sky).0,
                        }
                    };
                    chunk.set(IVec3::new(gx, gy, gz), cell);
                }
            }
        }
        any_filled.then_some(chunk)
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Path B entry point: coarse terrain sample of `chunk_coord` at `level` for
/// a world seeded with `seed`, without ever materializing the Lod0 grid.
pub fn sample_terrain_lod(chunk_coord: IVec3, level: LodLevel, seed: u64) -> Option<LodChunk> {
    let config = TerrainConfig { seed: seed as u32, ..TerrainConfig::default() };
    config.generate_lod_chunk(chunk_coord, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen(seed: u32) -> TerrainGenerator {
        TerrainConfig { seed, ..TerrainConfig::default() }.generator()
    }

    #[test]
    fn generation_is_deterministic() {
        let a = TerrainConfig { seed: 42, ..TerrainConfig::default() }.generator();
        let b = TerrainConfig { seed: 42, ..TerrainConfig::default() }.generator();
        let c = TerrainConfig { seed: 43, ..TerrainConfig::default() }.generator();
        assert_eq!(a.generate_chunk_cells(IVec3::new(0, 0, 0)), b.generate_chunk_cells(IVec3::new(0, 0, 0)));
        assert_eq!(a.generate_lod_chunk(IVec3::new(2, 1, -3), LodLevel::Lod2).map(|c| c.cells),
                   b.generate_lod_chunk(IVec3::new(2, 1, -3), LodLevel::Lod2).map(|c| c.cells));
        // The height field itself must differ between seeds (chunk 0 can be
        // uniformly stone under either seed, so compare heights directly).
        let ha: Vec<i32> = (0..16).map(|x| a.surface_height(x, x * 3)).collect();
        let hc: Vec<i32> = (0..16).map(|x| c.surface_height(x, x * 3)).collect();
        assert_ne!(ha, hc, "different seeds must produce different height fields");
    }

    #[test]
    fn height_range_spans_mountains_and_valleys() {
        let g = gen(42);
        let (mut max_h, mut min_h) = (i32::MIN, i32::MAX);
        for x in (0..512).step_by(3) {
            for z in (0..512).step_by(3) {
                let h = g.surface_height(x, z);
                max_h = max_h.max(h);
                min_h = min_h.min(h);
            }
        }
        assert!(max_h > 120, "region must contain mountains, max height was {max_h}");
        assert!(min_h < g.config.sea_level, "region must contain sub-sea valleys, min was {min_h}");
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

    #[test]
    fn steep_slopes_expose_cliff_rock() {
        let g = gen(42);
        let mut steep = 0;
        for x in 0..256 {
            for z in 0..256 {
                let s = g.sample_column(x, z);
                if s.slope > CLIFF_SLOPE {
                    steep += 1;
                    assert_eq!(
                        g.surface_material(&s),
                        CLIFF_ROCK,
                        "steep column ({x},{z}) slope {} must be cliff rock",
                        s.slope
                    );
                }
            }
        }
        assert!(steep > 100, "dramatic terrain must produce steep slopes, got {steep}");
    }

    #[test]
    fn high_peaks_are_snow_capped() {
        let g = gen(42);
        let mut snowy = 0;
        for x in (0..512).step_by(2) {
            for z in (0..512).step_by(2) {
                let s = g.sample_column(x, z);
                if s.height >= g.config.snow_line_y && s.slope <= CLIFF_SLOPE {
                    snowy += 1;
                    assert_eq!(g.surface_material(&s), SNOW);
                }
            }
        }
        assert!(snowy > 0, "peaks above the snow line must carry snow caps");
    }

    #[test]
    fn sub_sea_columns_get_sand_beaches() {
        let g = gen(42);
        for x in 0..256 {
            for z in 0..256 {
                let s = g.sample_column(x, z);
                if s.height <= g.config.sea_level && s.slope <= SCREE_SLOPE {
                    assert_eq!(g.surface_material(&s), SAND, "sub-sea flat must be sand");
                }
            }
        }
    }

    #[test]
    fn columns_are_solid_up_to_surface_height() {
        // Overhang carving is removal-only: nothing above the surface height
        // is ever solid, and with carving off every column is solid up to it.
        // Above the surface sits air — or water, up to the sea line.
        let cfg = TerrainConfig { seed: 11, overhangs: false, ..TerrainConfig::default() };
        let g = cfg.generator();
        let coord = IVec3::new(2, 0, -1);
        let cells = g.generate_chunk_cells(coord).unwrap();
        let origin = coord * CHUNK_SIZE as i32;
        for lz in 0..CHUNK_SIZE as i32 {
            for lx in 0..CHUNK_SIZE as i32 {
                let h = g.surface_height(origin.x + lx, origin.z + lz);
                for ly in 0..CHUNK_SIZE as i32 {
                    let cell = cells[Chunk::index(IVec3::new(lx, ly, lz))];
                    if ly <= h {
                        assert!(!cell.is_air(), "({lx},{ly},{lz}) below surface must be solid");
                    } else if ly <= g.config.sea_level && h < g.config.sea_level {
                        assert_eq!(
                            cell.block_id,
                            WATER,
                            "({lx},{ly},{lz}) sub-sea column must hold water up to the sea line"
                        );
                    } else {
                        assert!(cell.is_air(), "({lx},{ly},{lz}) above surface must be air");
                    }
                }
            }
        }
    }

    #[test]
    fn sub_sea_chunks_fill_basins_with_water() {
        // Seed 42 has sub-sea valleys near the origin; a water-filled chunk
        // must appear in the first few chunk columns.
        let g = gen(42);
        let mut saw_water = false;
        for cz in -8..=8 {
            for cx in -8..=8 {
                for row in 0..3i32 {
                let coord = IVec3::new(cx, row, cz);
                let Some(cells) = g.generate_chunk_cells(coord) else { continue };
                if cells.iter().any(|c| c.block_id == WATER) {
                    saw_water = true;
                }
                // The topmost non-air cell of every column is either the
                // terrain surface or exactly the sea line — never a floating
                // water pocket above it.
                let origin = coord * CHUNK_SIZE as i32;
                for lz in 0..CHUNK_SIZE as i32 {
                    for lx in 0..CHUNK_SIZE as i32 {
                        let h = g.surface_height(origin.x + lx, origin.z + lz);
                        let top = (0..CHUNK_SIZE as i32)
                            .rev()
                            .find(|&ly| !cells[Chunk::index(IVec3::new(lx, ly, lz))].is_air());
                        if let Some(ly) = top {
                            let id = cells[Chunk::index(IVec3::new(lx, ly, lz))].block_id;
                            if id == WATER {
                                assert!(
                                    ly + origin.y <= g.config.sea_level,
                                    "water surface at/below sea level"
                                );
                                assert!(h < g.config.sea_level, "water only over sub-sea columns");
                            } else {
                                // Topmost is solid: nothing above it in the
                                // chunk may be water (no floating pockets).
                                for ly in (ly + 1)..CHUNK_SIZE as i32 {
                                    assert!(
                                        cells[Chunk::index(IVec3::new(lx, ly, lz))].is_air(),
                                        "no water above a solid column top"
                                    );
                                }
                            }
                        }
                    }
                }
                }
            }
        }
        assert!(saw_water, "seed 42 must contain water-filled chunks near the origin");
    }

    #[test]
    fn sky_chunk_skip_accounts_for_water() {
        // A chunk row is skipped only when it sits above every column's
        // surface *and* above the sea line. Verify the exact invariant over a
        // wide scan: every `None` must have bottom > max_h and bottom > sea,
        // and every fully-submerged row below sea must generate.
        let g = gen(42);
        for cz in -4..=4 {
            for cx in -4..=4 {
                let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
                let mut max_h = i32::MIN;
                for lz in 0..CHUNK_SIZE as i32 {
                    for lx in 0..CHUNK_SIZE as i32 {
                        max_h = max_h.max(g.surface_height(origin.x + lx, origin.z + lz));
                    }
                }
                for row in 0..3 {
                    let bottom = row * CHUNK_SIZE as i32;
                    let generated = g.generate_chunk_cells(IVec3::new(cx, row, cz));
                    if generated.is_none() {
                        assert!(
                            max_h < bottom && bottom > g.config.sea_level,
                            "({cx},{row},{cz}) skipped but bottom {bottom} <= max_h {max_h} or <= sea"
                        );
                    }
                    if max_h < bottom && bottom <= g.config.sea_level {
                        assert!(
                            generated.is_some(),
                            "({cx},{row},{cz}) fully-submerged row below sea must generate water"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn overhangs_never_add_cells_above_the_surface() {
        let g = gen(42);
        for cz in 0..3 {
            for cx in 0..3 {
                let coord = IVec3::new(cx, 0, cz);
                let cells = g.generate_chunk_cells(coord).unwrap();
                let origin = coord * CHUNK_SIZE as i32;
                for lz in 0..CHUNK_SIZE as i32 {
                    for lx in 0..CHUNK_SIZE as i32 {
                        let h = g.surface_height(origin.x + lx, origin.z + lz);
                        for ly in (h + 1)..CHUNK_SIZE as i32 {
                            let id = cells[Chunk::index(IVec3::new(lx, ly, lz))].block_id;
                            assert!(
                                crate::blocks::is_air(id) || crate::blocks::is_fluid(id),
                                "overhang carving must never raise the surface (got {id})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sky_chunks_are_skipped() {
        // max_height = 220 < 7 * 32 = 224: the top chunk row is pure sky.
        let g = gen(42);
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    g.generate_chunk_cells(IVec3::new(cx, 7, cz)).is_none(),
                    "chunk row above max_height must be AllAir"
                );
                for level in [LodLevel::Lod1, LodLevel::Lod3] {
                    assert!(
                        g.generate_lod_chunk(IVec3::new(cx, 7, cz), level).is_none(),
                        "{level:?} chunk row above max_height must be AllAir"
                    );
                }
            }
        }
    }

    #[test]
    fn column_max_bound_is_conservative() {
        let g = gen(42);
        for cz in -4..4 {
            for cx in -4..4 {
                let bound = g.column_max_bound(cx, cz);
                let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
                for lz in 0..CHUNK_SIZE as i32 {
                    for lx in 0..CHUNK_SIZE as i32 {
                        let h = g.surface_height(origin.x + lx, origin.z + lz);
                        assert!(h <= bound, "height {h} exceeded bound {bound} for column ({cx},{cz})");
                    }
                }
            }
        }
    }

    #[test]
    fn column_sample_biomes_are_consistent() {
        let g = gen(42);
        let mut seen = [false; 5];
        for x in (0..512).step_by(4) {
            for z in (0..512).step_by(4) {
                let s = g.sample_column(x, z);
                let idx = match s.biome {
                    BiomeKind::Basin => 0,
                    BiomeKind::Lowland => 1,
                    BiomeKind::Highland => 2,
                    BiomeKind::Cliff => 3,
                    BiomeKind::AlpinePeak => 4,
                };
                seen[idx] = true;
                if s.height >= g.config.snow_line_y {
                    assert_eq!(s.biome, BiomeKind::AlpinePeak);
                } else if s.slope > CLIFF_SLOPE {
                    assert_eq!(s.biome, BiomeKind::Cliff);
                }
            }
        }
        assert!(seen.iter().all(|s| *s), "dramatic terrain must produce every biome: {seen:?}");
    }

    // -- Coarse (LOD) sampling --------------------------------------------------

    #[test]
    fn lod_sampling_is_deterministic_and_matches_lod0_shape() {
        let cfg = TerrainConfig { seed: 11, ..TerrainConfig::default() };
        let coord = IVec3::new(3, 0, -2);
        let a = cfg.generate_lod_chunk(coord, LodLevel::Lod1).unwrap();
        let b = cfg.generate_lod_chunk(coord, LodLevel::Lod1).unwrap();
        assert_eq!(a.cells, b.cells);
        assert_eq!(sample_terrain_lod(coord, LodLevel::Lod1, 11).unwrap().cells, a.cells);

        // The coarse grid agrees with the Lod0 heightmap per macro-column:
        // every cell whose center is at or below the surface is solid (plus
        // the always-solid ground-floor bottom cell), everything above is air
        // — or water, up to the sea line.
        let g = cfg.generator();
        let origin = coord * CHUNK_SIZE as i32;
        let s = LodLevel::Lod1.step() as i32;
        let sea = cfg.sea_level;
        for gz in 0..a.dim as i32 {
            for gx in 0..a.dim as i32 {
                let h = g.surface_height(origin.x + gx * s + s / 2, origin.z + gz * s + s / 2);
                for gy in 0..a.dim as i32 {
                    let cell = a.get(IVec3::new(gx, gy, gz));
                    let center = origin.y + gy * s + s / 2;
                    if h < center && !(coord.y == 0 && gy == 0) {
                        if cell.block_id == crate::blocks::WATER {
                            assert!(center <= sea, "water only at or below the sea line");
                        } else {
                            assert!(cell.is_air(), "({gx},{gy},{gz}) above surface must be air");
                            assert_eq!(cell.skylight(), MAX_LIGHT, "air carries full skylight");
                        }
                    } else {
                        assert!(!cell.is_air(), "({gx},{gy},{gz}) below surface must be solid");
                    }
                }
                // No ground column is ever fully air while the surface exists
                // in it. When the surface lies inside this chunk, the topmost
                // non-air macro-cell is either the column's crust (strata
                // material at full sky) or the coarse water surface; when the
                // terrain continues into the chunk above, the topmost cell
                // here is buried band/stone/water instead.
                let top = (0..a.dim as i32)
                    .rev()
                    .find(|&gy| !a.get(IVec3::new(gx, gy, gz)).is_air());
                let gy = top.expect("column with a surface must have a solid macro-cell");
                let cell = a.get(IVec3::new(gx, gy, gz));
                assert!(
                    gy == 0 || origin.y + gy * s + s / 2 <= h || cell.block_id == crate::blocks::WATER,
                    "crust cell center must be at/below the surface (water surfaces float above it)"
                );
                if h < origin.y + CHUNK_SIZE as i32 {
                    if cell.block_id == crate::blocks::WATER {
                        assert!(h < sea, "water surface only over sub-sea columns");
                        assert!(cell.skylight() <= MAX_LIGHT - 2, "water surface dims skylight");
                    } else {
                        assert!(
                            matches!(cell.block_id, GRASS | SNOW | CLIFF_ROCK | SAND),
                            "surface macro-cell must keep a strata crust, got {}",
                            cell.block_id
                        );
                        assert_eq!(cell.skylight(), MAX_LIGHT);
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_crust_is_strata_at_every_level() {
        // The surface/material tests inside `generate_lod_chunk` must stay
        // consistent with its solidity test at *every* step size and at every
        // vertical chunk of the stack: a surface test tuned for Lod1 silently
        // gave Lod2/Lod3 columns a dirt crust (red speckles across the
        // distant terrain) while Lod1 tests passed. For each macro-column the
        // crust must live in the chunk that contains the surface height.
        let g = gen(11);
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            let s = level.step() as i32;
            for cz in -4..4 {
                for cx in -4..4 {
                    let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
                    for gz in 0..level.grid_dim() as i32 {
                        for gx in 0..level.grid_dim() as i32 {
                            let h = g.surface_height(origin.x + gx * s + s / 2, origin.z + gz * s + s / 2);
                            // The crust sits on the topmost solid macro-cell:
                            // the largest macro center at or below the surface.
                            let top_center = (h - s / 2).div_euclid(s) * s + s / 2;
                            let cy = top_center.div_euclid(CHUNK_SIZE as i32);
                            let chunk = g
                                .generate_lod_chunk(IVec3::new(cx, cy, cz), level)
                                .expect("chunk containing the surface has terrain");
                            let top = (0..chunk.dim as i32)
                                .rev()
                                .find(|&gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air());
                            let cell = chunk.get(IVec3::new(gx, top.unwrap(), gz));
                            assert!(
                                matches!(cell.block_id, GRASS | SNOW | CLIFF_ROCK | SAND | WATER)
                                    && !(cell.block_id == WATER && h >= g.config.sea_level),
                                "{level:?} ({cx},{cy},{cz}) column ({gx},{gz}) lost its strata crust (got {})",
                                cell.block_id
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_ground_columns_never_punch_holes() {
        // Valleys clamped near min_height used to fall below the lowest
        // macro-cell *center* at Lod2/Lod3, leaving fully-air macro-columns —
        // black holes punched through the distant terrain. Only the ground
        // floor (`cy = 0`) guarantees a solid bottom cell; upper stacks are
        // allowed (and expected) to be air where the surface does not reach.
        let g = gen(5);
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            for cz in -6..6 {
                for cx in -6..6 {
                    let coord = IVec3::new(cx, 0, cz);
                    let chunk = g.generate_lod_chunk(coord, level).unwrap();
                    for gz in 0..chunk.dim as i32 {
                        for gx in 0..chunk.dim as i32 {
                            let solid = (0..chunk.dim as i32)
                                .any(|gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air());
                            assert!(
                                solid,
                                "{level:?} ground column ({gx},{gz}) of {coord:?} is fully air"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn coarse_silhouette_matches_lod0_at_peaks() {
        // The topmost solid macro-cell of the coarse chunk containing a
        // column's surface must sit within one macro-cell of the Lod0 surface
        // height — distant mountains keep the same silhouette as up close
        // (±s/2 centering bias).
        let g = gen(42);
        let level = LodLevel::Lod1;
        let s = level.step() as i32;
        let mut checked_peaks = 0;
        for cz in -4..4 {
            for cx in -4..4 {
                let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
                for gz in 0..level.grid_dim() as i32 {
                    for gx in 0..level.grid_dim() as i32 {
                        let wx = origin.x + gx * s + s / 2;
                        let wz = origin.z + gz * s + s / 2;
                        let h = g.surface_height(wx, wz);
                        if h < 120 {
                            continue; // only mountain peaks
                        }
                        checked_peaks += 1;
                        // The crust sits on the largest macro center at or
                        // below the surface, possibly in the chunk below the
                        // one containing `h` itself.
                        let top_center = (h - s / 2).div_euclid(s) * s + s / 2;
                        let cy = top_center.div_euclid(CHUNK_SIZE as i32);
                        let chunk = g.generate_lod_chunk(IVec3::new(cx, cy, cz), level).unwrap();
                        let top = (0..chunk.dim as i32)
                            .rev()
                            .find(|&gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air())
                            .unwrap();
                        let center = cy * CHUNK_SIZE as i32 + top * s + s / 2;
                        assert_eq!(
                            center, top_center,
                            "coarse top must be the largest macro center at/below the surface"
                        );
                        assert!(
                            (center - h).abs() <= s,
                            "peak silhouette drifted: lod top center {center}, lod0 height {h}"
                        );
                    }
                }
            }
        }
        assert!(checked_peaks > 0, "seed 42 must contain peaks above 120 near the origin");
    }

    #[test]
    fn lod_sub_sea_columns_carry_water() {
        // Deep-ocean macro-columns (surface well below the sea line) must
        // carry WATER macro-cells up to the sea line at every coarse level:
        // in the chunk holding the coarse sea surface, the topmost non-air
        // macro-cell of the column is water, at or below the sea line, with
        // the Lod0-style surface light (15 - 2).
        let g = gen(42);
        let sea = g.config.sea_level;
        let mut saw_water = 0;
        for level in [LodLevel::Lod1, LodLevel::Lod2, LodLevel::Lod3] {
            let s = level.step() as i32;
            // Largest macro-cell center at or below the sea line.
            let ws = sea - (sea - s / 2).rem_euclid(s);
            let cy = ws.div_euclid(CHUNK_SIZE as i32);
            for cz in -4..4 {
                for cx in -4..4 {
                    let origin = IVec3::new(cx, 0, cz) * CHUNK_SIZE as i32;
                    for gz in 0..level.grid_dim() as i32 {
                        for gx in 0..level.grid_dim() as i32 {
                            let h = g.surface_height(origin.x + gx * s + s / 2, origin.z + gz * s + s / 2);
                            // Only columns deep enough that the coarse sea
                            // surface sits clearly above the terrain.
                            if h > sea - 2 * s {
                                continue;
                            }
                            let chunk = g
                                .generate_lod_chunk(IVec3::new(cx, cy, cz), level)
                                .unwrap();
                            let top = (0..chunk.dim as i32)
                                .rev()
                                .find(|&gy| !chunk.get(IVec3::new(gx, gy, gz)).is_air())
                                .expect("sub-sea column carries water in the sea-surface chunk");
                            let cell = chunk.get(IVec3::new(gx, top, gz));
                            assert_eq!(
                                cell.block_id, WATER,
                                "{level:?} deep column ({gx},{gz}) of ({cx},{cy},{cz}) must surface in water"
                            );
                            let center = cy * CHUNK_SIZE as i32 + top * s + s / 2;
                            assert!(center <= sea, "water surface at/below the sea line");
                            assert_eq!(cell.skylight(), MAX_LIGHT - 2, "water surface light");
                            saw_water += 1;
                        }
                    }
                }
            }
        }
        assert!(saw_water > 0, "seed 42 must contain deep sub-sea columns near the origin");
    }

    #[test]
    fn lod_sampling_covers_every_level() {
        let cfg = TerrainConfig { seed: 3, ..TerrainConfig::default() };
        for level in LodLevel::ALL {
            if level == LodLevel::Lod0 {
                continue;
            }
            let chunk = cfg.generate_lod_chunk(IVec3::new(-1, 0, 5), level).unwrap();
            assert_eq!(chunk.dim, level.grid_dim());
            assert_eq!(chunk.cells.len(), level.grid_dim().pow(3));
            assert!(
                chunk.cells.iter().any(|c| !c.is_air()),
                "{level:?} chunk must contain terrain"
            );
        }
    }
}

