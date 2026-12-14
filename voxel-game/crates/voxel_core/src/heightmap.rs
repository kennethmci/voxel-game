//! Baked 1km × 1km island heightmap and CDLOD quadtree selection.
//!
//! Pure `voxel_core`: generates a deterministic `1025 × 1025` height, normal,
//! and cavity-AO field from [`TerrainConfig`] with a smooth ocean island
//! falloff around `[-512, +512]²`, plus CPU quadtree patch selection for
//! GPU-displaced CDLOD terrain rendering.

use glam::{Vec2, Vec3};
use noise::{NoiseFn, Perlin};

use crate::terrain::{TerrainConfig, TerrainGenerator};

/// World-space side length of the terrain map in meters (`1024 m`).
pub const TERRAIN_SIZE: usize = 1024;
/// Half-extent of the terrain map (`[-512.0, +512.0]` on X and Z).
pub const TERRAIN_HALF: f32 = 512.0;
/// Heightmap grid dimension (`1025 × 1025` vertices at 1 m spacing).
pub const HEIGHTMAP_DIM: usize = TERRAIN_SIZE + 1;
/// Highest CDLOD quadtree level (`5` = `1024 m` root covering `32 m × 2^5`).
pub const CDLOD_MAX_LEVEL: u8 = 5;
/// Base node side length at CDLOD level 0 (`32 m`).
pub const CDLOD_LEAF_SIZE: f32 = 32.0;
/// Minimum allowed CDLOD range (`> 64 * sqrt(2) = 90.51 m`) guaranteeing that
/// adjacent patches never differ by more than 1 LOD level.
pub const MIN_CDLOD_BASE_RANGE: f32 = 96.0;

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Baked 1 m resolution heightmap, smooth normals, and cavity AO for the
/// bounded 1km × 1km island world.
pub struct TerrainHeightmap {
    pub seed: u32,
    pub sea_level: f32,
    pub snow_line_y: f32,
    pub min_height: f32,
    pub max_height: f32,
    heights: Vec<f32>,
    normals: Vec<[f32; 3]>,
    ao: Vec<f32>,
}

/// Raycast hit against the continuous heightmap surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainHit {
    pub t: f32,
    pub pos: Vec3,
    pub normal: Vec3,
}

/// One selected CDLOD quadtree patch to render on the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdlodPatch {
    pub origin_x: f32,
    pub origin_z: f32,
    pub size: f32,
    pub level: u8,
    pub min_y: f32,
    pub max_y: f32,
}

/// Bottom-up min/max height bounds for every CDLOD quadtree level `0..=5`,
/// used for tight per-patch frustum culling AABBs on the GPU patch pool.
pub struct QuadtreeBounds {
    /// `levels[L]` has `(1 << (5 - L))²` `[min_y, max_y]` entries.
    levels: Vec<Vec<[f32; 2]>>,
}

impl QuadtreeBounds {
    /// Builds the 6-level quadtree bounds pyramid from `heightmap`.
    pub fn from_heightmap(heightmap: &TerrainHeightmap) -> Self {
        let leaf_dim = 1usize << CDLOD_MAX_LEVEL; // 32
        let cell_span = TERRAIN_SIZE / leaf_dim; // 32 m
        let mut level0 = vec![[f32::INFINITY, f32::NEG_INFINITY]; leaf_dim * leaf_dim];

        for nz in 0..leaf_dim {
            for nx in 0..leaf_dim {
                let x0 = nx * cell_span;
                let z0 = nz * cell_span;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for dz in 0..=cell_span {
                    let row = (z0 + dz) * HEIGHTMAP_DIM;
                    for dx in 0..=cell_span {
                        let h = heightmap.heights[row + x0 + dx];
                        min_y = min_y.min(h);
                        max_y = max_y.max(h);
                    }
                }
                level0[nz * leaf_dim + nx] = [min_y, max_y];
            }
        }

        let mut levels = Vec::with_capacity(CDLOD_MAX_LEVEL as usize + 1);
        levels.push(level0);

        for l in 1..=CDLOD_MAX_LEVEL as usize {
            let prev = &levels[l - 1];
            let prev_dim = 1usize << (CDLOD_MAX_LEVEL as usize - (l - 1));
            let cur_dim = prev_dim / 2;
            let mut cur = vec![[0.0f32; 2]; cur_dim * cur_dim];
            for nz in 0..cur_dim {
                for nx in 0..cur_dim {
                    let px = nx * 2;
                    let pz = nz * 2;
                    let c00 = prev[pz * prev_dim + px];
                    let c10 = prev[pz * prev_dim + px + 1];
                    let c01 = prev[(pz + 1) * prev_dim + px];
                    let c11 = prev[(pz + 1) * prev_dim + px + 1];
                    cur[nz * cur_dim + nx] = [
                        c00[0].min(c10[0]).min(c01[0]).min(c11[0]),
                        c00[1].max(c10[1]).max(c01[1]).max(c11[1]),
                    ];
                }
            }
            levels.push(cur);
        }

        Self { levels }
    }

    #[inline]
    pub fn node_bounds(&self, level: u8, nx: usize, nz: usize) -> [f32; 2] {
        let dim = 1usize << (CDLOD_MAX_LEVEL - level);
        self.levels[level as usize][nz * dim + nx]
    }
}

impl TerrainHeightmap {
    /// Generates the full `1025 × 1025` island heightmap, normals, and AO
    /// in parallel from `config`.
    pub fn from_config(config: &TerrainConfig) -> Self {
        let gen = TerrainGenerator::new(config.clone());
        let coast_noise = Perlin::new(config.seed.wrapping_add(0x4F1B_BCDA));
        let sea_level = config.sea_level as f32;
        let snow_line_y = config.snow_line_y as f32;
        let min_height = config.min_height as f32;
        let max_height = config.max_height as f32;
        let sea_floor = (sea_level - 22.0).max(min_height);

        let total = HEIGHTMAP_DIM * HEIGHTMAP_DIM;
        let mut heights = vec![0.0f32; total];

        let workers = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        let rows_per_band = HEIGHTMAP_DIM.div_ceil(workers);

        std::thread::scope(|s| {
            for (band_idx, chunk) in heights.chunks_mut(rows_per_band * HEIGHTMAP_DIM).enumerate() {
                let z_start = band_idx * rows_per_band;
                let gen_ref = &gen;
                let coast_ref = &coast_noise;
                s.spawn(move || {
                    let band_rows = chunk.len() / HEIGHTMAP_DIM;
                    for dz in 0..band_rows {
                        let iz = z_start + dz;
                        let z = -TERRAIN_HALF + iz as f32;
                        let nz = z / TERRAIN_HALF;
                        let row = &mut chunk[dz * HEIGHTMAP_DIM..(dz + 1) * HEIGHTMAP_DIM];
                        for (ix, slot) in row.iter_mut().enumerate() {
                            let x = -TERRAIN_HALF + ix as f32;
                            let nx = x / TERRAIN_HALF;

                            let d_rad = (nx * nx + nz * nz).sqrt();
                            let d_box = nx.abs().max(nz.abs());
                            let r_base = d_rad * 0.78 + d_box * 0.22;
                            let c_warp = coast_ref
                                .get([f64::from(x) * 0.0045, f64::from(z) * 0.0045])
                                as f32
                                * 0.08;
                            let r_warped = r_base + c_warp;

                            // Smooth island shore falloff, forced completely below
                            // sea level before the 4 square map borders.
                            let island_mask = 1.0 - smoothstep_f32(0.62, 0.90, r_warped);
                            let box_clamp = 1.0 - smoothstep_f32(0.88, 0.96, d_box);
                            let edge_mask = island_mask * box_clamp;

                            let raw_h = gen_ref.surface_height_f32(x, z);
                            let interior_mask = 1.0 - smoothstep_f32(0.25, 0.90, r_warped);
                            let mut lifted_h = raw_h + 14.0 * interior_mask;

                            // Keep the spawn clearing around (0, 0) safely above water.
                            let spawn_keep = 1.0 - smoothstep_f32(0.06, 0.14, d_rad);
                            if spawn_keep > 0.0 {
                                let dry_floor = (sea_level + 7.0).min(max_height);
                                lifted_h = lifted_h.max(lerp_f32(lifted_h, dry_floor, spawn_keep));
                            }

                            *slot = lerp_f32(sea_floor, lifted_h, edge_mask)
                                .clamp(min_height, max_height);
                        }
                    }
                });
            }
        });

        let mut normals = vec![[0.0f32, 1.0, 0.0]; total];
        let mut ao = vec![1.0f32; total];
        let heights_ref = &heights;

        std::thread::scope(|s| {
            let n_chunks = normals.chunks_mut(rows_per_band * HEIGHTMAP_DIM);
            let a_chunks = ao.chunks_mut(rows_per_band * HEIGHTMAP_DIM);
            for (band_idx, (n_chunk, a_chunk)) in n_chunks.zip(a_chunks).enumerate() {
                let z_start = band_idx * rows_per_band;
                s.spawn(move || {
                    let band_rows = n_chunk.len() / HEIGHTMAP_DIM;
                    let max_i = (HEIGHTMAP_DIM - 1) as isize;
                    let sample = |ix: isize, iz: isize| -> f32 {
                        let cx = ix.clamp(0, max_i) as usize;
                        let cz = iz.clamp(0, max_i) as usize;
                        heights_ref[cz * HEIGHTMAP_DIM + cx]
                    };
                    for dz in 0..band_rows {
                        let iz = (z_start + dz) as isize;
                        let n_row = &mut n_chunk[dz * HEIGHTMAP_DIM..(dz + 1) * HEIGHTMAP_DIM];
                        let a_row = &mut a_chunk[dz * HEIGHTMAP_DIM..(dz + 1) * HEIGHTMAP_DIM];
                        for ix in 0..HEIGHTMAP_DIM as isize {
                            let h_c = sample(ix, iz);
                            let dx = sample(ix + 1, iz) - sample(ix - 1, iz);
                            let dz_h = sample(ix, iz + 1) - sample(ix, iz - 1);
                            let n = Vec3::new(-dx, 2.0, -dz_h).normalize();
                            n_row[ix as usize] = [n.x, n.y, n.z];

                            // Cavity / horizon AO from 4-way rings at 4 m and 12 m.
                            let avg4 = 0.25
                                * (sample(ix + 4, iz)
                                    + sample(ix - 4, iz)
                                    + sample(ix, iz + 4)
                                    + sample(ix, iz - 4));
                            let avg12 = 0.25
                                * (sample(ix + 12, iz)
                                    + sample(ix - 12, iz)
                                    + sample(ix, iz + 12)
                                    + sample(ix, iz - 12));
                            let occ4 = ((avg4 - h_c) / 8.0).clamp(0.0, 1.0);
                            let occ12 = ((avg12 - h_c) / 22.0).clamp(0.0, 1.0);
                            let ao_val = (1.0 - (occ4 * 0.28 + occ12 * 0.22)).clamp(0.55, 1.0);
                            a_row[ix as usize] = ao_val;
                        }
                    }
                });
            }
        });

        Self {
            seed: config.seed,
            sea_level,
            snow_line_y,
            min_height,
            max_height,
            heights,
            normals,
            ao,
        }
    }

    #[inline]
    pub fn raw_heights(&self) -> &[f32] {
        &self.heights
    }

    #[inline]
    pub fn in_bounds(&self, x: f32, z: f32) -> bool {
        x.abs() <= TERRAIN_HALF && z.abs() <= TERRAIN_HALF
    }

    /// Exact bilinear terrain height at `(x, z)` clamped to `[-512, +512]²`.
    /// Matches the GPU `sample_height_bilinear` 4-tap `textureLoad` formula bit-for-bit.
    #[inline]
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let fx = (x + TERRAIN_HALF).clamp(0.0, TERRAIN_SIZE as f32);
        let fz = (z + TERRAIN_HALF).clamp(0.0, TERRAIN_SIZE as f32);
        let ix0 = (fx.floor() as usize).min(HEIGHTMAP_DIM - 2);
        let iz0 = (fz.floor() as usize).min(HEIGHTMAP_DIM - 2);
        let tx = fx - ix0 as f32;
        let tz = fz - iz0 as f32;
        let row0 = iz0 * HEIGHTMAP_DIM;
        let row1 = (iz0 + 1) * HEIGHTMAP_DIM;
        let h00 = self.heights[row0 + ix0];
        let h10 = self.heights[row0 + ix0 + 1];
        let h01 = self.heights[row1 + ix0];
        let h11 = self.heights[row1 + ix0 + 1];
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * tz
    }

    /// Bilinear interpolated smooth unit surface normal at `(x, z)`.
    #[inline]
    pub fn normal_at(&self, x: f32, z: f32) -> Vec3 {
        let fx = (x + TERRAIN_HALF).clamp(0.0, TERRAIN_SIZE as f32);
        let fz = (z + TERRAIN_HALF).clamp(0.0, TERRAIN_SIZE as f32);
        let ix0 = (fx.floor() as usize).min(HEIGHTMAP_DIM - 2);
        let iz0 = (fz.floor() as usize).min(HEIGHTMAP_DIM - 2);
        let tx = fx - ix0 as f32;
        let tz = fz - iz0 as f32;
        let row0 = iz0 * HEIGHTMAP_DIM;
        let row1 = (iz0 + 1) * HEIGHTMAP_DIM;
        let n00 = Vec3::from_array(self.normals[row0 + ix0]);
        let n10 = Vec3::from_array(self.normals[row0 + ix0 + 1]);
        let n01 = Vec3::from_array(self.normals[row1 + ix0]);
        let n11 = Vec3::from_array(self.normals[row1 + ix0 + 1]);
        let nx0 = n00.lerp(n10, tx);
        let nx1 = n01.lerp(n11, tx);
        nx0.lerp(nx1, tz).try_normalize().unwrap_or(Vec3::Y)
    }

    /// Approximate terrain slope (`tan(theta)`) at `(x, z)`.
    #[inline]
    pub fn slope_at(&self, x: f32, z: f32) -> f32 {
        let n = self.normal_at(x, z);
        (1.0 - n.y * n.y).max(0.0).sqrt() / n.y.max(0.05)
    }

    /// Raymarch + binary refinement against the continuous heightmap surface.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TerrainHit> {
        let dir = dir.try_normalize()?;
        if max_dist <= 0.0 {
            return None;
        }
        let step = 0.25f32;
        let mut t_prev = 0.0f32;
        let mut was_above = {
            let p = origin;
            self.in_bounds(p.x, p.z) && p.y > self.height_at(p.x, p.z)
        };
        let mut t = step;
        while t <= max_dist + step {
            let tc = t.min(max_dist);
            let p = origin + dir * tc;
            if self.in_bounds(p.x, p.z) {
                let h = self.height_at(p.x, p.z);
                if p.y <= h && was_above {
                    let mut lo = t_prev;
                    let mut hi = tc;
                    for _ in 0..6 {
                        let mid = 0.5 * (lo + hi);
                        let pm = origin + dir * mid;
                        if pm.y > self.height_at(pm.x, pm.z) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let t_hit = 0.5 * (lo + hi);
                    let pos = origin + dir * t_hit;
                    let normal = self.normal_at(pos.x, pos.z);
                    return Some(TerrainHit { t: t_hit, pos, normal });
                }
                was_above = p.y > h;
            } else {
                was_above = false;
            }
            if tc >= max_dist {
                break;
            }
            t_prev = tc;
            t += step;
        }
        None
    }

    /// Packs the `1025 × 1025` height array into little-endian `R32Float` bytes.
    pub fn pack_height_r32f_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.heights.len() * 4);
        for &h in &self.heights {
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        bytes
    }

    /// Packs the `1025 × 1025` normal + AO arrays into `Rgba8Unorm` bytes.
    pub fn pack_normal_ao_rgba8(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.normals.len() * 4);
        for (n, &ao) in self.normals.iter().zip(&self.ao) {
            let r = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let a = (ao.clamp(0.0, 1.0) * 255.0).round() as u8;
            bytes.push(r);
            bytes.push(g);
            bytes.push(b);
            bytes.push(a);
        }
        bytes
    }

    /// Selects the CDLOD quadtree patches covering the entire `1024 × 1024`
    /// island around `cam_xz`. Clamps `base_range >= 96.0` so neighboring
    /// patches never differ by more than 1 LOD level.
    pub fn select_cdlod_patches(
        &self,
        bounds: &QuadtreeBounds,
        cam_xz: Vec2,
        base_range: f32,
    ) -> Vec<CdlodPatch> {
        let range = base_range.max(MIN_CDLOD_BASE_RANGE);
        let mut out = Vec::with_capacity(128);
        self.select_node(bounds, CDLOD_MAX_LEVEL, 0, 0, cam_xz, range, &mut out);
        out
    }

    fn select_node(
        &self,
        bounds: &QuadtreeBounds,
        level: u8,
        nx: usize,
        nz: usize,
        cam_xz: Vec2,
        base_range: f32,
        out: &mut Vec<CdlodPatch>,
    ) {
        let size = CDLOD_LEAF_SIZE * (1u32 << level) as f32;
        let origin_x = -TERRAIN_HALF + nx as f32 * size;
        let origin_z = -TERRAIN_HALF + nz as f32 * size;

        if level == 0 {
            let [min_y, max_y] = bounds.node_bounds(level, nx, nz);
            out.push(CdlodPatch { origin_x, origin_z, size, level, min_y, max_y });
            return;
        }

        let bmin = Vec2::new(origin_x, origin_z);
        let bmax = Vec2::new(origin_x + size, origin_z + size);
        let closest = cam_xz.clamp(bmin, bmax);
        let dist_xz = (cam_xz - closest).length();
        let switch_dist = base_range * (1u32 << (level - 1)) as f32;

        if dist_xz > switch_dist {
            let [min_y, max_y] = bounds.node_bounds(level, nx, nz);
            out.push(CdlodPatch { origin_x, origin_z, size, level, min_y, max_y });
        } else {
            let child_level = level - 1;
            for dz in 0..2 {
                for dx in 0..2 {
                    self.select_node(
                        bounds,
                        child_level,
                        nx * 2 + dx,
                        nz * 2 + dz,
                        cam_xz,
                        base_range,
                        out,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_heightmap(seed: u32) -> TerrainHeightmap {
        TerrainHeightmap::from_config(&TerrainConfig { seed, ..TerrainConfig::default() })
    }

    #[test]
    fn heightmap_is_deterministic() {
        let a = test_heightmap(42);
        let b = test_heightmap(42);
        let c = test_heightmap(99);
        assert_eq!(a.heights, b.heights);
        assert_eq!(a.normals, b.normals);
        assert_ne!(a.heights, c.heights);
    }

    #[test]
    fn island_borders_are_submerged_and_origin_is_dry() {
        let hm = test_heightmap(0);
        let max_border = hm.sea_level - 5.0;
        for i in 0..HEIGHTMAP_DIM {
            assert!(hm.heights[i] < max_border, "north border above sea");
            assert!(
                hm.heights[(HEIGHTMAP_DIM - 1) * HEIGHTMAP_DIM + i] < max_border,
                "south border above sea"
            );
            assert!(hm.heights[i * HEIGHTMAP_DIM] < max_border, "west border above sea");
            assert!(
                hm.heights[i * HEIGHTMAP_DIM + HEIGHTMAP_DIM - 1] < max_border,
                "east border above sea"
            );
        }
        assert!(
            hm.height_at(0.5, 0.5) > hm.sea_level + 1.0,
            "origin spawn area must stay dry"
        );
    }

    #[test]
    fn bilinear_height_matches_grid_and_midpoints() {
        let hm = test_heightmap(7);
        let ix = 512usize;
        let iz = 512usize;
        let x = -TERRAIN_HALF + ix as f32;
        let z = -TERRAIN_HALF + iz as f32;
        assert!((hm.height_at(x, z) - hm.heights[iz * HEIGHTMAP_DIM + ix]).abs() < 1e-5);

        let mid = hm.height_at(x + 0.5, z + 0.5);
        let expected = 0.25
            * (hm.heights[iz * HEIGHTMAP_DIM + ix]
                + hm.heights[iz * HEIGHTMAP_DIM + ix + 1]
                + hm.heights[(iz + 1) * HEIGHTMAP_DIM + ix]
                + hm.heights[(iz + 1) * HEIGHTMAP_DIM + ix + 1]);
        assert!((mid - expected).abs() < 1e-4);
    }

    #[test]
    fn raycast_hits_surface_accurately_and_misses_sky() {
        let hm = test_heightmap(13);
        let ground = hm.height_at(12.3, -18.7);
        let origin = Vec3::new(12.3, ground + 8.0, -18.7);
        let hit = hm.raycast(origin, Vec3::NEG_Y, 20.0).expect("downward ray must hit");
        assert!((hit.t - 8.0).abs() < 0.02, "t={} expected 8.0", hit.t);
        assert!((hit.pos.y - ground).abs() < 0.02);

        assert!(hm.raycast(origin, Vec3::Y, 50.0).is_none(), "upward ray must miss");
    }

    #[test]
    fn cdlod_covers_entire_map_with_max_one_level_delta() {
        let hm = test_heightmap(0);
        let bounds = QuadtreeBounds::from_heightmap(&hm);
        let cameras = [
            Vec2::ZERO,
            Vec2::new(120.0, -240.0),
            Vec2::new(-500.0, 500.0),
            Vec2::new(512.0, 512.0),
        ];
        for cam in cameras {
            let patches = hm.select_cdlod_patches(&bounds, cam, 96.0);
            let total_area: f32 = patches.iter().map(|p| p.size * p.size).sum();
            assert!(
                (total_area - (TERRAIN_SIZE * TERRAIN_SIZE) as f32).abs() < 1e-3,
                "area mismatch: {total_area}"
            );
            for (i, a) in patches.iter().enumerate() {
                assert!(a.min_y <= a.max_y);
                for b in &patches[i + 1..] {
                    let ax0 = a.origin_x;
                    let ax1 = a.origin_x + a.size;
                    let az0 = a.origin_z;
                    let az1 = a.origin_z + a.size;
                    let bx0 = b.origin_x;
                    let bx1 = b.origin_x + b.size;
                    let bz0 = b.origin_z;
                    let bz1 = b.origin_z + b.size;
                    // No interior overlap.
                    let overlap_x = ax0 < bx1 && bx0 < ax1;
                    let overlap_z = az0 < bz1 && bz0 < az1;
                    assert!(!(overlap_x && overlap_z), "overlapping patches {a:?} and {b:?}");
                    // Touching (shared edge or corner) implies |level_a - level_b| <= 1.
                    let touch_x = ax0 <= bx1 && bx0 <= ax1;
                    let touch_z = az0 <= bz1 && bz0 <= az1;
                    if touch_x && touch_z {
                        let diff = (a.level as i32 - b.level as i32).abs();
                        assert!(diff <= 1, "LOD jump > 1 between {a:?} and {b:?}");
                    }
                }
            }
        }
    }
}
