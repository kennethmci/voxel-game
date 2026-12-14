//! Simplified high-performance island vegetation for the 1km × 1km map.
//!
//! Pure `voxel_core`: places trees deterministically across a bounded
//! [`TerrainHeightmap`] and bakes them into two static LOD meshes per `128 m × 128 m`
//! sector:
//! - Near 3D low-poly trees (`sprite_id = 0`) with tapered 6-sided trunks and
//!   stylized canopy geometry.
//! - Far 2D crossed-card billboards (`sprite_id = 10..=12`, 4 triangles/tree)
//!   matching `textures::veg_sprite_texture_array` layers `9..=11`.
//!
//! Grass is fully GPU-driven around the camera in `grass_gpu.rs` + `grass_gpu.wesl`.

use std::f32::consts::{PI, TAU};

use glam::Vec3;

use crate::heightmap::{TerrainHeightmap, TERRAIN_HALF, TERRAIN_SIZE};

/// Vegetation quality presets — the settings-screen seam (`--veg-quality`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VegQuality {
    Low,
    Medium,
    High,
}

impl VegQuality {
    /// Distance (meters) within which sectors render full 3D trees instead of
    /// 2D crossed-card billboards.
    pub const fn tree_3d_distance(self) -> f32 {
        match self {
            Self::Low => 140.0,
            Self::Medium => 220.0,
            Self::High => 320.0,
        }
    }

    /// World-space radius (meters) of the GPU-driven grass disk around the camera.
    pub const fn grass_radius(self) -> f32 {
        match self {
            Self::Low => 36.0,
            Self::Medium => 52.0,
            Self::High => 68.0,
        }
    }

    /// Grid spacing (meters) between GPU grass tuft candidates.
    pub const fn grass_spacing(self) -> f32 {
        match self {
            Self::Low => 0.85,
            Self::Medium => 0.70,
            Self::High => 0.58,
        }
    }

    /// Spawn probability multiplier `[0, 1]` evaluated by the GPU grass shader.
    pub const fn grass_density(self) -> f32 {
        match self {
            Self::Low => 0.60,
            Self::Medium => 0.80,
            Self::High => 1.0,
        }
    }

    /// Parse `--veg-quality low|medium|high`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Number of static tree sectors along each horizontal axis (`8 × 8 = 64`
/// sectors of `128 m × 128 m` covering `[-512, +512]²`).
pub const TREE_SECTOR_GRID: usize = 8;
/// Edge length of one static tree sector in meters.
pub const TREE_SECTOR_SIZE: f32 = TERRAIN_SIZE as f32 / TREE_SECTOR_GRID as f32;

/// Tree species placed on the island.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeSpecies {
    Oak,
    Pine,
    Birch,
}

/// One placed tree instance on the 1km island.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeInstance {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub scale: f32,
    pub species: TreeSpecies,
    /// Subtle brightness/hue multiplier around `1.0`.
    pub tint: f32,
}

/// Trunk cylinder collider used for player movement collision and ambient FX.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeCollider {
    pub x: f32,
    pub z: f32,
    pub y_min: f32,
    pub y_max: f32,
    pub radius: f32,
}

/// Flat indexed mesh buffers matching `VegetationMaterial` vertex layout.
#[derive(Clone, Debug, Default)]
pub struct VegMeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub light: Vec<[f32; 4]>,
    pub tint: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl VegMeshData {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

// -- Deterministic hash & noise ------------------------------------------------

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_cell(seed: u32, ix: i32, iz: i32, salt: u32) -> u64 {
    mix64(
        (ix as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (iz as u32 as u64).rotate_left(32).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (seed as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ (salt as u64).wrapping_mul(0x27D4_EB2F_1656_67C5),
    )
}

#[inline]
fn unit(h: u64) -> f32 {
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

fn value_noise(seed: u32, x: f32, z: f32, scale: f32, salt: u32) -> f32 {
    let gx = (x / scale).floor();
    let gz = (z / scale).floor();
    let fx = x / scale - gx;
    let fz = z / scale - gz;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sz = fz * fz * (3.0 - 2.0 * fz);
    let lat = |ix: f32, iz: f32| unit(hash_cell(seed, ix as i32, iz as i32, salt));
    let a = lat(gx, gz);
    let b = lat(gx + 1.0, gz);
    let c = lat(gx, gz + 1.0);
    let d = lat(gx + 1.0, gz + 1.0);
    (a * (1.0 - sx) + b * sx) * (1.0 - sz) + (c * (1.0 - sx) + d * sx) * sz
}

// -- Placement & Colliders -----------------------------------------------------

/// Sector grid index `(sx, sz)` in `0..TREE_SECTOR_GRID` for world `(x, z)`.
#[inline]
pub fn tree_sector(x: f32, z: f32) -> (usize, usize) {
    let sx = ((x + TERRAIN_HALF) / TREE_SECTOR_SIZE)
        .floor()
        .clamp(0.0, (TREE_SECTOR_GRID - 1) as f32) as usize;
    let sz = ((z + TERRAIN_HALF) / TREE_SECTOR_SIZE)
        .floor()
        .clamp(0.0, (TREE_SECTOR_GRID - 1) as f32) as usize;
    (sx, sz)
}

/// Trunk collider for one placed tree.
#[inline]
pub fn tree_collider(t: &TreeInstance) -> TreeCollider {
    let (radius, height) = match t.species {
        TreeSpecies::Oak => (0.38 * t.scale, 4.2 * t.scale),
        TreeSpecies::Pine => (0.30 * t.scale, 5.5 * t.scale),
        TreeSpecies::Birch => (0.24 * t.scale, 4.5 * t.scale),
    };
    TreeCollider {
        x: t.x,
        z: t.z,
        y_min: t.y - 0.5,
        y_max: t.y + height,
        radius,
    }
}

/// True when axis-aligned player box `[min, max]` intersects any tree trunk.
pub fn aabb_collides_trees(min: [f32; 3], max: [f32; 3], cols: &[TreeCollider]) -> bool {
    for c in cols {
        if max[1] <= c.y_min || min[1] >= c.y_max {
            continue;
        }
        let cx = c.x.clamp(min[0], max[0]);
        let cz = c.z.clamp(min[2], max[2]);
        let dx = c.x - cx;
        let dz = c.z - cz;
        if dx * dx + dz * dz <= c.radius * c.radius {
            return true;
        }
    }
    false
}

/// Deterministically places stylized forest groves and scattered trees across the
/// `[-504, +504]²` dry region of `heightmap`.
pub fn place_island_trees(heightmap: &TerrainHeightmap, seed: u32) -> Vec<TreeInstance> {
    const CELL: f32 = 8.0;
    let half_cells = 63i32; // [-504, +504]
    let min_y = heightmap.sea_level + 3.2;
    let max_y = heightmap.snow_line_y - 20.0;
    let mut out = Vec::with_capacity(3800);

    for gz in -half_cells..half_cells {
        for gx in -half_cells..half_cells {
            let h0 = hash_cell(seed, gx, gz, 0x51A7);
            let h1 = mix64(h0 ^ 0xA5A5_5A5A);

            let x = (gx as f32 + 0.15 + unit(h0) * 0.70) * CELL;
            let z = (gz as f32 + 0.15 + unit(h1) * 0.70) * CELL;

            // Keep spawn clearing open around (0, 0).
            if x * x + z * z < 100.0 {
                continue;
            }
            if !heightmap.in_bounds(x, z) {
                continue;
            }

            let y = heightmap.height_at(x, z);
            if y <= min_y || y >= max_y {
                continue;
            }
            let normal = heightmap.normal_at(x, z);
            if normal.y <= 0.80 {
                continue;
            }

            // Low-frequency grove mask: clusters dense woods with open meadows.
            let grove = value_noise(seed, x, z, 72.0, 0x101) * 0.65
                + value_noise(seed, x, z, 28.0, 0x202) * 0.35;
            let prob = if grove > 0.56 {
                0.68
            } else if grove > 0.42 {
                0.24
            } else {
                0.03
            };
            let h2 = mix64(h1 ^ 0x3C6E_F372);
            if unit(h2) >= prob {
                continue;
            }

            let elev_t = ((y - heightmap.sea_level) / (max_y - heightmap.sea_level).max(1.0))
                .clamp(0.0, 1.0);
            let biome_n = value_noise(seed, x, z, 95.0, 0x303);
            let species = if elev_t > 0.48 || (elev_t > 0.28 && biome_n > 0.52) {
                TreeSpecies::Pine
            } else if biome_n < 0.30 {
                TreeSpecies::Birch
            } else {
                TreeSpecies::Oak
            };

            let h3 = mix64(h2 ^ 0xBB67_AE85);
            let yaw = unit(h3) * TAU;
            let scale = 0.85 + unit(mix64(h3)) * 0.45;
            let tint = 0.86 + unit(mix64(h3 ^ 0x510E_527F)) * 0.28;

            out.push(TreeInstance { x, y, z, yaw, scale, species, tint });
        }
    }
    out
}

// -- Low-poly 3D + 2D Billboard Mesh Builder -----------------------------------

fn push_prism(
    mesh: &mut VegMeshData,
    base: Vec3,
    yaw: f32,
    sides: usize,
    r_bot: f32,
    r_top: f32,
    h_bot: f32,
    h_top: f32,
    rgb_bot: [f32; 3],
    rgb_top: [f32; 3],
    sway_bot: f32,
    sway_top: f32,
    tree_base_y: f32,
) {
    let base_idx = mesh.positions.len() as u32;
    let ring = |i: usize, r: f32, y: f32| -> Vec3 {
        let a = yaw + (i as f32 / sides as f32) * TAU;
        Vec3::new(base.x + a.cos() * r, base.y + y, base.z + a.sin() * r)
    };
    for i in 0..sides {
        let b0 = ring(i, r_bot, h_bot);
        let b1 = ring((i + 1) % sides, r_bot, h_bot);
        let t1 = ring((i + 1) % sides, r_top, h_top);
        let t0 = ring(i, r_top, h_top);
        let n = (b1 - b0).cross(t0 - b0).try_normalize().unwrap_or(Vec3::Y);
        let idx = base_idx + (i * 4) as u32;
        for (p, rgb, sway) in [
            (b0, rgb_bot, sway_bot),
            (b1, rgb_bot, sway_bot),
            (t1, rgb_top, sway_top),
            (t0, rgb_top, sway_top),
        ] {
            mesh.positions.push(p.to_array());
            mesh.normals.push(n.to_array());
            mesh.light.push([1.0, 0.0, sway, 0.0]);
            mesh.tint.push([rgb[0], rgb[1], rgb[2], (p.y - tree_base_y).max(0.0)]);
            mesh.uvs.push([0.0, 0.0]);
        }
        mesh.indices.extend_from_slice(&[idx, idx + 2, idx + 1, idx, idx + 3, idx + 2]);
    }
    // Top cap when r_top > 0.01
    if r_top > 0.01 {
        let cap_idx = mesh.positions.len() as u32;
        let center = Vec3::new(base.x, base.y + h_top + 0.06, base.z);
        mesh.positions.push(center.to_array());
        mesh.normals.push([0.0, 1.0, 0.0]);
        mesh.light.push([1.0, 0.0, sway_top, 0.0]);
        mesh.tint.push([rgb_top[0], rgb_top[1], rgb_top[2], (center.y - tree_base_y).max(0.0)]);
        mesh.uvs.push([0.0, 0.0]);
        for i in 0..sides {
            let p = ring(i, r_top, h_top);
            mesh.positions.push(p.to_array());
            mesh.normals.push([0.0, 1.0, 0.0]);
            mesh.light.push([1.0, 0.0, sway_top, 0.0]);
            mesh.tint.push([rgb_top[0], rgb_top[1], rgb_top[2], (p.y - tree_base_y).max(0.0)]);
            mesh.uvs.push([0.0, 0.0]);
        }
        for i in 0..sides {
            let next = (i + 1) % sides;
            mesh.indices.extend_from_slice(&[cap_idx, cap_idx + 1 + next as u32, cap_idx + 1 + i as u32]);
        }
    }
}

fn push_crown_poly(
    mesh: &mut VegMeshData,
    center: Vec3,
    rx: f32,
    ry: f32,
    yaw: f32,
    rgb_dark: [f32; 3],
    rgb_light: [f32; 3],
    sway: f32,
    tree_base_y: f32,
) {
    // Low-poly 3-ring bipyramid/sphere (~24 tris) with rich faceted normals.
    const SEG: usize = 6;
    let ring = |i: usize, r: f32, y: f32| -> Vec3 {
        let a = yaw + (i as f32 / SEG as f32) * TAU;
        Vec3::new(center.x + a.cos() * r, center.y + y, center.z + a.sin() * r)
    };
    let top = Vec3::new(center.x, center.y + ry, center.z);
    let bot = Vec3::new(center.x, center.y - ry * 0.72, center.z);
    let mid_hi_r = rx * 0.88;
    let mid_lo_r = rx;
    let y_hi = ry * 0.38;
    let y_lo = -ry * 0.25;

    let mut add_tri = |a: Vec3, b: Vec3, c: Vec3, ca: [f32; 3], cb: [f32; 3], cc: [f32; 3], sa: f32, sb: f32, sc: f32| {
        let n = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Y);
        let idx = mesh.positions.len() as u32;
        for (p, col, sw) in [(a, ca, sa), (b, cb, sb), (c, cc, sc)] {
            mesh.positions.push(p.to_array());
            mesh.normals.push(n.to_array());
            mesh.light.push([1.0, 0.0, sw, 0.0]);
            mesh.tint.push([col[0], col[1], col[2], (p.y - tree_base_y).max(0.0)]);
            mesh.uvs.push([0.0, 0.0]);
        }
        mesh.indices.extend_from_slice(&[idx, idx + 1, idx + 2]);
    };

    let rgb_mid = [
        0.5 * (rgb_dark[0] + rgb_light[0]),
        0.5 * (rgb_dark[1] + rgb_light[1]),
        0.5 * (rgb_dark[2] + rgb_light[2]),
    ];

    for i in 0..SEG {
        let j = (i + 1) % SEG;
        let hi0 = ring(i, mid_hi_r, y_hi);
        let hi1 = ring(j, mid_hi_r, y_hi);
        let lo0 = ring(i, mid_lo_r, y_lo);
        let lo1 = ring(j, mid_lo_r, y_lo);

        // Upper cap
        add_tri(top, hi1, hi0, rgb_light, rgb_mid, rgb_mid, sway, sway * 0.8, sway * 0.8);
        // Middle band
        add_tri(hi0, hi1, lo1, rgb_mid, rgb_mid, rgb_dark, sway * 0.8, sway * 0.8, sway * 0.55);
        add_tri(hi0, lo1, lo0, rgb_mid, rgb_dark, rgb_dark, sway * 0.8, sway * 0.55, sway * 0.55);
        // Lower cap
        add_tri(lo0, lo1, bot, rgb_dark, rgb_dark, rgb_dark, sway * 0.55, sway * 0.55, sway * 0.35);
    }
}

fn push_tree_3d(mesh: &mut VegMeshData, t: &TreeInstance) {
    let base = Vec3::new(t.x, t.y, t.z);
    let s = t.scale;
    let k = t.tint;
    let scale_rgb = |c: [f32; 3]| [c[0] * k, c[1] * k, c[2] * k];

    match t.species {
        TreeSpecies::Oak => {
            let bark_b = scale_rgb([0.24, 0.16, 0.09]);
            let bark_t = scale_rgb([0.30, 0.20, 0.12]);
            // Trunk sunk -0.4 m so slopes never expose root bottoms.
            push_prism(mesh, base, t.yaw, 6, 0.36 * s, 0.24 * s, -0.4, 3.8 * s, bark_b, bark_t, 0.0, 0.0, t.y);
            let leaf_d = scale_rgb([0.15, 0.34, 0.11]);
            let leaf_l = scale_rgb([0.26, 0.52, 0.18]);
            push_crown_poly(
                mesh,
                base + Vec3::new(0.0, 4.9 * s, 0.0),
                2.5 * s,
                1.9 * s,
                t.yaw,
                leaf_d,
                leaf_l,
                0.65,
                t.y,
            );
            let ox = t.yaw.cos() * 1.15 * s;
            let oz = t.yaw.sin() * 1.15 * s;
            push_crown_poly(
                mesh,
                base + Vec3::new(ox, 4.2 * s, oz),
                1.7 * s,
                1.35 * s,
                t.yaw + 0.7,
                leaf_d,
                leaf_l,
                0.75,
                t.y,
            );
            push_crown_poly(
                mesh,
                base + Vec3::new(-ox * 0.8, 5.7 * s, -oz * 0.8),
                1.5 * s,
                1.2 * s,
                t.yaw + 1.9,
                leaf_d,
                leaf_l,
                0.85,
                t.y,
            );
        }
        TreeSpecies::Pine => {
            let bark_b = scale_rgb([0.19, 0.12, 0.08]);
            let bark_t = scale_rgb([0.24, 0.16, 0.10]);
            push_prism(mesh, base, t.yaw, 6, 0.30 * s, 0.12 * s, -0.4, 5.2 * s, bark_b, bark_t, 0.0, 0.0, t.y);
            let pine_d = scale_rgb([0.09, 0.25, 0.13]);
            let pine_l = scale_rgb([0.17, 0.40, 0.21]);
            for &(h0, h1, r0, r1, sw) in &[
                (2.2, 4.6, 2.25, 0.40, 0.40),
                (3.9, 6.4, 1.75, 0.30, 0.62),
                (5.6, 8.2, 1.15, 0.04, 0.85),
            ] {
                push_prism(
                    mesh,
                    base,
                    t.yaw + h0 * 0.35,
                    6,
                    r0 * s,
                    r1 * s,
                    h0 * s,
                    h1 * s,
                    pine_d,
                    pine_l,
                    sw * 0.45,
                    sw,
                    t.y,
                );
            }
        }
        TreeSpecies::Birch => {
            let bark_b = scale_rgb([0.46, 0.45, 0.41]);
            let bark_t = scale_rgb([0.62, 0.61, 0.57]);
            push_prism(mesh, base, t.yaw, 6, 0.22 * s, 0.13 * s, -0.4, 4.8 * s, bark_b, bark_t, 0.0, 0.0, t.y);
            let birch_d = scale_rgb([0.22, 0.39, 0.13]);
            let birch_l = scale_rgb([0.38, 0.58, 0.22]);
            push_crown_poly(
                mesh,
                base + Vec3::new(0.0, 5.2 * s, 0.0),
                1.85 * s,
                1.5 * s,
                t.yaw,
                birch_d,
                birch_l,
                0.70,
                t.y,
            );
            push_crown_poly(
                mesh,
                base + Vec3::new(t.yaw.sin() * 0.65 * s, 6.4 * s, t.yaw.cos() * 0.65 * s),
                1.3 * s,
                1.1 * s,
                t.yaw + 1.1,
                birch_d,
                birch_l,
                0.88,
                t.y,
            );
        }
    }
}

fn push_tree_billboard(mesh: &mut VegMeshData, t: &TreeInstance) {
    let (half_w, height, sprite_id) = match t.species {
        TreeSpecies::Oak => (2.8 * t.scale, 7.2 * t.scale, 10.0f32),
        TreeSpecies::Pine => (2.4 * t.scale, 8.6 * t.scale, 11.0f32),
        TreeSpecies::Birch => (2.1 * t.scale, 7.6 * t.scale, 12.0f32),
    };
    let k = (t.tint * 0.96).clamp(0.75, 1.15);
    let y0 = t.y - 0.35;
    let y1 = t.y + height;

    for angle in [t.yaw, t.yaw + PI * 0.5] {
        let dx = angle.cos() * half_w;
        let dz = angle.sin() * half_w;
        // Normal points upward-tilted so sky/sun shading blends cleanly with terrain.
        let n = [0.0, 0.86, 0.51];
        let base = mesh.positions.len() as u32;
        let verts = [
            ([t.x - dx, y0, t.z - dz], [0.0, 1.0], 0.0f32, 0.0f32),
            ([t.x + dx, y0, t.z + dz], [1.0, 1.0], 0.0f32, 0.0f32),
            ([t.x + dx, y1, t.z + dz], [1.0, 0.0], 0.35f32, height),
            ([t.x - dx, y1, t.z - dz], [0.0, 0.0], 0.35f32, height),
        ];
        for (pos, uv, sway, h_rel) in verts {
            mesh.positions.push(pos);
            mesh.normals.push(n);
            mesh.light.push([1.0, 0.0, sway, sprite_id]);
            mesh.tint.push([k, k, k, h_rel]);
            mesh.uvs.push(uv);
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Builds the `(near_3d, far_billboard)` mesh pair for one sector's trees.
pub fn build_tree_sector_meshes(
    trees: &[TreeInstance],
) -> (Option<VegMeshData>, Option<VegMeshData>) {
    if trees.is_empty() {
        return (None, None);
    }
    let mut near = VegMeshData::default();
    let mut far = VegMeshData::default();
    for t in trees {
        push_tree_3d(&mut near, t);
        push_tree_billboard(&mut far, t);
    }
    (
        (!near.is_empty()).then_some(near),
        (!far.is_empty()).then_some(far),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::TerrainConfig;

    #[test]
    fn island_trees_are_deterministic_dry_and_avoid_spawn() {
        let hm = TerrainHeightmap::from_config(&TerrainConfig { seed: 42, ..TerrainConfig::default() });
        let a = place_island_trees(&hm, 42);
        let b = place_island_trees(&hm, 42);
        assert_eq!(a, b);
        assert!(a.len() > 200, "island should host a forest, got {}", a.len());
        for t in &a {
            assert!(hm.in_bounds(t.x, t.z));
            assert!(t.x * t.x + t.z * t.z >= 100.0, "spawn clearing violated");
            assert!(t.y > hm.sea_level + 3.0);
            assert!(t.y < hm.snow_line_y - 19.0);
            assert!(hm.normal_at(t.x, t.z).y > 0.78);
        }
    }

    #[test]
    fn sector_meshes_build_valid_3d_and_billboard_geometry() {
        let trees = [
            TreeInstance { x: 10.0, y: 60.0, z: 10.0, yaw: 0.2, scale: 1.0, species: TreeSpecies::Oak, tint: 1.0 },
            TreeInstance { x: 18.0, y: 72.0, z: 14.0, yaw: 1.1, scale: 1.1, species: TreeSpecies::Pine, tint: 0.95 },
            TreeInstance { x: 25.0, y: 62.0, z: 22.0, yaw: 2.3, scale: 0.9, species: TreeSpecies::Birch, tint: 1.02 },
        ];
        let (near, far) = build_tree_sector_meshes(&trees);
        let near = near.expect("near 3D mesh must exist");
        let far = far.expect("far billboard mesh must exist");
        assert!(near.indices.len() > far.indices.len());
        assert_eq!(far.indices.len(), 3 * 12, "4 tris (12 indices) per tree billboard");
        for &idx in &near.indices {
            assert!((idx as usize) < near.positions.len());
        }
        for &idx in &far.indices {
            assert!((idx as usize) < far.positions.len());
        }
        assert!(near.light.iter().all(|l| l[3] == 0.0));
        assert!(far.light.iter().all(|l| l[3] >= 10.0 && l[3] <= 12.0));
    }

    #[test]
    fn tree_colliders_detect_trunk_overlap() {
        let t = TreeInstance { x: 10.5, y: 20.0, z: 10.5, yaw: 0.0, scale: 1.0, species: TreeSpecies::Oak, tint: 1.0 };
        let col = tree_collider(&t);
        assert!(aabb_collides_trees([10.0, 20.0, 10.0], [10.6, 21.8, 10.6], &[col]));
        assert!(!aabb_collides_trees([12.0, 20.0, 10.0], [12.6, 21.8, 10.6], &[col]));
        assert!(!aabb_collides_trees([10.2, 30.0, 10.2], [10.8, 31.8, 10.8], &[col]));
    }
}
