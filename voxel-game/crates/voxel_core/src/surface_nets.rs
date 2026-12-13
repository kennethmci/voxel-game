//! 3D Surface Nets smooth terrain mesher for `voxel_core`.
//!
//! Generates watertight, smooth-normal, multi-material terrain meshes from
//! either:
//! - a [`PaddedChunk`] + optional [`TerrainGenerator`] (`Lod0` at `1.0 m`, or
//!   `Lod0-Near` at `0.5 m` with deterministic 3D rock/soil micro-detail), or
//! - a coarse [`LodLevel`] + [`TerrainGenerator`] (`Lod1`–`Lod3` at `2/4/8 m`)
//!   with downward border skirts on sides bordering finer rings.
//!
//! Every vertex on a shared chunk boundary is computed from the exact same
//! 8 corner samples and central-difference neighborhood on both adjacent
//! chunks, guaranteeing zero cracks and zero normal seams across chunk borders.

use glam::{IVec3, Vec3};

use crate::blocks;
use crate::chunk::MAX_LIGHT;
use crate::lod::LodLevel;
use crate::mesher::PaddedChunk;
use crate::terrain::TerrainGenerator;
use crate::types::{BlockId, FaceDir, CHUNK_SIZE, PADDED_SIZE};

/// One vertex of a smooth Surface Nets terrain mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothVertex {
    /// Local position in chunk space (`[0..32]` with minor seam overhang).
    pub position: [f32; 3],
    /// Unit smooth outward normal derived from the scalar field gradient.
    pub normal: [f32; 3],
    /// Baked lighting: `[skylight * ao, blocklight * ao, face_shade, ao]`.
    pub color: [f32; 4],
    /// Up to 4 dominant natural material block IDs (sorted by weight descending).
    pub mat_ids: [u8; 4],
    /// Normalized material blend weights (sum = 1.0) for height-blended triplanar splatting.
    pub mat_weights: [f32; 4],
}

/// Output of the smooth terrain mesher (pure data, zero Bevy dependencies).
#[derive(Clone, Debug, Default)]
pub struct SmoothMesh {
    pub vertices: Vec<SmoothVertex>,
    pub indices: Vec<u32>,
}

impl SmoothMesh {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }
}

/// The 8 corners of a unit dual cell.
const CUBE_CORNERS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// The 12 edges of a unit cube as pairs of indices into [`CUBE_CORNERS`].
const CUBE_EDGES: [[usize; 2]; 12] = [
    [0, 1], [2, 3], [4, 5], [6, 7], // X-parallel
    [0, 2], [1, 3], [4, 6], [5, 7], // Y-parallel
    [0, 4], [1, 5], [2, 6], [3, 7], // Z-parallel
];

/// Horizontal border side indices matching `lod_manager::SIDE_DELTAS`:
/// `0: +X, 1: -X, 2: +Z, 3: -Z`.
#[inline]
fn face_shade_from_normal(n: Vec3) -> f32 {
    // Smooth continuous equivalent of the voxel mesher's directional face shade:
    // top = 1.0, sides = 0.72..0.82, underside = 0.50.
    let up = n.y.clamp(-1.0, 1.0);
    if up >= 0.0 {
        0.78 + 0.22 * up
    } else {
        0.78 + 0.28 * up
    }
}

/// Meshes a `Lod0` (or `Lod0-Near`) chunk's natural terrain using 3D Surface
/// Nets.
///
/// * `step`: grid spacing in world units (`1.0` for standard `Lod0`, `0.5` for
///   high-detail `Lod0-Near`).
/// * `micro_detail`: amplitude of deterministic 3D high-frequency rock/soil
///   displacement in world units (`0.0` at `1.0 m`, `~0.14` at `0.5 m`).
/// * `generator`: when `Some`, unmodified terrain uses the continuous
///   procedural heightmap SDF (silky-smooth slopes with zero 1 m terracing),
///   automatically blending to blurred voxel occupancy wherever the player has
///   mined or placed blocks. When `None` (unit tests / custom worlds), derives
///   the scalar field purely from blurred `PaddedChunk` occupancy.
pub fn mesh_smooth_chunk(
    coord: IVec3,
    padded: &PaddedChunk,
    generator: Option<&TerrainGenerator>,
    step: f32,
    micro_detail: f32,
) -> SmoothMesh {
    let n = ((CHUNK_SIZE as f32) / step).round() as usize;
    let s = n + 4; // grid coords g in -1..=(n + 2), mapped to idx = g + 1
    let stride_y = s;
    let stride_z = s * s;
    let vol = s * s * s;
    let origin = (coord * CHUNK_SIZE as i32).as_vec3();

    let mut dens = vec![1.0f32; vol];
    let mut mats = vec![blocks::STONE as u8; vol];

    // Pre-sample procedural 2D column height + material once per (gx, gz) column.
    let mut col_h = vec![0.0f32; s * s];
    let mut col_m = vec![blocks::GRASS as u8; s * s];
    if let Some(gen) = generator {
        let slope_r = step.max(1.0);
        for gz_i in 0..s {
            let wz = origin.z + (gz_i as i32 - 1) as f32 * step;
            for gx_i in 0..s {
                let wx = origin.x + (gx_i as i32 - 1) as f32 * step;
                let (h, m) = gen.surface_height_and_material_f32(wx, wz, slope_r);
                col_h[gx_i + gz_i * s] = h;
                col_m[gx_i + gz_i * s] = m as u8;
            }
        }
    }

    // Track whether any voxel cell disagrees with the procedural SDF (player
    // edits or carved overhangs). Only when edits exist do we run a local
    // smoothing pass over the edited region.
    let mut edited_mask = vec![false; vol];
    let mut any_edited = false;

    for gz_i in 0..s {
        let local_z = (gz_i as i32 - 1) as f32 * step;
        let wz = origin.z + local_z;
        for gy_i in 0..s {
            let local_y = (gy_i as i32 - 1) as f32 * step;
            let wy = origin.y + local_y;
            let base_idx = gy_i * stride_y + gz_i * stride_z;
            for gx_i in 0..s {
                let local_x = (gx_i as i32 - 1) as f32 * step;
                let wx = origin.x + local_x;
                let idx = base_idx + gx_i;

                // Map local float position into PaddedChunk cell coordinates (+1 halo offset).
                let px = (local_x.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);
                let py = (local_y.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);
                let pz = (local_z.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);
                let cell = padded.get(IVec3::new(px, py, pz));
                let voxel_smooth_solid =
                    blocks::is_smooth_terrain(cell.block_id) && cell.size == 1;

                if let Some(gen) = generator {
                    let h = col_h[gx_i + gz_i * s];
                    let mut d = wy - (h + 0.5);
                    if micro_detail > 0.001 && d.abs() < 2.5 {
                        // Deterministic high-frequency rock/soil micro-crags
                        // (kept subtle on meadows, slightly richer on rock/cliffs).
                        let m_id = col_m[gx_i + gz_i * s] as u16;
                        let gain = if m_id == blocks::CLIFF_ROCK || m_id == blocks::STONE {
                            micro_detail * 1.35
                        } else {
                            micro_detail * 0.65
                        };
                        d += gen.micro_detail_3d(wx, wy, wz) * gain;
                    }
                    // Only compare against the voxel grid when the sample lies
                    // inside loaded chunk memory (never treat an unloaded
                    // Lod0/Lod1 boundary halo as "mined air").
                    let lx_i = local_x.floor() as i32;
                    let ly_i = local_y.floor() as i32;
                    let lz_i = local_z.floor() as i32;
                    let cs = CHUNK_SIZE as i32;
                    let in_loaded_halo = (lx_i >= 0 || (lx_i == -1 && padded.has_neighbor(FaceDir::Nx)))
                        && (lx_i < cs || (lx_i == cs && padded.has_neighbor(FaceDir::Px)))
                        && (ly_i >= 0 || (ly_i == -1 && padded.has_neighbor(FaceDir::Ny)))
                        && (ly_i < cs || (ly_i == cs && padded.has_neighbor(FaceDir::Py)))
                        && (lz_i >= 0 || (lz_i == -1 && padded.has_neighbor(FaceDir::Nz)))
                        && (lz_i < cs || (lz_i == cs && padded.has_neighbor(FaceDir::Pz)));
                    let proc_solid = d < 0.0;
                    if in_loaded_halo && voxel_smooth_solid != proc_solid {
                        let cell_center_d = (local_y.floor() + 0.5 + origin.y) - (h + 0.5);
                        if (voxel_smooth_solid && cell_center_d > 0.65)
                            || (!voxel_smooth_solid && cell_center_d < -0.65)
                        {
                            d = if voxel_smooth_solid { -1.0 } else { 1.0 };
                            edited_mask[idx] = true;
                            any_edited = true;
                        }
                    }
                    dens[idx] = d;
                    mats[idx] = if voxel_smooth_solid {
                        cell.block_id as u8
                    } else {
                        col_m[gx_i + gz_i * s]
                    };
                } else {
                    dens[idx] = if voxel_smooth_solid { -1.0 } else { 1.0 };
                    mats[idx] = if voxel_smooth_solid {
                        cell.block_id as u8
                    } else {
                        blocks::STONE as u8
                    };
                }
            }
        }
    }

    // Smooth binary occupancy transitions: full-grid blur when there is no
    // procedural generator, or localized blur around edited/overhang regions
    // when a generator is present.
    if generator.is_none() {
        blur_3d_inplace(&mut dens, s);
    } else if any_edited {
        blur_edited_regions(&mut dens, &edited_mask, s);
    }

    extract_surface_nets(
        n,
        s,
        step,
        &dens,
        &mats,
        |local_pos, normal| sample_padded_light(padded, local_pos, normal),
        [false; 4],
    )
}

/// Meshes a coarse LOD chunk (`Lod1`–`Lod3`) smoothly using 3D Surface Nets
/// directly from `generator`'s continuous heightfield, with downward border
/// skirts on sides facing finer rings (`skirts`: `+X, -X, +Z, -Z`).
pub fn mesh_smooth_lod(
    coord: IVec3,
    level: LodLevel,
    generator: &TerrainGenerator,
    skirts: [bool; 4],
) -> SmoothMesh {
    let step = level.step() as f32;
    let n = CHUNK_SIZE / level.step();
    let s = n + 4;
    let stride_y = s;
    let stride_z = s * s;
    let vol = s * s * s;
    let origin = (coord * CHUNK_SIZE as i32).as_vec3();

    let mut dens = vec![1.0f32; vol];
    let mut mats = vec![blocks::GRASS as u8; vol];

    // Quick vertical AABB check: if the entire column range is far above or far
    // below this chunk's Y span, skip allocation/extraction immediately.
    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    let mut col_h = vec![0.0f32; s * s];
    let mut col_m = vec![blocks::GRASS as u8; s * s];

    for gz_i in 0..s {
        let wz = origin.z + (gz_i as i32 - 1) as f32 * step;
        for gx_i in 0..s {
            let wx = origin.x + (gx_i as i32 - 1) as f32 * step;
            let (h, m) = generator.surface_height_and_material_f32(wx, wz, step);
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            col_h[gx_i + gz_i * s] = h;
            col_m[gx_i + gz_i * s] = m as u8;
        }
    }

    let y_lo = origin.y - step;
    let y_hi = origin.y + (n as f32 + 2.0) * step;
    if max_h + 1.0 < y_lo || min_h - 1.0 > y_hi {
        return SmoothMesh::default();
    }

    let sea = generator.config.sea_level as f32;
    for gz_i in 0..s {
        for gy_i in 0..s {
            let wy = origin.y + (gy_i as i32 - 1) as f32 * step;
            let base_idx = gy_i * stride_y + gz_i * stride_z;
            for gx_i in 0..s {
                let h = col_h[gx_i + gz_i * s];
                let idx = base_idx + gx_i;
                dens[idx] = wy - (h + 0.5);
                mats[idx] = col_m[gx_i + gz_i * s];
            }
        }
    }

    extract_surface_nets(
        n,
        s,
        step,
        &dens,
        &mats,
        |local_pos, normal| {
            // Coarse LOD lighting: open sky above sea level, attenuated skylight
            // under water (matching Lod0's `-2/cell` depth darkening).
            let wy = origin.y + local_pos.y;
            let sky = if wy < sea {
                let depth = (sea - wy).max(0.0);
                (1.0 - depth * (2.0 / 15.0)).clamp(0.12, 1.0)
            } else {
                1.0
            };
            let shade = face_shade_from_normal(normal);
            [sky, 0.0, shade, 1.0]
        },
        skirts,
    )
}

/// Core 3D Surface Nets extraction over a `(n + 4)³` scalar density field.
fn extract_surface_nets<F>(
    n: usize,
    s: usize,
    step: f32,
    dens: &[f32],
    mats: &[u8],
    light_at: F,
    skirts: [bool; 4],
) -> SmoothMesh
where
    F: Fn(Vec3, Vec3) -> [f32; 4],
{
    let stride_y = s;
    let stride_z = s * s;
    let idx_of = |x: usize, y: usize, z: usize| -> usize { x + y * stride_y + z * stride_z };

    // Dual cells cover `0..=n` on each axis (`cells_dim = n + 1`), storing
    // `u32::MAX` for cells without a sign change.
    let cdim = n + 1;
    let mut cell_vert = vec![u32::MAX; cdim * cdim * cdim];
    let cidx_of = |cx: usize, cy: usize, cz: usize| -> usize { cx + cy * cdim + cz * cdim * cdim };

    let mut mesh = SmoothMesh::default();

    // 1. Place one vertex inside each sign-changing dual cell `c in 0..=n`.
    for cz in 0..cdim {
        for cy in 0..cdim {
            for cx in 0..cdim {
                let mut corner_d = [0.0f32; 8];
                let mut mask = 0u8;
                for (i, &[dx, dy, dz]) in CUBE_CORNERS.iter().enumerate() {
                    let sx = cx + 1 + dx as usize;
                    let sy = cy + 1 + dy as usize;
                    let sz = cz + 1 + dz as usize;
                    let d = dens[idx_of(sx, sy, sz)];
                    corner_d[i] = d;
                    if d < 0.0 {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                // Average edge zero-crossings for the dual vertex position.
                let mut sum_pos = Vec3::ZERO;
                let mut count = 0.0f32;
                for &[a, b] in &CUBE_EDGES {
                    let da = corner_d[a];
                    let db = corner_d[b];
                    if (da < 0.0) != (db < 0.0) {
                        let t = (da / (da - db)).clamp(0.0, 1.0);
                        let pa = Vec3::new(
                            CUBE_CORNERS[a][0] as f32,
                            CUBE_CORNERS[a][1] as f32,
                            CUBE_CORNERS[a][2] as f32,
                        );
                        let pb = Vec3::new(
                            CUBE_CORNERS[b][0] as f32,
                            CUBE_CORNERS[b][1] as f32,
                            CUBE_CORNERS[b][2] as f32,
                        );
                        sum_pos += pa.lerp(pb, t);
                        count += 1.0;
                    }
                }
                let local_cell = if count > 0.0 {
                    (sum_pos / count).clamp(Vec3::splat(0.01), Vec3::splat(0.99))
                } else {
                    Vec3::splat(0.5)
                };
                let pos = (Vec3::new(cx as f32, cy as f32, cz as f32) + local_cell) * step;

                // Trilinearly-interpolated central-difference gradient normal.
                let normal = sample_gradient_normal(dens, s, cx + 1, cy + 1, cz + 1, local_cell);

                // Collect up to 4 material weights from the solid corners.
                let (mat_ids, mat_weights) =
                    collect_material_weights(mats, s, cx + 1, cy + 1, cz + 1, &corner_d);

                let color = light_at(pos, normal);

                let v_idx = mesh.vertices.len() as u32;
                mesh.vertices.push(SmoothVertex {
                    position: pos.to_array(),
                    normal: normal.to_array(),
                    color,
                    mat_ids,
                    mat_weights,
                });
                cell_vert[cidx_of(cx, cy, cz)] = v_idx;
            }
        }
    }

    if mesh.vertices.is_empty() {
        return mesh;
    }

    // 2. Emit quads for every sign-changing grid edge owned by this chunk.
    let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        if v0 == u32::MAX || v1 == u32::MAX || v2 == u32::MAX || v3 == u32::MAX {
            return;
        }
        if !flip {
            mesh.indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        } else {
            mesh.indices.extend_from_slice(&[v0, v3, v2, v0, v2, v1]);
        }
    };

    // X-edges: px in 0..n, py in 1..=n, pz in 1..=n
    for pz in 1..=n {
        for py in 1..=n {
            for px in 0..n {
                let d0 = dens[idx_of(px + 1, py + 1, pz + 1)];
                let d1 = dens[idx_of(px + 2, py + 1, pz + 1)];
                if (d0 < 0.0) == (d1 < 0.0) {
                    continue;
                }
                let v0 = cell_vert[cidx_of(px, py - 1, pz - 1)];
                let v1 = cell_vert[cidx_of(px, py, pz - 1)];
                let v2 = cell_vert[cidx_of(px, py, pz)];
                let v3 = cell_vert[cidx_of(px, py - 1, pz)];
                emit_quad(v0, v1, v2, v3, d1 < 0.0);
            }
        }
    }

    // Y-edges: px in 1..=n, py in 0..n, pz in 1..=n
    for pz in 1..=n {
        for py in 0..n {
            for px in 1..=n {
                let d0 = dens[idx_of(px + 1, py + 1, pz + 1)];
                let d1 = dens[idx_of(px + 1, py + 2, pz + 1)];
                if (d0 < 0.0) == (d1 < 0.0) {
                    continue;
                }
                let v0 = cell_vert[cidx_of(px - 1, py, pz - 1)];
                let v1 = cell_vert[cidx_of(px - 1, py, pz)];
                let v2 = cell_vert[cidx_of(px, py, pz)];
                let v3 = cell_vert[cidx_of(px, py, pz - 1)];
                emit_quad(v0, v1, v2, v3, d1 < 0.0);
            }
        }
    }

    // Z-edges: px in 1..=n, py in 1..=n, pz in 0..n
    for pz in 0..n {
        for py in 1..=n {
            for px in 1..=n {
                let d0 = dens[idx_of(px + 1, py + 1, pz + 1)];
                let d1 = dens[idx_of(px + 1, py + 1, pz + 2)];
                if (d0 < 0.0) == (d1 < 0.0) {
                    continue;
                }
                let v0 = cell_vert[cidx_of(px - 1, py - 1, pz)];
                let v1 = cell_vert[cidx_of(px, py - 1, pz)];
                let v2 = cell_vert[cidx_of(px, py, pz)];
                let v3 = cell_vert[cidx_of(px - 1, py, pz)];
                emit_quad(v0, v1, v2, v3, d1 < 0.0);
            }
        }
    }

    // 3. Optional downward border skirts on coarse LOD sides facing finer rings.
    if skirts.iter().any(|&b| b) {
        let skirt_drop = step * 1.75;
        let mut add_skirt = |a: u32, b: u32| {
            if a == u32::MAX || b == u32::MAX {
                return;
            }
            let va = mesh.vertices[a as usize];
            let vb = mesh.vertices[b as usize];
            let mut va_bot = va;
            let mut vb_bot = vb;
            va_bot.position[1] -= skirt_drop;
            vb_bot.position[1] -= skirt_drop;
            let ba = mesh.vertices.len() as u32;
            mesh.vertices.push(va_bot);
            let bb = mesh.vertices.len() as u32;
            mesh.vertices.push(vb_bot);
            // Emit double-sided skirt strip so any viewing angle seals the seam.
            mesh.indices.extend_from_slice(&[a, b, bb, a, bb, ba]);
            mesh.indices.extend_from_slice(&[a, ba, bb, a, bb, b]);
        };

        // +X border (cx = n)
        if skirts[0] {
            for cz in 0..n {
                for cy in 0..cdim {
                    let a = cell_vert[cidx_of(n, cy, cz)];
                    let b = cell_vert[cidx_of(n, cy, cz + 1)];
                    add_skirt(a, b);
                }
            }
        }
        // -X border (cx = 0)
        if skirts[1] {
            for cz in 0..n {
                for cy in 0..cdim {
                    let a = cell_vert[cidx_of(0, cy, cz)];
                    let b = cell_vert[cidx_of(0, cy, cz + 1)];
                    add_skirt(a, b);
                }
            }
        }
        // +Z border (cz = n)
        if skirts[2] {
            for cx in 0..n {
                for cy in 0..cdim {
                    let a = cell_vert[cidx_of(cx, cy, n)];
                    let b = cell_vert[cidx_of(cx + 1, cy, n)];
                    add_skirt(a, b);
                }
            }
        }
        // -Z border (cz = 0)
        if skirts[3] {
            for cx in 0..n {
                for cy in 0..cdim {
                    let a = cell_vert[cidx_of(cx, cy, 0)];
                    let b = cell_vert[cidx_of(cx + 1, cy, 0)];
                    add_skirt(a, b);
                }
            }
        }
    }

    mesh
}

/// Computes a smooth unit outward normal at `(sx0 + frac.x, sy0 + frac.y, sz0 + frac.z)`
/// by trilinearly interpolating central-difference gradients of the 8 cell corners.
fn sample_gradient_normal(
    dens: &[f32],
    s: usize,
    sx0: usize,
    sy0: usize,
    sz0: usize,
    frac: Vec3,
) -> Vec3 {
    let stride_y = s;
    let stride_z = s * s;
    let idx = |x: usize, y: usize, z: usize| x + y * stride_y + z * stride_z;

    let mut grad = Vec3::ZERO;
    for &[dx, dy, dz] in &CUBE_CORNERS {
        let wx = if dx == 0 { 1.0 - frac.x } else { frac.x };
        let wy = if dy == 0 { 1.0 - frac.y } else { frac.y };
        let wz = if dz == 0 { 1.0 - frac.z } else { frac.z };
        let w = wx * wy * wz;
        let x = sx0 + dx as usize;
        let y = sy0 + dy as usize;
        let z = sz0 + dz as usize;
        let gx = dens[idx(x + 1, y, z)] - dens[idx(x - 1, y, z)];
        let gy = dens[idx(x, y + 1, z)] - dens[idx(x, y - 1, z)];
        let gz = dens[idx(x, y, z + 1)] - dens[idx(x, y, z - 1)];
        grad += Vec3::new(gx, gy, gz) * w;
    }
    grad.try_normalize().unwrap_or(Vec3::Y)
}

/// Gathers up to 4 dominant natural material IDs and normalized blend weights
/// from the solid corners of a dual cell.
fn collect_material_weights(
    mats: &[u8],
    s: usize,
    sx0: usize,
    sy0: usize,
    sz0: usize,
    corner_d: &[f32; 8],
) -> ([u8; 4], [f32; 4]) {
    let stride_y = s;
    let stride_z = s * s;
    let mut ids = [0u8; 4];
    let mut weights = [0.0f32; 4];
    let mut used = 0usize;

    for (i, &[dx, dy, dz]) in CUBE_CORNERS.iter().enumerate() {
        let w = if corner_d[i] < 0.0 {
            (-corner_d[i]).clamp(0.15, 2.0)
        } else {
            0.05 // tiny fallback weight if all corners are near zero
        };
        let m = mats[(sx0 + dx as usize) + (sy0 + dy as usize) * stride_y + (sz0 + dz as usize) * stride_z];
        let m = if blocks::is_smooth_terrain(m as BlockId) {
            m
        } else {
            blocks::STONE as u8
        };
        if let Some(slot) = ids[..used].iter().position(|&id| id == m) {
            weights[slot] += w;
        } else if used < 4 {
            ids[used] = m;
            weights[used] = w;
            used += 1;
        }
    }

    if used == 0 {
        return ([blocks::STONE as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }

    // Sort descending by weight so `ids[0]` is always the dominant material.
    for i in 0..used {
        for j in (i + 1)..used {
            if weights[j] > weights[i] {
                weights.swap(i, j);
                ids.swap(i, j);
            }
        }
    }
    let sum: f32 = weights[..used].iter().sum();
    if sum > 1e-6 {
        for w in &mut weights[..used] {
            *w /= sum;
        }
    } else {
        weights[0] = 1.0;
    }
    // Fill unused ID slots with the dominant ID so shader lookups stay valid.
    let dom = ids[0];
    for i in used..4 {
        ids[i] = dom;
        weights[i] = 0.0;
    }
    (ids, weights)
}

/// Samples continuous baked skylight/blocklight and soft ambient occlusion from
/// `PaddedChunk` just outside the smooth surface along `normal`.
fn sample_padded_light(padded: &PaddedChunk, local_pos: Vec3, normal: Vec3) -> [f32; 4] {
    let sample_p = local_pos + normal * 0.65;
    let cx = (sample_p.x.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);
    let cy = (sample_p.y.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);
    let cz = (sample_p.z.floor() as i32 + 1).clamp(0, PADDED_SIZE as i32 - 1);

    // Average non-solid cells in the 2x2x2 neighborhood around `sample_p` for
    // smooth, band-free vertex lighting.
    let mut sky_sum = 0.0f32;
    let mut blk_sum = 0.0f32;
    let mut open = 0.0f32;
    let mut total = 0.0f32;
    for dz in 0..=1 {
        for dy in 0..=1 {
            for dx in 0..=1 {
                let p = IVec3::new(
                    (cx + dx).clamp(0, PADDED_SIZE as i32 - 1),
                    (cy + dy).clamp(0, PADDED_SIZE as i32 - 1),
                    (cz + dz).clamp(0, PADDED_SIZE as i32 - 1),
                );
                total += 1.0;
                if !blocks::is_opaque(padded.get(p).block_id) {
                    let l = padded.get_light(p);
                    sky_sum += l.skylight() as f32 / MAX_LIGHT as f32;
                    blk_sum += l.blocklight() as f32 / MAX_LIGHT as f32;
                    open += 1.0;
                }
            }
        }
    }
    let (sky, blk) = if open > 0.0 {
        (sky_sum / open, blk_sum / open)
    } else {
        let l = padded.get_light(IVec3::new(cx, cy, cz));
        (
            l.skylight() as f32 / MAX_LIGHT as f32,
            l.blocklight() as f32 / MAX_LIGHT as f32,
        )
    };
    let ao = (0.55 + 0.45 * (open / total.max(1.0))).clamp(0.50, 1.0);
    let shade = face_shade_from_normal(normal);
    [sky * ao, blk * ao, shade, ao]
}

/// 1-pass separable `[0.25, 0.5, 0.25]` 3D Gaussian-like blur over `dens`.
fn blur_3d_inplace(dens: &mut [f32], s: usize) {
    let mut tmp = vec![0.0f32; dens.len()];
    let stride_y = s;
    let stride_z = s * s;

    // X pass
    for z in 0..s {
        for y in 0..s {
            let row = y * stride_y + z * stride_z;
            tmp[row] = dens[row];
            tmp[row + s - 1] = dens[row + s - 1];
            for x in 1..(s - 1) {
                tmp[row + x] =
                    0.15 * dens[row + x - 1] + 0.70 * dens[row + x] + 0.15 * dens[row + x + 1];
            }
        }
    }
    // Y pass
    for z in 0..s {
        let plane = z * stride_z;
        for x in 0..s {
            dens[plane + x] = tmp[plane + x];
            dens[plane + (s - 1) * stride_y + x] = tmp[plane + (s - 1) * stride_y + x];
        }
        for y in 1..(s - 1) {
            let row = plane + y * stride_y;
            for x in 0..s {
                dens[row + x] = 0.15 * tmp[row - stride_y + x]
                    + 0.70 * tmp[row + x]
                    + 0.15 * tmp[row + stride_y + x];
            }
        }
    }
    // Z pass
    for y in 0..s {
        let row = y * stride_y;
        for x in 0..s {
            tmp[row + x] = dens[row + x];
            tmp[(s - 1) * stride_z + row + x] = dens[(s - 1) * stride_z + row + x];
        }
    }
    for z in 1..(s - 1) {
        let plane = z * stride_z;
        for y in 0..s {
            let row = plane + y * stride_y;
            for x in 0..s {
                tmp[row + x] = 0.15 * dens[row - stride_z + x]
                    + 0.70 * dens[row + x]
                    + 0.15 * dens[row + stride_z + x];
            }
        }
    }
    dens.copy_from_slice(&tmp);
}

/// Blurs only samples within a 1-cell Chebyshev neighborhood of `edited_mask`
/// so player digs/fills contour smoothly while leaving untouched terrain crisp
/// and exact.
fn blur_edited_regions(dens: &mut [f32], edited_mask: &[bool], s: usize) {
    let src = dens.to_vec();
    let stride_y = s;
    let stride_z = s * s;
    for z in 1..(s - 1) {
        for y in 1..(s - 1) {
            for x in 1..(s - 1) {
                let idx = x + y * stride_y + z * stride_z;
                // Check if self or any 6-neighbor was edited.
                let near_edit = edited_mask[idx]
                    || edited_mask[idx - 1]
                    || edited_mask[idx + 1]
                    || edited_mask[idx - stride_y]
                    || edited_mask[idx + stride_y]
                    || edited_mask[idx - stride_z]
                    || edited_mask[idx + stride_z];
                if !near_edit {
                    continue;
                }
                let avg = (src[idx] * 2.0
                    + src[idx - 1]
                    + src[idx + 1]
                    + src[idx - stride_y]
                    + src[idx + stride_y]
                    + src[idx - stride_z]
                    + src[idx + stride_z])
                    / 8.0;
                dens[idx] = avg;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::TerrainConfig;
    use crate::types::{BlockSize, CellData};
    use crate::world::VoxelWorld;

    #[test]
    fn flat_terrain_produces_upward_normals_and_valid_winding() {
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        let grass = CellData { block_id: blocks::GRASS, size: 1, anchor_offset: 0 };
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .fill_box(IVec3::ZERO, IVec3::new(31, 7, 31), grass);
        world.relight_all();

        let padded = PaddedChunk::from_world(&world, IVec3::ZERO);
        let mesh = mesh_smooth_chunk(IVec3::ZERO, &padded, None, 1.0, 0.0);
        assert!(!mesh.is_empty(), "flat terrain must emit smooth triangles");
        assert_eq!(mesh.indices.len() % 3, 0);

        // Check interior top vertices have upward normals and matching winding.
        let mut top_count = 0;
        for tri in mesh.indices.chunks_exact(3) {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            let tri_n = (p1 - p0).cross(p2 - p0);
            if tri_n.length_squared() < 1e-8 {
                continue;
            }
            let avg_n =
                (Vec3::from_array(v0.normal) + Vec3::from_array(v1.normal) + Vec3::from_array(v2.normal))
                    .normalize();
            assert!(
                tri_n.dot(avg_n) > 0.0,
                "triangle winding must agree with outward normal: tri_n={tri_n:?} avg_n={avg_n:?}"
            );
            if p0.x > 3.0 && p0.x < 29.0 && p0.z > 3.0 && p0.z < 29.0 && p0.y > 5.0 {
                assert!(avg_n.y > 0.95, "flat interior top normal should point up, got {avg_n:?}");
                top_count += 1;
            }
        }
        assert!(top_count > 100, "expected many flat interior top triangles");
    }

    #[test]
    fn adjacent_procedural_chunks_share_identical_seam_vertices() {
        let gen = TerrainGenerator::new(TerrainConfig { seed: 42, ..Default::default() });
        let mut world = VoxelWorld::new();
        for cx in 0..=1 {
            for cy in 0..=3 {
                let c = IVec3::new(cx, cy, 0);
                if let Some(cells) = gen.generate_chunk_cells(c) {
                    world.insert_chunk(crate::chunk::Chunk::with_cells(c, cells));
                }
            }
        }
        let c0 = IVec3::new(0, 1, 0);
        let c1 = IVec3::new(1, 1, 0);
        let m0 = mesh_smooth_chunk(c0, &PaddedChunk::from_world(&world, c0), Some(&gen), 1.0, 0.0);
        let m1 = mesh_smooth_chunk(c1, &PaddedChunk::from_world(&world, c1), Some(&gen), 1.0, 0.0);

        // Every vertex in m0 with x in [32.0, 33.0] must match a vertex in m1 at (x - 32.0, y, z).
        let seam0: Vec<Vec3> = m0
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .filter(|p| p.x >= 32.0)
            .collect();
        let seam1: Vec<Vec3> = m1
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .filter(|p| p.x <= 1.0)
            .collect();
        assert!(!seam0.is_empty(), "expected seam vertices on chunk 0 +X border");
        for p0 in &seam0 {
            let expected = Vec3::new(p0.x - 32.0, p0.y, p0.z);
            let min_d = seam1
                .iter()
                .map(|p1| p1.distance(expected))
                .fold(f32::INFINITY, f32::min);
            assert!(
                min_d < 1e-4,
                "seam vertex {p0:?} missing matching vertex in +X neighbor (min_d={min_d})"
            );
        }
    }

    #[test]
    fn mining_a_block_carves_smooth_terrain_mesh() {
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        let grass = CellData { block_id: blocks::GRASS, size: 1, anchor_offset: 0 };
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .fill_box(IVec3::ZERO, IVec3::new(31, 10, 31), grass);
        world.relight_all();

        let before = mesh_smooth_chunk(IVec3::ZERO, &PaddedChunk::from_world(&world, IVec3::ZERO), None, 1.0, 0.0);
        world.remove_block_at(IVec3::new(16, 10, 16));
        world.remove_block_at(IVec3::new(16, 9, 16));
        let after = mesh_smooth_chunk(IVec3::ZERO, &PaddedChunk::from_world(&world, IVec3::ZERO), None, 1.0, 0.0);

        let min_y_near = |m: &SmoothMesh| -> f32 {
            m.vertices
                .iter()
                .filter(|v| (v.position[0] - 16.5).abs() < 1.5 && (v.position[2] - 16.5).abs() < 1.5)
                .map(|v| v.position[1])
                .fold(f32::INFINITY, f32::min)
        };
        assert!(
            min_y_near(&after) < min_y_near(&before) - 0.35,
            "digging must lower smooth terrain around (16,16): before={} after={}",
            min_y_near(&before),
            min_y_near(&after),
        );
        // Check crisp mesher ignores smooth terrain and emits placed wood.
        world.place_block(IVec3::new(10, 11, 10), blocks::WOOD, BlockSize::S1).unwrap();
        let crisp = crate::mesher::mesh_padded_crisp(&PaddedChunk::from_world(&world, IVec3::ZERO));
        assert_eq!(crisp.vertices.len(), 24, "only the 6 faces of the placed wood block should be crisp");
    }
}
