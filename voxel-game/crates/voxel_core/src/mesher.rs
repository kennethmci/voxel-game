//! Sub-face meshing with padded snapshots and continuous UV tiling.
//!
//! To eliminate T-junctions and internal hidden faces between mismatched block
//! sizes (e.g. four 1x1 blocks against one 4x4 block), meshing proceeds in
//! two steps:
//!
//! 1. [`PaddedChunk::from_world`] copies the chunk's 32^3 cells plus a 1-cell
//!    halo from the 26 surrounding chunks into a flat 34^3 snapshot. This
//!    makes the mesher pure, thread-safe, and free of world locks.
//! 2. For each cardinal direction and each of the 32 planes, the exposed
//!    sub-faces (non-air cell with an air neighbor) are collected into a 32×32
//!    grid and covered greedily with maximal rectangles of equal `block_id`.
//!    Adjacent solid cells — whether part of the *same* 4x4 block or a
//!    *different* neighboring block — automatically cull internal faces, and a
//!    lone 4x4x4 block emits exactly 6 quads.
//!
//! UVs tile continuously across large faces: a 1x1 block maps `[0.0, 1.0]`,
//! a 2x2 block maps `[0.0, 2.0]`, a 4x4 block maps `[0.0, 4.0]`. The client
//! must render this with `ImageAddressMode::Repeat` so `uv > 1.0` wraps
//! without bleeding. Merged rectangles use the min-corner block's anchor
//! offset as UV base and grow by whole units; because every per-block UV
//! differs from this affine extension only by an integer, Repeat addressing
//! makes merged and unmerged quads render identically.
//!
//! Vertex positions are in local chunk coordinates (`0..32`); the client
//! positions the chunk entity at `chunk_coord * CHUNK_SIZE`.
//!
//! Meshing emits two render passes ([`mesh_padded_split`]): opaque solids and
//! blended water. An opaque face is exposed when its neighbor is not opaque
//! (so lake beds stay visible through water); a water face is exposed only
//! against air (water-water and water-solid contacts are interior). Water top
//! faces recess [`WATER_TOP_RECESS`] below their cell so shorelines read as a
//! meniscus, and a flat, evenly-lit ocean surface greedy-merges to exactly one
//! quad per chunk.

use glam::IVec3;

use crate::blocks;
use crate::chunk::LightLevel;
use crate::lod::{LodCell, LodChunk};
use crate::types::{CellData, FaceDir, CHUNK_SIZE, PADDED_SIZE, PADDED_VOLUME};
use crate::world::VoxelWorld;

/// Flat 34^3 snapshot of a chunk plus a 1-cell halo from its 26 neighbors.
/// Unloaded neighbor cells read as air whose light extrapolates from the
/// chunk's adjacent boundary column so the outer edge of the loaded Lod0 region
/// does not paint a dark seam against the coarse LOD rings.
pub struct PaddedChunk {
    cells: Vec<CellData>,
    /// Packed light parallel to `cells`, so lighting stays lock-free too.
    light: Vec<u8>,
    /// Whether the neighbor chunk exists in the world along each `FaceDir`
    /// (`+X, -X, +Y, -Y, +Z, -Z`). Used by the water pass to avoid emitting
    /// translucent vertical curtains against unloaded ring-boundary halos.
    neighbor_loaded: [bool; 6],
}

impl PaddedChunk {
    #[inline]
    fn index(p: IVec3) -> usize {
        debug_assert!(
            (0..PADDED_SIZE as i32).contains(&p.x)
                && (0..PADDED_SIZE as i32).contains(&p.y)
                && (0..PADDED_SIZE as i32).contains(&p.z)
        );
        p.x as usize
            + p.y as usize * PADDED_SIZE
            + p.z as usize * PADDED_SIZE * PADDED_SIZE
    }

    /// Cell at a padded coordinate (`0..34`).
    #[inline]
    pub fn get(&self, p: IVec3) -> CellData {
        self.cells[Self::index(p)]
    }

    /// Light at a padded coordinate (`0..34`).
    #[inline]
    pub fn get_light(&self, p: IVec3) -> LightLevel {
        LightLevel(self.light[Self::index(p)])
    }

    /// `true` when the neighbor chunk along `dir` was loaded at snapshot time.
    #[inline]
    pub fn has_neighbor(&self, dir: FaceDir) -> bool {
        let i = match dir {
            FaceDir::Px => 0,
            FaceDir::Nx => 1,
            FaceDir::Py => 2,
            FaceDir::Ny => 3,
            FaceDir::Pz => 4,
            FaceDir::Nz => 5,
        };
        self.neighbor_loaded[i]
    }

    /// Copies the chunk at `coord` plus its 1-cell halo from `world`.
    pub fn from_world(world: &VoxelWorld, coord: IVec3) -> Self {
        let origin = coord * CHUNK_SIZE as i32 - IVec3::ONE;
        let own_chunk = world.chunk(coord);
        let max_local = CHUNK_SIZE as i32 - 1;
        let mut cells = vec![CellData::AIR; PADDED_VOLUME];
        let mut light = vec![0u8; PADDED_VOLUME];
        for z in 0..PADDED_SIZE as i32 {
            for y in 0..PADDED_SIZE as i32 {
                for x in 0..PADDED_SIZE as i32 {
                    let global = origin + IVec3::new(x, y, z);
                    let i = Self::index(IVec3::new(x, y, z));
                    cells[i] = world.get_cell(global).unwrap_or(CellData::AIR);
                    light[i] = match world.get_light(global) {
                        Some(l) => l.0,
                        None => match own_chunk {
                            Some(chunk) => {
                                // Extrapolate light from the nearest boundary column of
                                // `coord`: air halo cells above terrain stay sky-lit, and
                                // the top 1-2 surface blocks poking above a quantized
                                // Lod1 neighbor read sky light from the air just above
                                // them instead of painting a black cliff seam, while
                                // sealed underground interiors remain dark.
                                let lx = (x - 1).clamp(0, max_local);
                                let ly = (y - 1).clamp(0, max_local);
                                let lz = (z - 1).clamp(0, max_local);
                                let near = IVec3::new(lx, ly, lz);
                                if chunk.get(near).is_air() {
                                    chunk.get_light(near).0
                                } else {
                                    let mut inherited = LightLevel::ZERO;
                                    for dy in 1..=2 {
                                        let above = IVec3::new(lx, (ly + dy).min(max_local), lz);
                                        if chunk.get(above).is_air() {
                                            inherited = chunk.get_light(above);
                                            break;
                                        }
                                    }
                                    inherited.0
                                }
                            }
                            None => LightLevel::ZERO.0,
                        },
                    };
                }
            }
        }
        let neighbor_loaded = [
            world.chunk(coord + IVec3::X).is_some(),
            world.chunk(coord + IVec3::NEG_X).is_some(),
            world.chunk(coord + IVec3::Y).is_some(),
            world.chunk(coord + IVec3::NEG_Y).is_some(),
            world.chunk(coord + IVec3::Z).is_some(),
            world.chunk(coord + IVec3::NEG_Z).is_some(),
        ];
        Self { cells, light, neighbor_loaded }
    }
}

/// What the mesher needs to read from a padded grid: opacity and packed
/// light at padded coordinates. Implemented by both the full-detail
/// [`PaddedChunk`] and the coarse [`PaddedLodGrid`] so corner-light/AO math is
/// written exactly once.
pub trait LightGrid {
    /// `true` when the cell fully hides neighboring faces and occludes AO —
    /// opaque solids only; air and water are not solid.
    fn solid_at(&self, p: IVec3) -> bool;
    fn light_at(&self, p: IVec3) -> LightLevel;
}

impl LightGrid for PaddedChunk {
    #[inline]
    fn solid_at(&self, p: IVec3) -> bool {
        blocks::is_opaque(self.get(p).block_id)
    }
    #[inline]
    fn light_at(&self, p: IVec3) -> LightLevel {
        self.get_light(p)
    }
}

/// Padded `(dim + 2)³` snapshot of a coarse [`LodChunk`] plus a one-macro-cell
/// halo of same-level neighbors (horizontal *and* vertical, since coarse
/// chunks now stack vertically), mirroring [`PaddedChunk`] for the distant
/// rings. Missing `+X/-X/+Z/-Z/+Y` neighbors read as **sky-lit air** — unlike
/// the Lod0 halo's dark air, distant terrain is open country, and dark halo
/// air painted black seams along every chunk boundary (grid lines on the flat
/// coarse plains). The client supplies same-level neighbors so shared
/// boundary faces cull exactly like across a Lod0 halo. A missing `-Y`
/// neighbor defaults to **solid rock**: terrain fills from `y = 0`, so a
/// coarse chunk's underside is either buried against the chunk below (which
/// the client supplies) or the world floor, and emitting those faces only
/// produces false ceilings under half-streamed vertical stacks.
pub struct PaddedLodGrid {
    dim: usize,
    stride: usize,
    cells: Vec<LodCell>,
    /// Whether each same-level neighbor (`+X, -X, +Z, -Z, +Y, -Y`) was supplied.
    /// Used by the water pass to suppress vertical curtains on ring transitions.
    neighbor_present: [bool; 6],
}

/// Horizontal side order for [`LodMeshOptions::skirts`] and the first four
/// entries of [`PaddedLodGrid::from_chunk`] neighbors: `+X, -X, +Z, -Z`.
/// `from_chunk` takes two more entries after these: `+Y, -Y`.
pub const LOD_SIDES: [FaceDir; 4] = [FaceDir::Px, FaceDir::Nx, FaceDir::Pz, FaceDir::Nz];

impl PaddedLodGrid {
    #[inline]
    fn index(&self, p: IVec3) -> usize {
        debug_assert!(
            (0..self.stride as i32).contains(&p.x)
                && (0..self.stride as i32).contains(&p.y)
                && (0..self.stride as i32).contains(&p.z)
        );
        p.x as usize
            + p.y as usize * self.stride
            + p.z as usize * self.stride * self.stride
    }

    /// Cell at a padded coordinate (`0..dim + 2`).
    #[inline]
    pub fn get(&self, p: IVec3) -> LodCell {
        self.cells[self.index(p)]
    }

    /// Inner macro-grid edge length.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Copies `chunk` plus halos from `neighbors` in order
    /// `+X, -X, +Z, -Z, +Y, -Y`. Neighbors must share the chunk's level.
    pub fn from_chunk(chunk: &LodChunk, neighbors: [Option<&LodChunk>; 6]) -> Self {
        let dim = chunk.dim;
        let stride = dim + 2;
        // Default (halo) cells: air carrying full skylight, so boundary
        // faces shade like open sky rather than against a black void.
        let sky_air = LodCell {
            block_id: 0,
            light: crate::chunk::LightLevel::FULL_SKY.0,
        };
        // Missing `-Y` neighbor defaults to solid rock (see type docs): the
        // underside of a coarse stack is never a visible surface. Only the
        // interior columns matter (they cull the bottom layer's faces); the
        // border ring stays sky-lit so side-face corner AO matches a plain
        // air halo.
        let rock = LodCell { block_id: 1, light: 0 };
        let mut cells = vec![sky_air; stride * stride * stride];
        for z in 1..=dim {
            for x in 1..=dim {
                cells[x + z * stride * stride] = rock;
            }
        }
        // Interior lives at padded coords `1..=dim` (same convention as
        // `PaddedChunk`'s 34³ snapshot).
        for z in 0..dim {
            for y in 0..dim {
                for x in 0..dim {
                    let src = IVec3::new(x as i32, y as i32, z as i32);
                    let i = (x + 1) + (y + 1) * stride + (z + 1) * stride * stride;
                    cells[i] = chunk.get(src);
                }
            }
        }
        // +X halo column <- neighbor's x = 0 column.
        if let Some(n) = neighbors[0] {
            debug_assert_eq!(n.dim, dim);
            for z in 0..dim {
                for y in 0..dim {
                    let i = (dim + 1) + (y + 1) * stride + (z + 1) * stride * stride;
                    cells[i] = n.get(IVec3::new(0, y as i32, z as i32));
                }
            }
        }
        // -X halo column <- neighbor's x = dim - 1 column.
        if let Some(n) = neighbors[1] {
            debug_assert_eq!(n.dim, dim);
            for z in 0..dim {
                for y in 0..dim {
                    let i = 0 + (y + 1) * stride + (z + 1) * stride * stride;
                    cells[i] = n.get(IVec3::new(dim as i32 - 1, y as i32, z as i32));
                }
            }
        }
        // +Z halo column <- neighbor's z = 0 column.
        if let Some(n) = neighbors[2] {
            debug_assert_eq!(n.dim, dim);
            for y in 0..dim {
                for x in 0..dim {
                    let i = (x + 1) + (y + 1) * stride + (dim + 1) * stride * stride;
                    cells[i] = n.get(IVec3::new(x as i32, y as i32, 0));
                }
            }
        }
        // -Z halo column <- neighbor's z = dim - 1 column.
        if let Some(n) = neighbors[3] {
            debug_assert_eq!(n.dim, dim);
            for y in 0..dim {
                for x in 0..dim {
                    let i = (x + 1) + (y + 1) * stride;
                    cells[i] = n.get(IVec3::new(x as i32, y as i32, dim as i32 - 1));
                }
            }
        }
        // +Y halo row <- above neighbor's y = 0 row (padded y = dim + 1).
        if let Some(n) = neighbors[4] {
            debug_assert_eq!(n.dim, dim);
            for z in 0..dim {
                for x in 0..dim {
                    let i = (x + 1) + (dim + 1) * stride + (z + 1) * stride * stride;
                    cells[i] = n.get(IVec3::new(x as i32, 0, z as i32));
                }
            }
        }
        // -Y halo row <- below neighbor's y = dim - 1 row (padded y = 0,
        // overwriting the solid-rock default with the real stack below).
        if let Some(n) = neighbors[5] {
            debug_assert_eq!(n.dim, dim);
            for z in 0..dim {
                for x in 0..dim {
                    let i = (x + 1) + (z + 1) * stride * stride;
                    cells[i] = n.get(IVec3::new(x as i32, dim as i32 - 1, z as i32));
                }
            }
        }
        let neighbor_present = std::array::from_fn(|i| neighbors[i].is_some());
        Self { dim, stride, cells, neighbor_present }
    }

    #[inline]
    fn has_neighbor(&self, dir: FaceDir) -> bool {
        let i = match dir {
            FaceDir::Px => 0,
            FaceDir::Nx => 1,
            FaceDir::Pz => 2,
            FaceDir::Nz => 3,
            FaceDir::Py => 4,
            FaceDir::Ny => 5,
        };
        self.neighbor_present[i]
    }
}

impl LightGrid for PaddedLodGrid {
    #[inline]
    fn solid_at(&self, p: IVec3) -> bool {
        blocks::is_opaque(self.get(p).block_id)
    }
    #[inline]
    fn light_at(&self, p: IVec3) -> LightLevel {
        self.get(p).light_level()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    /// Local chunk-space position (`0..32`).
    pub position: [f32; 3],
    /// Outward face normal.
    pub normal: [f32; 3],
    /// Texture coordinates; tiles `S` times across an `S x S` block face.
    pub uv: [f32; 2],
    /// Material ID of the owning block; the client maps this to a color.
    pub block_id: u16,
    /// Per-vertex lighting: `x` = skylight, `y` = blocklight (both `0..=1`,
    /// already multiplied by the vertex AO), `z` = directional face shade,
    /// `w` = 1.0.
    pub color: [f32; 4],
}

/// Triangle-list output for one chunk. Quads are emitted as 4 consecutive
/// vertices (CCW seen from outside) plus indices `[0,1,2, 2,3,0]` or
/// `[1,2,3, 3,0,1]` — the diagonal is chosen per quad from the corner AO.
#[derive(Clone, Debug, Default)]
pub struct ChunkMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

impl ChunkMesh {
    pub fn quad_count(&self) -> usize {
        self.indices.len() / 6
    }

    /// Per-vertex light as the client wants it: one `[f32; 4]` per vertex, in
    /// vertex order (this is what becomes `ATTRIBUTE_COLOR`).
    pub fn colors(&self) -> Vec<[f32; 4]> {
        self.vertices.iter().map(|v| v.color).collect()
    }

    /// Emits one rectangle quad: `min` is the plane's min-corner cell in local
    /// chunk coords, `dim` its extent per axis (1 along the face normal), and
    /// `uv_base` the min-corner anchor offset along the face's `u`/`v` axes.
    /// `corners` are the four per-vertex light values, in the same order as
    /// `face.corners`. `recess` sinks a `+Y` face that many units below the
    /// cell top (the water meniscus); other faces ignore it.
    fn push_quad(
        &mut self,
        face: &FaceSpec,
        min: IVec3,
        dim: IVec3,
        uv_base: [f32; 2],
        block_id: u16,
        corners: [VertexLight; 4],
        recess: f32,
    ) {
        let base = self.vertices.len() as u32;
        let n = face.dir.normal();
        let sink = if face.dir == FaceDir::Py { recess } else { 0.0 };
        let dims = [dim.x as f32, dim.y as f32, dim.z as f32];
        for (i, c) in face.corners.iter().enumerate() {
            self.vertices.push(MeshVertex {
                position: [
                    min.x as f32 + c[0] * dims[0],
                    min.y as f32 + c[1] * dims[1] - sink,
                    min.z as f32 + c[2] * dims[2],
                ],
                normal: [n.x as f32, n.y as f32, n.z as f32],
                // Corner unit offsets (0 or 1) select the rectangle edges.
                uv: [
                    uv_base[0] + c[face.u_axis] * dims[face.u_axis],
                    uv_base[1] + c[face.v_axis] * dims[face.v_axis],
                ],
                block_id,
                color: corners[i].color(face.shade),
            });
        }
        // Flip the triangulation diagonal to the pair of corners with the
        // higher combined AO, so the AO gradient does not smear across a
        // diagonal that the four corners disagree about.
        let ao = |i: usize| corners[i].ao;
        let indices: [u32; 6] = if ao(0) + ao(2) > ao(1) + ao(3) {
            [base, base + 1, base + 2, base + 2, base + 3, base]
        } else {
            [base + 1, base + 2, base + 3, base + 3, base, base + 1]
        };
        self.indices.extend_from_slice(&indices);
    }

    /// Like [`ChunkMesh::push_quad`], but every position and UV coordinate is
    /// multiplied by `scale`: one macro-cell spans `scale` world units and
    /// tiles the texture `scale` times, exactly like an `S x S` block at full
    /// detail (Repeat addressing makes the absolute phase irrelevant).
    fn push_quad_scaled(
        &mut self,
        face: &FaceSpec,
        min: IVec3,
        dim: IVec3,
        scale: f32,
        block_id: u16,
        corners: [VertexLight; 4],
        shade: f32,
        recess: f32,
    ) {
        let base = self.vertices.len() as u32;
        let n = face.dir.normal();
        let sink = if face.dir == FaceDir::Py { recess } else { 0.0 };
        let dims = [dim.x as f32, dim.y as f32, dim.z as f32];
        for (i, c) in face.corners.iter().enumerate() {
            let position = [
                (min.x as f32 + c[0] * dims[0]) * scale,
                (min.y as f32 + c[1] * dims[1]) * scale - sink,
                (min.z as f32 + c[2] * dims[2]) * scale,
            ];
            self.vertices.push(MeshVertex {
                position,
                normal: [n.x as f32, n.y as f32, n.z as f32],
                uv: [position[face.u_axis], position[face.v_axis]],
                block_id,
                color: corners[i].color(shade),
            });
        }
        let ao = |i: usize| corners[i].ao;
        let indices: [u32; 6] = if ao(0) + ao(2) > ao(1) + ao(3) {
            [base, base + 1, base + 2, base + 2, base + 3, base]
        } else {
            [base + 1, base + 2, base + 3, base + 3, base, base + 1]
        };
        self.indices.extend_from_slice(&indices);
    }

    /// One crack-sealing skirt: a vertical quad hanging below a coarse
    /// boundary cell's face, in that face's plane. `corners` are the four
    /// positions in CCW order seen from outside, `uv_axes` names the position
    /// components feeding `u`/`v`.
    fn push_skirt_quad(
        &mut self,
        dir: FaceDir,
        corners: [[f32; 3]; 4],
        uv_axes: (usize, usize),
        block_id: u16,
        light: LightLevel,
    ) {
        let base = self.vertices.len() as u32;
        let n = dir.normal();
        let shade = face_shade(dir);
        // Flat lighting: the cell's own aggregated light, no AO (the skirt is
        // a crack seal, not terrain silhouette).
        let corner = VertexLight {
            sky_sum: light.skylight() as u16,
            sky_n: 1,
            block_sum: light.blocklight() as u16,
            block_n: 1,
            ao: 3,
        };
        for c in corners {
            self.vertices.push(MeshVertex {
                position: c,
                normal: [n.x as f32, n.y as f32, n.z as f32],
                uv: [c[uv_axes.0], c[uv_axes.1]],
                block_id,
                color: corner.color(shade),
            });
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 3, base]);
    }
}

/// One cardinal face: CCW corner offsets (viewed from outside) plus which
/// anchor-offset axes drive the `u`/`v` tiling indices and the face's
/// directional shade.
struct FaceSpec {
    dir: FaceDir,
    corners: [[f32; 3]; 4],
    u_axis: usize,
    v_axis: usize,
    shade: f32,
}

/// Directional shade per face: tops brightest, bottoms nearly flat, sides in
/// between. Multiplied into the vertex light so geometry reads as 3D even in
/// a fully shadowless cave.
pub const fn face_shade(dir: FaceDir) -> f32 {
    match dir {
        FaceDir::Py => 1.0,
        FaceDir::Pz | FaceDir::Nz => 0.82,
        FaceDir::Px | FaceDir::Nx => 0.70,
        FaceDir::Ny => 0.55,
    }
}

/// Ambient-occlusion curve: how much light survives at AO level `0..=3`.
pub const AO_CURVE: [f32; 4] = [0.45, 0.65, 0.82, 1.0];

/// The raw integer ingredients of one face-corner's smooth light.
///
/// Kept as sums plus a divisor (never a float) so two corners can be compared
/// exactly when the greedy cover decides whether they may share a quad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VertexLight {
    sky_sum: u16,
    sky_n: u8,
    block_sum: u16,
    block_n: u8,
    /// Voxel AO level, `0..=3`.
    ao: u8,
}

impl VertexLight {
    /// Normalized `[skylight * ao, blocklight * ao, face_shade, ao]` for the
    /// client.
    ///
    /// Carrying the raw `ao` factor (`0.45..=1.0`) in alpha lets the block
    /// material un-bake AO smoothly over distance so full-detail terrain
    /// matches AO-free coarse LOD rings at their seam without altering close-up
    /// shading. Solid cells are already excluded from the divisors, so walls
    /// cannot bleed darkness into the open air they enclose.
    fn color(self, shade: f32) -> [f32; 4] {
        let ao = AO_CURVE[self.ao as usize];
        let sky = self.sky_sum as f32 / self.sky_n.max(1) as f32 / 15.0 * ao;
        let block = self.block_sum as f32 / self.block_n.max(1) as f32 / 15.0 * ao;
        [sky, block, shade, ao]
    }
}

/// Light for one corner of the sub-face of `cell`, looking outward along `n`.
///
/// The four cells sharing that corner on the exterior side are the air cell in
/// front of the face (`forward_air`) plus `side1`, `side2` and `corner` one
/// step out along the face normal; `side1`/`side2`/`corner` are the occluders.
/// With `apply_ao = false` the occlusion test is skipped (AO level 3): the
/// coarse LOD pass uses this because AO models 1-cell creases, and at macro
/// scale it would carve crevices `scale` blocks wide into every height step.
fn corner_light<G: LightGrid>(
    grid: &G,
    forward: IVec3,
    u_axis: usize,
    v_axis: usize,
    du: usize,
    dv: usize,
    apply_ao: bool,
) -> VertexLight {
    let su = if du == 1 { 1 } else { -1 };
    let sv = if dv == 1 { 1 } else { -1 };

    let mut side1 = forward;
    side1[u_axis] += su;
    let mut side2 = forward;
    side2[v_axis] += sv;
    let mut corner = forward;
    corner[u_axis] += su;
    corner[v_axis] += sv;

    let side1_solid = grid.solid_at(side1);
    let side2_solid = grid.solid_at(side2);
    let corner_solid = grid.solid_at(corner);

    // Both occluders touching the same edge crush the corner completely.
    let ao = if !apply_ao {
        3
    } else if side1_solid && side2_solid {
        0
    } else {
        3 - (side1_solid as u8 + side2_solid as u8 + corner_solid as u8)
    };

    let mut out = VertexLight { ao, ..Default::default() };
    for (pos, solid) in [
        (forward, false),
        (side1, side1_solid),
        (side2, side2_solid),
        (corner, corner_solid),
    ] {
        if solid {
            continue;
        }
        let light = grid.light_at(pos);
        out.sky_sum += light.skylight() as u16;
        out.sky_n += 1;
        out.block_sum += light.blocklight() as u16;
        out.block_n += 1;
    }
    out
}

const FACE_SPECS: [FaceSpec; 6] = [
    FaceSpec {
        dir: FaceDir::Px,
        corners: [[1., 0., 0.], [1., 1., 0.], [1., 1., 1.], [1., 0., 1.]],
        u_axis: 2,
        v_axis: 1,
        shade: face_shade(FaceDir::Px),
    },
    FaceSpec {
        dir: FaceDir::Nx,
        corners: [[0., 0., 0.], [0., 0., 1.], [0., 1., 1.], [0., 1., 0.]],
        u_axis: 2,
        v_axis: 1,
        shade: face_shade(FaceDir::Nx),
    },
    FaceSpec {
        dir: FaceDir::Py,
        corners: [[0., 1., 0.], [0., 1., 1.], [1., 1., 1.], [1., 1., 0.]],
        u_axis: 0,
        v_axis: 2,
        shade: face_shade(FaceDir::Py),
    },
    FaceSpec {
        dir: FaceDir::Ny,
        corners: [[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]],
        u_axis: 0,
        v_axis: 2,
        shade: face_shade(FaceDir::Ny),
    },
    FaceSpec {
        dir: FaceDir::Pz,
        corners: [[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]],
        u_axis: 0,
        v_axis: 1,
        shade: face_shade(FaceDir::Pz),
    },
    FaceSpec {
        dir: FaceDir::Nz,
        corners: [[0., 0., 0.], [0., 1., 0.], [1., 1., 0.], [1., 0., 0.]],
        u_axis: 0,
        v_axis: 1,
        shade: face_shade(FaceDir::Nz),
    },
];

/// The four corner lights of one exposed sub-face, indexed `[du + 2 * dv]` to
/// match the `0`/`1` offsets in `FaceSpec::corners`.
type Corners = [VertexLight; 4];

/// A cell whose four corners agree can merge with any other uniform neighbor
/// carrying the same value; anything else must stay its own quad.
fn uniform_corners(c: &Corners) -> Option<VertexLight> {
    if c[0] == c[1] && c[0] == c[2] && c[0] == c[3] {
        Some(c[0])
    } else {
        None
    }
}

/// Which material pass a face belongs to. The opaque pass renders solids;
/// the water pass renders translucent fluid faces that air exposes. Splitting
/// the passes lets the client draw water after solids with blending, depth
/// writes off, and a different shader, while each pass still gets the exact
/// same greedy merge + corner light treatment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// Opaque solids: a face is exposed when the neighbor is not opaque (air
    /// or water — lake beds and shore walls stay visible through the water).
    Opaque,
    /// Fluids: a face is exposed only against air; water-water and water-solid
    /// contacts are interior and culled.
    Water,
}

impl Pass {
    /// `true` when a cell of `id` emits faces in this pass.
    #[inline]
    fn owns(self, id: u16) -> bool {
        match self {
            Pass::Opaque => blocks::is_opaque(id),
            Pass::Water => blocks::is_fluid(id),
        }
    }

    /// `true` when a neighbor of `id` hides a face of this pass's material.
    #[inline]
    fn occludes(self, id: u16) -> bool {
        match self {
            Pass::Opaque => blocks::is_opaque(id),
            Pass::Water => !blocks::is_air(id),
        }
    }
}

/// How far (chunk units) a water surface face sinks below its cell's top when
/// air is above, so shorelines and waterfalls read as a recessed meniscus
/// instead of a full cube flush with the terrain.
pub const WATER_TOP_RECESS: f32 = 0.12;

/// Both render passes of one chunk (Lod0 or coarse): opaque solids first,
/// blended water second. The water mesh is empty for chunks without water, so
/// the client can skip spawning a water entity entirely.
#[derive(Clone, Debug, Default)]
pub struct ChunkMeshes {
    pub opaque: ChunkMesh,
    pub water: ChunkMesh,
}

/// Meshes a padded snapshot with greedy sub-face merging, split into the
/// opaque and water passes (see [`Pass`]). For each of the 6 face directions
/// and 32 planes, exposed cells are covered by maximal rectangles of equal
/// `block_id` **and** identical per-corner light.
///
/// The light merge rule is what keeps smooth vertex lighting exact: a merged
/// rectangle only interpolates its four corners, so it is only allowed when
/// every sub-face inside it would have shaded identically anyway. Flat,
/// evenly-lit terrain still collapses to one quad per face; AO corners and
/// light gradients split rectangles down to the sub-face that needs them. A
/// flat ocean surface is evenly lit, so it merges to exactly one quad per
/// chunk.
pub fn mesh_padded_split(padded: &PaddedChunk) -> ChunkMeshes {
    ChunkMeshes {
        opaque: mesh_padded_pass(padded, Pass::Opaque),
        water: mesh_padded_pass(padded, Pass::Water),
    }
}

/// Meshes a padded snapshot with greedy sub-face merging (opaque pass only).
/// See [`mesh_padded_split`] for the full dual-pass entry point.
pub fn mesh_padded(padded: &PaddedChunk) -> ChunkMesh {
    mesh_padded_pass(padded, Pass::Opaque)
}

/// Meshes only crisp (non-smooth-terrain or multi-scale `S2`/`S4`) blocks in
/// `padded`. Natural 1×1 terrain cells are omitted so they can be rendered by
/// [`crate::surface_nets`] without z-fighting; crisp blocks cull only against
/// other crisp blocks so slopes meeting a building never expose holes.
pub fn mesh_padded_crisp(padded: &PaddedChunk) -> ChunkMesh {
    mesh_padded_pass_inner(padded, Pass::Opaque, true)
}

fn mesh_padded_pass(padded: &PaddedChunk, pass: Pass) -> ChunkMesh {
    mesh_padded_pass_inner(padded, pass, false)
}

fn mesh_padded_pass_inner(padded: &PaddedChunk, pass: Pass, crisp_only: bool) -> ChunkMesh {
    let is_crisp_cell = |c: CellData| -> bool {
        blocks::is_opaque(c.block_id)
            && (c.is_player_placed() || !blocks::is_smooth_terrain(c.block_id) || c.size > 1)
    };
    let recess = if pass == Pass::Water { WATER_TOP_RECESS } else { 0.0 };
    let mut mesh = ChunkMesh::default();
    // Reused per plane: corner light for every exposed cell of the plane.
    let mut corners: Vec<Corners> = vec![[VertexLight::default(); 4]; CHUNK_SIZE * CHUNK_SIZE];
    for face in &FACE_SPECS {
        let n = face.dir.normal();
        // The face's three axes are a permutation of {x, y, z}.
        let n_axis = 3 - face.u_axis - face.v_axis;
        for k in 0..CHUNK_SIZE as i32 {
            // Water must not emit translucent vertical/bottom curtains against
            // unloaded chunk halos (e.g. the outer rim of Lod0 facing Lod1);
            // the `+Y` surface is always kept even when the sky chunk above is
            // absent.
            if pass == Pass::Water && face.dir != FaceDir::Py && !padded.has_neighbor(face.dir) {
                let on_boundary = (n[n_axis] < 0 && k == 0)
                    || (n[n_axis] > 0 && k == CHUNK_SIZE as i32 - 1);
                if on_boundary {
                    continue;
                }
            }
            // block_id grid of exposed cells on this plane; 0 = not exposed.
            let mut ids = [0u16; CHUNK_SIZE * CHUNK_SIZE];
            let mut exposed = false;
            for v in 0..CHUNK_SIZE as i32 {
                for u in 0..CHUNK_SIZE as i32 {
                    let mut p = IVec3::ZERO;
                    p[n_axis] = k;
                    p[face.u_axis] = u;
                    p[face.v_axis] = v;
                    let cell = padded.get(p + IVec3::ONE);
                    let neighbor = padded.get(p + IVec3::ONE + n);
                    let emit = if crisp_only {
                        is_crisp_cell(cell) && !is_crisp_cell(neighbor)
                    } else {
                        pass.owns(cell.block_id) && !pass.occludes(neighbor.block_id)
                    };
                    if emit {
                        ids[v as usize * CHUNK_SIZE + u as usize] = cell.block_id;
                        exposed = true;
                    }
                }
            }
            if !exposed {
                continue;
            }

            // Per-corner smooth light + AO for every exposed sub-face.
            for v in 0..CHUNK_SIZE as i32 {
                for u in 0..CHUNK_SIZE as i32 {
                    let i = v as usize * CHUNK_SIZE + u as usize;
                    if ids[i] == 0 {
                        continue;
                    }
                    let mut forward = IVec3::ONE + n;
                    forward[n_axis] += k;
                    forward[face.u_axis] += u;
                    forward[face.v_axis] += v;
                    corners[i] = [
                        corner_light(padded, forward, face.u_axis, face.v_axis, 0, 0, true),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 1, 0, true),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 0, 1, true),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 1, 1, true),
                    ];
                }
            }

            // Greedy rectangle cover: grow each new rectangle right, then down
            // while every cell matches the seed's block_id, is unclaimed, and
            // carries the seed's exact corner light.
            let mut claimed = [false; CHUNK_SIZE * CHUNK_SIZE];
            for v in 0..CHUNK_SIZE {
                for u in 0..CHUNK_SIZE {
                    let i = v * CHUNK_SIZE + u;
                    if ids[i] == 0 || claimed[i] {
                        continue;
                    }
                    let id = ids[i];
                    let seed = uniform_corners(&corners[i]);
                    let same = |cell: usize| -> bool {
                        ids[cell] == id
                            && !claimed[cell]
                            && seed.is_some()
                            && uniform_corners(&corners[cell]) == seed
                    };

                    let mut w = 1;
                    while u + w < CHUNK_SIZE && same(v * CHUNK_SIZE + u + w) {
                        w += 1;
                    }
                    let mut h = 1;
                    while v + h < CHUNK_SIZE {
                        let row = (v + h) * CHUNK_SIZE + u;
                        if (0..w).all(|du| same(row + du)) {
                            h += 1;
                        } else {
                            break;
                        }
                    }
                    for dv in 0..h {
                        for du in 0..w {
                            claimed[(v + dv) * CHUNK_SIZE + u + du] = true;
                        }
                    }

                    let mut min = IVec3::ZERO;
                    min[n_axis] = k;
                    min[face.u_axis] = u as i32;
                    min[face.v_axis] = v as i32;
                    let mut dim = IVec3::ONE;
                    dim[face.u_axis] = w as i32;
                    dim[face.v_axis] = h as i32;
                    let off = padded.get(min + IVec3::ONE).unpack_offset();
                    let uv_base = [off[face.u_axis] as f32, off[face.v_axis] as f32];
                    // A merged rectangle is uniform by construction; a lone
                    // cell keeps its four (possibly different) corners,
                    // reordered to match `face.corners`.
                    let quad = match seed {
                        Some(v) => [v; 4],
                        None => std::array::from_fn(|idx| {
                            let c = face.corners[idx];
                            corners[i][c[face.u_axis] as usize + 2 * c[face.v_axis] as usize]
                        }),
                    };
                    mesh.push_quad(face, min, dim, uv_base, id, quad, recess);
                }
            }
        }
    }
    mesh
}

/// Convenience: snapshot + mesh one chunk of `world` in one call (opaque pass
/// only — see [`mesh_chunk_split`] for both passes).
pub fn mesh_chunk(world: &VoxelWorld, coord: IVec3) -> ChunkMesh {
    mesh_padded(&PaddedChunk::from_world(world, coord))
}

/// Convenience: snapshot + mesh one chunk of `world` into both render passes.
pub fn mesh_chunk_split(world: &VoxelWorld, coord: IVec3) -> ChunkMeshes {
    mesh_padded_split(&PaddedChunk::from_world(world, coord))
}

// -- Coarse (LOD) meshing -----------------------------------------------------

/// Options for [`mesh_lod`].
pub struct LodMeshOptions {
    /// World-space edge length of one macro-cell (`level.step() as f32`).
    pub scale: f32,
    /// Emit crack-sealing skirts on the `+X, -X, +Z, -Z` outer boundary sides
    /// (in [`LOD_SIDES`] order) — the sides that face a finer LOD ring.
    pub skirts: [bool; 4],
}

/// How far (in `scale` units) a boundary skirt hangs below its cell's bottom.
pub const SKIRT_DROP: f32 = 0.5;

/// Outward offset (world units) applied to boundary faces on skirted sides so
/// coarse geometry always wins the depth test against a coplanar finer-ring
/// face at the same ring boundary plane.
pub const SEAM_NUDGE: f32 = 0.05;

/// Meshes a padded coarse grid at `scale` world units per macro-cell (opaque
/// pass only; see [`mesh_lod_split`] for both passes).
///
/// Structurally this is [`mesh_padded`] on a `dim³` grid with every position
/// and UV multiplied by `scale`, so a distant `4x4` or `8x8` terrain block
/// tiles the texture like an equivalently sized full-detail block instead of
/// stretching it. Greedy rectangles merge adjacent exposed faces that share
/// both `block_id` and per-corner light, keeping vertex counts minimal at
/// long render distances. When `skirts` are enabled on a side, the bottommost
/// exposed boundary face of each column also extrudes a downward skirt sealing
/// the T-junction slot against the finer ring, and that side's faces are
/// nudged outward to defeat coplanar z-fighting.
pub fn mesh_lod(grid: &PaddedLodGrid, opts: &LodMeshOptions) -> ChunkMesh {
    let mut mesh = mesh_lod_pass(grid, opts, Pass::Opaque);
    if opts.skirts.iter().any(|s| *s) {
        emit_border_skirts(&mut mesh, grid, opts);
        apply_seam_nudge(&mut mesh, grid.dim(), opts);
    }
    mesh
}

/// [`mesh_lod`] split into opaque and water passes. Coarse water keeps the
/// same greedy merge (a flat distant ocean is one quad) but gets no skirts:
/// the crack seal matters for opaque terrain silhouettes against the finer
/// ring, and blended water seams are invisible under the distance fog anyway.
pub fn mesh_lod_split(grid: &PaddedLodGrid, opts: &LodMeshOptions) -> ChunkMeshes {
    ChunkMeshes {
        opaque: mesh_lod(grid, opts),
        water: mesh_lod_pass(grid, opts, Pass::Water),
    }
}

fn mesh_lod_pass(grid: &PaddedLodGrid, opts: &LodMeshOptions, pass: Pass) -> ChunkMesh {
    let dim = grid.dim();
    let scale = opts.scale;
    let recess = if pass == Pass::Water { WATER_TOP_RECESS } else { 0.0 };
    let plane = dim * dim;
    let mut mesh = ChunkMesh::default();
    let mut corners: Vec<Corners> = vec![[VertexLight::default(); 4]; plane];
    for face in &FACE_SPECS {
        let n = face.dir.normal();
        let n_axis = 3 - face.u_axis - face.v_axis;
        for k in 0..dim as i32 {
            // Suppress translucent vertical water curtains along ring-transition
            // boundaries where the neighbor at this LOD level is absent.
            if pass == Pass::Water && face.dir != FaceDir::Py && !grid.has_neighbor(face.dir) {
                let on_boundary =
                    (n[n_axis] < 0 && k == 0) || (n[n_axis] > 0 && k == dim as i32 - 1);
                if on_boundary {
                    continue;
                }
            }
            let mut ids = vec![0u16; plane];
            let mut exposed = false;
            for v in 0..dim as i32 {
                for u in 0..dim as i32 {
                    let mut p = IVec3::ZERO;
                    p[n_axis] = k;
                    p[face.u_axis] = u;
                    p[face.v_axis] = v;
                    let cell = grid.get(p + IVec3::ONE);
                    if pass.owns(cell.block_id)
                        && !pass.occludes(grid.get(p + IVec3::ONE + n).block_id)
                    {
                        ids[v as usize * dim + u as usize] = cell.block_id;
                        exposed = true;
                    }
                }
            }
            if !exposed {
                continue;
            }

            for v in 0..dim as i32 {
                for u in 0..dim as i32 {
                    let i = v as usize * dim + u as usize;
                    if ids[i] == 0 {
                        continue;
                    }
                    let mut forward = IVec3::ONE + n;
                    forward[n_axis] += k;
                    forward[face.u_axis] += u;
                    forward[face.v_axis] += v;
                    corners[i] = [
                        // No AO at coarse scale: see `corner_light`.
                        corner_light(grid, forward, face.u_axis, face.v_axis, 0, 0, false),
                        corner_light(grid, forward, face.u_axis, face.v_axis, 1, 0, false),
                        corner_light(grid, forward, face.u_axis, face.v_axis, 0, 1, false),
                        corner_light(grid, forward, face.u_axis, face.v_axis, 1, 1, false),
                    ];
                }
            }

            let mut claimed = vec![false; plane];
            for v in 0..dim {
                for u in 0..dim {
                    let i = v * dim + u;
                    if ids[i] == 0 || claimed[i] {
                        continue;
                    }
                    let id = ids[i];
                    let seed = uniform_corners(&corners[i]);
                    let same = |cell: usize| -> bool {
                        ids[cell] == id
                            && !claimed[cell]
                            && seed.is_some()
                            && uniform_corners(&corners[cell]) == seed
                    };

                    let mut w = 1;
                    while u + w < dim && same(v * dim + u + w) {
                        w += 1;
                    }
                    let mut h = 1;
                    while v + h < dim {
                        let row = (v + h) * dim + u;
                        if (0..w).all(|du| same(row + du)) {
                            h += 1;
                        } else {
                            break;
                        }
                    }
                    for dv in 0..h {
                        for du in 0..w {
                            claimed[(v + dv) * dim + u + du] = true;
                        }
                    }

                    let mut min = IVec3::ZERO;
                    min[n_axis] = k;
                    min[face.u_axis] = u as i32;
                    min[face.v_axis] = v as i32;
                    let quad = match seed {
                        Some(v) => [v; 4],
                        None => std::array::from_fn(|idx| {
                            let c = face.corners[idx];
                            corners[i][c[face.u_axis] as usize + 2 * c[face.v_axis] as usize]
                        }),
                    };
                    let mut dimv = IVec3::ONE;
                    dimv[face.u_axis] = w as i32;
                    dimv[face.v_axis] = h as i32;
                    mesh.push_quad_scaled(face, min, dimv, scale, id, quad, face.shade, recess);
                }
            }
        }
    }
    mesh
}

/// Emits the downward crack-sealing skirts on flagged boundary sides.
///
/// For each solid cell on the side's boundary plane whose outward neighbor is
/// air (exposed side face) *and* whose cell below is not solid (bottom edge of
/// the exposed run — otherwise the skirt would z-fight with the cell below's
/// own face), a vertical quad hangs `SKIRT_DROP * scale` below the cell in the
/// face plane, carrying the cell's material and light.
fn emit_border_skirts(mesh: &mut ChunkMesh, grid: &PaddedLodGrid, opts: &LodMeshOptions) {
    let dim = grid.dim() as i32;
    let scale = opts.scale;
    let drop = SKIRT_DROP * scale;
    // (side, boundary axis, boundary cell index, outward sign, u-axis)
    let sides = [
        (FaceDir::Px, 0usize, dim - 1, 1i32, 2usize),
        (FaceDir::Nx, 0usize, 0, -1, 2),
        (FaceDir::Pz, 2usize, dim - 1, 1, 0),
        (FaceDir::Nz, 2usize, 0, -1, 0),
    ];
    for (si, (dir, axis, plane_cell, sign, u_axis)) in sides.into_iter().enumerate() {
        if !opts.skirts[si] {
            continue;
        }
        for h in 0..dim {
            // `h` walks the side's horizontal axis; `y` the vertical one.
            for y in 0..dim {
                let mut cell_p = IVec3::ONE;
                cell_p[axis] = plane_cell + 1;
                cell_p[u_axis] = h + 1;
                cell_p[1] = y + 1;
                let cell = grid.get(cell_p);
                if cell.is_air() {
                    continue;
                }
                let mut out = cell_p;
                out[axis] += sign;
                if !grid.get(out).is_air() {
                    continue; // face culled by a same-level neighbor
                }
                if y > 0 {
                    let mut below = cell_p;
                    below[1] -= 1;
                    if !grid.get(below).is_air() {
                        continue; // the cell below's own face already covers this edge
                    }
                }

                let plane = if sign > 0 {
                    (plane_cell + 1) as f32 * scale
                } else {
                    0.0
                };
                let (u0, u1) = (h as f32 * scale, (h + 1) as f32 * scale);
                let (v0, v_lo) = (y as f32 * scale, y as f32 * scale - drop);
                // CCW seen from outside, per side (see tests for winding proof).
                let corners = match dir {
                    FaceDir::Px => [
                        [plane, v_lo, u0],
                        [plane, v0, u0],
                        [plane, v0, u1],
                        [plane, v_lo, u1],
                    ],
                    FaceDir::Nx => [
                        [plane, v_lo, u0],
                        [plane, v_lo, u1],
                        [plane, v0, u1],
                        [plane, v0, u0],
                    ],
                    FaceDir::Pz => [
                        [u0, v_lo, plane],
                        [u1, v_lo, plane],
                        [u1, v0, plane],
                        [u0, v0, plane],
                    ],
                    FaceDir::Nz => [
                        [u0, v_lo, plane],
                        [u0, v0, plane],
                        [u1, v0, plane],
                        [u1, v_lo, plane],
                    ],
                    _ => unreachable!("skirts are horizontal sides only"),
                };
                mesh.push_skirt_quad(dir, corners, (u_axis, 1), cell.block_id, cell.light_level());
            }
        }
    }
}

/// Pushes every vertex on a skirted boundary plane `SEAM_NUDGE` outward so the
/// coarse chunk stays watertight (top, bottom, perpendicular side faces, and
/// boundary wall + skirt all move together) and overlaps the adjacent finer
/// ring by `SEAM_NUDGE` — defeating both coplanar z-fighting and T-junction
/// cracks along the ring seam.
fn apply_seam_nudge(mesh: &mut ChunkMesh, dim: usize, opts: &LodMeshOptions) {
    let outer = dim as f32 * opts.scale;
    let sides = [
        (opts.skirts[0], 0usize, outer, 1.0f32),
        (opts.skirts[1], 0, 0.0, -1.0),
        (opts.skirts[2], 2, outer, 1.0),
        (opts.skirts[3], 2, 0.0, -1.0),
    ];
    for (enabled, axis, plane, sign) in sides {
        if !enabled {
            continue;
        }
        for v in mesh.vertices.iter_mut() {
            if (v.position[axis] - plane).abs() < 1e-4 {
                v.position[axis] += sign * SEAM_NUDGE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BlockSize;

    fn world_with_chunks(coords: &[IVec3]) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for &c in coords {
            world.ensure_chunk(c);
        }
        world
    }

    /// Solid dirt floor filling `y = 0..=3` of every listed chunk. Blocks set on
    /// it have their undersides culled and their sides evenly sky-lit, which is
    /// what the quad-count gates need to stay merge-invariant.
    fn add_floor(world: &mut VoxelWorld, coords: &[IVec3]) {
        let dirt = CellData { block_id: 1, size: 1, anchor_offset: 0 };
        for &c in coords {
            if !world.is_loaded(c) {
                world.ensure_chunk(c);
            }
            world
                .chunk_mut(c)
                .unwrap()
                .fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 3, 31), dirt);
        }
    }

    /// Loaded (optionally floored) world with both light channels computed.
    fn lit_world(coords: &[IVec3], floor: bool) -> VoxelWorld {
        let mut world = world_with_chunks(coords);
        if floor {
            add_floor(&mut world, coords);
        }
        world.relight_all();
        world
    }

    /// Quads whose vertices have the given normal and lie in the plane at
    /// `plane` along `axis` (0=x, 1=y, 2=z).
    fn count_quads(mesh: &ChunkMesh, normal: IVec3, axis: usize, plane: f32) -> usize {
        let n = [normal.x as f32, normal.y as f32, normal.z as f32];
        mesh.vertices
            .chunks(4)
            .filter(|quad| quad[0].normal == n && quad[0].position[axis] == plane)
            .count()
    }

    /// Total unit-cell area covered by quads on a plane (merged rectangles
    /// count their full extent, so this measures exposed sub-faces regardless
    /// of how greedily they were merged).
    fn covered_area(mesh: &ChunkMesh, normal: IVec3, axis: usize, plane: f32) -> usize {
        let n = [normal.x as f32, normal.y as f32, normal.z as f32];
        let in_plane: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
        mesh.vertices
            .chunks(4)
            .filter(|quad| quad[0].normal == n && quad[0].position[axis] == plane)
            .map(|quad| {
                let span = |a: usize| {
                    let xs: Vec<f32> = quad.iter().map(|v| v.position[a]).collect();
                    xs.iter().fold(f32::MIN, |m, &x| m.max(x))
                        - xs.iter().fold(f32::MAX, |m, &x| m.min(x))
                };
                (span(in_plane[0]) * span(in_plane[1])).round() as usize
            })
            .sum()
    }

    // -- Gate (a): 2x2 abutting a 4x4 exposes 12 sub-faces, not 16 -----------

    #[test]
    fn s2_against_s4_face_exposes_12_subfaces() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(0, 0, 0), 1, BlockSize::S4).unwrap();
        // Flush against the 4x4's +X face: covers 4 of its 16 face cells.
        world.place_block(IVec3::new(4, 0, 0), 2, BlockSize::S2).unwrap();

        let mesh = mesh_chunk(&world, IVec3::ZERO);
        // The 4x4's +X face plane is x = 4.0.
        assert_eq!(covered_area(&mesh, IVec3::X, 0, 4.0), 12);
    }

    #[test]
    fn four_s1_against_s4_face_exposes_12_subfaces() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(0, 0, 0), 1, BlockSize::S4).unwrap();
        // Four 1x1 grass blocks covering a 2x2 patch of the +Z face plane z = 4.
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            world.place_block(IVec3::new(x, y, 4), 3, BlockSize::S1).unwrap();
        }
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        assert_eq!(covered_area(&mesh, IVec3::Z, 2, 4.0), 12);
    }

    // -- Gate (Phase 5): greedy merge quad counts -----------------------------
    //
    // Merging requires identical per-corner light as well as an equal
    // `block_id`, so the gates assert on the faces that are provably evenly lit
    // (top + four sides of a block floating in sky-lit air). A face that is
    // genuinely shaded — a block's underside, where light has to bend around
    // the block — stays subdivided, which is the point.

    /// A lone 4x4x4 in evenly sky-lit air: five faces merge to one rectangle
    /// each, and the total stays far below the 96 unmerged sub-faces.
    #[test]
    fn lone_s4_merges_each_evenly_lit_face_to_one_quad() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(4, 4, 4), 1, BlockSize::S4).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);

        assert_eq!(count_quads(&mesh, IVec3::Y, 1, 8.0), 1, "+Y top");
        assert_eq!(count_quads(&mesh, IVec3::X, 0, 8.0), 1, "+X side");
        assert_eq!(count_quads(&mesh, IVec3::NEG_X, 0, 4.0), 1, "-X side");
        assert_eq!(count_quads(&mesh, IVec3::Z, 2, 8.0), 1, "+Z side");
        assert_eq!(count_quads(&mesh, IVec3::NEG_Z, 2, 4.0), 1, "-Z side");
        // All 16 underside sub-faces are still there, just not as one quad.
        assert_eq!(covered_area(&mesh, IVec3::NEG_Y, 1, 4.0), 16);
        assert!(mesh.quad_count() <= 21, "merged everywhere it can: {}", mesh.quad_count());
    }

    #[test]
    fn lone_s1_meshes_6_quads() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        assert_eq!(mesh_chunk(&world, IVec3::ZERO).quad_count(), 6);
    }

    #[test]
    fn adjacent_s1_pair_culls_shared_faces() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        world.place_block(IVec3::new(6, 5, 5), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        // Shared faces cull (6 + 6 - 2), and each evenly lit face pair merges
        // into one 2x1 rectangle.
        assert_eq!(count_quads(&mesh, IVec3::Y, 1, 6.0), 1, "+Y merges");
        assert_eq!(count_quads(&mesh, IVec3::X, 0, 7.0), 1, "+X");
        assert_eq!(count_quads(&mesh, IVec3::NEG_X, 0, 5.0), 1, "-X");
        assert_eq!(count_quads(&mesh, IVec3::Z, 2, 6.0), 1, "+Z");
        assert_eq!(count_quads(&mesh, IVec3::NEG_Z, 2, 5.0), 1, "-Z");
        assert_eq!(covered_area(&mesh, IVec3::Y, 1, 6.0), 2);
    }

    #[test]
    fn row_of_four_s1_merges_to_one_quad_per_face() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        for x in 5..9 {
            world.place_block(IVec3::new(x, 5, 5), 1, BlockSize::S1).unwrap();
        }
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        // 1x1x4 bar: every evenly lit face is a single merged rectangle.
        assert_eq!(count_quads(&mesh, IVec3::Y, 1, 6.0), 1);
        assert_eq!(count_quads(&mesh, IVec3::Z, 2, 6.0), 1);
        assert_eq!(count_quads(&mesh, IVec3::NEG_Z, 2, 5.0), 1);
        assert_eq!(covered_area(&mesh, IVec3::Y, 1, 6.0), 4);
    }

    #[test]
    fn greedy_merge_does_not_cross_block_ids() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        world.place_block(IVec3::new(6, 5, 5), 3, BlockSize::S1).unwrap();
        // The +Y face plane y = 6 holds two 1x1 cells of different materials:
        // they must stay two separate quads.
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        assert_eq!(count_quads(&mesh, IVec3::Y, 1, 6.0), 2);
        assert_eq!(covered_area(&mesh, IVec3::Y, 1, 6.0), 2);
    }

    #[test]
    fn light_gradient_splits_a_merged_face() {
        // A lantern lights the wall it sits in unevenly, so the greedy cover
        // must break the rectangle down instead of stretching one gradient
        // across the whole wall.
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        add_floor(&mut world, &[IVec3::ZERO]);
        world.relight_all();
        for y in 4..8 {
            for x in 4..12 {
                world.place_block(IVec3::new(x, y, 4), 1, BlockSize::S1).unwrap();
            }
        }
        world.place_block(IVec3::new(7, 5, 5), crate::chunk::LANTERN, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        assert!(
            count_quads(&mesh, IVec3::Z, 2, 5.0) > 1,
            "light falloff must split the wall into multiple quads"
        );
    }

    #[test]
    fn cross_chunk_neighbors_cull_across_halo() {
        let mut world = lit_world(&[IVec3::ZERO, IVec3::X], false);
        // Straddles the seam: cells x = 30..34 in chunks 0 and 1.
        world.place_block(IVec3::new(30, 4, 4), 1, BlockSize::S4).unwrap();
        // The chunk-0 mesh must cull its +X face cells against chunk 1's halo.
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        // Chunk 0 holds cells x = 30, 31 of the block: 2 x 4 x 4 = 32 cells.
        // Exposed: -X face (one 4x4 rect) + side strips (2x4 rects), each one
        // merged quad; the +X face at x = 32 is culled by chunk 1's halo.
        assert_eq!(covered_area(&mesh, IVec3::X, 0, 32.0), 0);
        assert_eq!(count_quads(&mesh, IVec3::NEG_X, 0, 30.0), 1);
        assert_eq!(count_quads(&mesh, IVec3::Y, 1, 8.0), 1);
        assert_eq!(count_quads(&mesh, IVec3::Z, 2, 8.0), 1);
        assert_eq!(count_quads(&mesh, IVec3::NEG_Z, 2, 4.0), 1);
    }

    // -- Gate (b): UV tiling ----------------------------------------------------

    #[test]
    fn s4_face_uv_spans_0_to_4() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        // Kept off the chunk corner: neighbors there would be unloaded (dark),
        // which would legitimately subdivide the face.
        world.place_block(IVec3::new(4, 4, 4), 1, BlockSize::S4).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);

        // Greedy merge collapses the 16 sub-faces into one 4x4 rectangle.
        let face: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| v.normal == [1.0, 0.0, 0.0])
            .collect();
        assert_eq!(face.len(), 4);

        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for v in &face {
            lo = lo.min(v.uv[0]).min(v.uv[1]);
            hi = hi.max(v.uv[0]).max(v.uv[1]);
        }
        assert_eq!((lo, hi), (0.0, 4.0));

        // UV corners are the exact integer rectangle [0, 4] x [0, 4].
        for v in &face {
            for u in v.uv {
                assert!(
                    (0.0..=4.0).contains(&u) && (u - u.round()).abs() < 1e-6,
                    "uv {u} must be an integer in [0, 4]"
                );
            }
        }
    }

    #[test]
    fn s2_face_uv_spans_0_to_2() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(4, 4, 4), 1, BlockSize::S2).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let hi = mesh
            .vertices
            .iter()
            .filter(|v| v.normal == [1.0, 0.0, 0.0])
            .fold(0.0f32, |m, v| m.max(v.uv[0]).max(v.uv[1]));
        assert_eq!(hi, 2.0);
    }

    #[test]
    fn s1_uv_is_unit() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.uv.iter().all(|u| *u == 0.0 || *u == 1.0)));
    }

    // -- Winding sanity -----------------------------------------------------------

    #[test]
    fn quad_normals_match_triangle_winding() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        for tri in mesh.indices.chunks(3) {
            let [a, b, c] = [
                mesh.vertices[tri[0] as usize].position,
                mesh.vertices[tri[1] as usize].position,
                mesh.vertices[tri[2] as usize].position,
            ];
            let e1 = glam::Vec3::from(b) - glam::Vec3::from(a);
            let e2 = glam::Vec3::from(c) - glam::Vec3::from(a);
            let cross = e1.cross(e2);
            let n = glam::Vec3::from(mesh.vertices[tri[0] as usize].normal);
            assert!(cross.dot(n) > 0.0, "triangle winding must match normal");
        }
    }

    // -- Per-vertex light ---------------------------------------------------------

    /// Which diagonal a quad was triangulated along: 'a' = 0-2, 'b' = 1-3.
    fn quad_diagonal(mesh: &ChunkMesh, base: usize) -> char {
        let i = &mesh.indices[base..base + 6];
        let lo = i.iter().min().copied().unwrap();
        if i[0] == lo {
            'a'
        } else {
            'b'
        }
    }

    #[test]
    fn colors_are_one_per_vertex() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(5, 5, 5), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let colors = mesh.colors();
        assert_eq!(colors.len(), mesh.vertices.len());
        assert!(colors.iter().all(|c| c[3] == 1.0), "alpha stays opaque");
        assert!(
            colors.iter().all(|c| (0.0..=1.0).contains(&c[0]) && (0.0..=1.0).contains(&c[1])),
            "light channels must stay normalized"
        );
    }

    /// Four loaded chunks so every vertex of chunk `(0,0)` except its `-X`/`-Z`
    /// border has fully loaded light neighbors.
    const FOUR: [IVec3; 4] = [IVec3::ZERO, IVec3::X, IVec3::Z, IVec3::new(1, 0, 1)];

    #[test]
    fn open_sky_lands_in_the_red_channel() {
        let world = lit_world(&FOUR, true);
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        // The floor's top plane is fully exposed to the sky with nothing to
        // occlude it: full skylight, no blocklight. Vertices on the unloaded
        // `-X`/`-Z` border are excluded — those neighbors genuinely read dark.
        let top: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal == [0.0, 1.0, 0.0]
                    && v.position[1] == 4.0
                    && v.position[0] > 0.0
                    && v.position[2] > 0.0
            })
            .collect();
        assert!(!top.is_empty());
        assert!(
            top.iter().all(|v| v.color[0] == 1.0),
            "flat open ground must read as full skylight"
        );
        assert!(top.iter().all(|v| v.color[1] == 0.0), "nothing emits here");

        // Even vertices sitting directly on the unloaded -X/-Z chunk border
        // must stay at full skylight so the outer Lod0 ring edge does not draw
        // a 50%-dark seam line against Lod1.
        let border_top: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0] && v.position[1] == 4.0)
            .collect();
        assert!(
            border_top.iter().all(|v| v.color[0] == 1.0),
            "unloaded outer chunk boundary must not darken open-sky ground"
        );
        let border_riser: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| v.normal == [-1.0, 0.0, 0.0] && v.position[1] >= 3.0)
            .collect();
        assert!(
            border_riser.iter().all(|v| v.color[0] == 1.0),
            "top surface block wall facing an unloaded LOD ring must stay sky-lit"
        );
    }

    #[test]
    fn face_shade_follows_direction() {
        let mut world = lit_world(&[IVec3::ZERO], false);
        world.place_block(IVec3::new(16, 16, 16), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let shade_of = |n: [f32; 3]| -> f32 {
            mesh.vertices
                .iter()
                .find(|v| v.normal == n)
                .unwrap_or_else(|| panic!("no face {n:?}"))
                .color[2]
        };
        assert_eq!(shade_of([0.0, 1.0, 0.0]), face_shade(FaceDir::Py));
        assert_eq!(shade_of([0.0, -1.0, 0.0]), face_shade(FaceDir::Ny));
        assert_eq!(shade_of([1.0, 0.0, 0.0]), face_shade(FaceDir::Px));
        assert_eq!(shade_of([0.0, 0.0, -1.0]), face_shade(FaceDir::Nz));
        assert!(face_shade(FaceDir::Py) > face_shade(FaceDir::Pz));
        assert!(face_shade(FaceDir::Pz) > face_shade(FaceDir::Px));
        assert!(face_shade(FaceDir::Px) > face_shade(FaceDir::Ny));
    }

    #[test]
    fn corners_next_to_geometry_are_darker_than_open_ground() {
        let mut world = lit_world(&FOUR, true);
        // A pillar standing on the floor: the floor corners touching it are
        // occluded, the open ground is not.
        world.place_block(IVec3::new(16, 4, 16), 1, BlockSize::S1).unwrap();
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let top: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal == [0.0, 1.0, 0.0]
                    && v.position[1] == 4.0
                    && v.position[0] > 0.0
                    && v.position[2] > 0.0
            })
            .collect();
        let max = top.iter().fold(0.0f32, |m, v| m.max(v.color[0]));
        let min = top.iter().fold(1.0f32, |m, v| m.min(v.color[0]));
        let min_ao = top.iter().fold(1.0f32, |m, v| m.min(v.color[3]));
        let max_ao = top.iter().fold(0.0f32, |m, v| m.max(v.color[3]));
        assert_eq!(max, 1.0, "open ground keeps full light");
        assert_eq!(max_ao, 1.0, "open ground carries ao = 1.0 in alpha");
        assert!(min < max, "corners beside the pillar must be occluded ({min})");
        assert_eq!(min, min_ao, "alpha channel carries the exact baked AO factor");
        assert!(min >= AO_CURVE[0], "AO never drops below the curve floor");
    }

    #[test]
    fn blocklight_lands_in_the_green_channel() {
        // Sealed, sky-free box with a lantern: only the warm channel may light it.
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        let stone = CellData { block_id: 1, size: 1, anchor_offset: 0 };
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 31, 31), stone);
        for y in 8..16 {
            for x in 8..16 {
                for z in 8..16 {
                    let shell = x == 8 || x == 15 || z == 8 || z == 15 || y == 15;
                    if !shell {
                        world
                            .chunk_mut(IVec3::ZERO)
                            .unwrap()
                            .fill_box(IVec3::new(x, y, z), IVec3::new(x, y, z), CellData::AIR);
                    }
                }
            }
        }
        world
            .chunk_mut(IVec3::ZERO)
            .unwrap()
            .set(IVec3::new(11, 9, 11), CellData { block_id: crate::chunk::LANTERN, size: 1, anchor_offset: 0 });
        world.relight_all();

        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let lit: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| v.color[1] > 0.0)
            .collect();
        assert!(!lit.is_empty(), "lantern must light nearby vertices");
        assert!(
            mesh.vertices.iter().all(|v| v.color[0] == 0.0),
            "a sealed box cannot have skylight"
        );
    }

    #[test]
    fn quad_diagonal_follows_corner_ao() {
        // An L-shaped wall on the floor produces quads whose corner AO is
        // lopsided; the flip must actually trigger somewhere in the mesh.
        let mut world = lit_world(&[IVec3::ZERO], true);
        for x in 10..14 {
            world.place_block(IVec3::new(x, 4, 10), 1, BlockSize::S1).unwrap();
        }
        for z in 11..14 {
            world.place_block(IVec3::new(10, 4, z), 1, BlockSize::S1).unwrap();
        }
        let mesh = mesh_chunk(&world, IVec3::ZERO);
        let diagonals: Vec<char> = (0..mesh.indices.len() / 6)
            .map(|q| quad_diagonal(&mesh, q * 6))
            .collect();
        assert!(
            diagonals.contains(&'a') && diagonals.contains(&'b'),
            "both diagonals must appear once AO varies: {diagonals:?}"
        );
    }

    // -- Water pass ---------------------------------------------------------------

    use crate::blocks::WATER;

    /// A `w × w` water sheet, `depth` deep, sitting directly on the floor
    /// (`y = 0..=3`), so its surface lands at `surface_y`.
    fn water_pool(world: &mut VoxelWorld, surface_y: i32, w: i32, depth: i32) {
        for x in 0..w {
            for z in 0..w {
                for y in surface_y - depth..surface_y {
                    world.place_block(IVec3::new(x, y, z), WATER, BlockSize::S1).unwrap();
                }
            }
        }
    }

    #[test]
    fn water_faces_land_in_the_water_pass_not_the_opaque_pass() {
        let mut world = lit_world(&[IVec3::ZERO], true);
        water_pool(&mut world, 6, 4, 2);
        let meshes = mesh_chunk_split(&world, IVec3::ZERO);
        assert!(
            meshes.opaque.vertices.iter().all(|v| v.block_id != WATER),
            "no water vertices may leak into the opaque pass"
        );
        assert!(!meshes.water.vertices.is_empty(), "the pool must emit water faces");
        assert!(
            meshes.water.vertices.iter().all(|v| v.block_id == WATER),
            "the water pass holds only water"
        );
    }

    #[test]
    fn water_interior_faces_cull() {
        let mut world = lit_world(&[IVec3::ZERO], true);
        water_pool(&mut world, 6, 4, 2);
        let water = mesh_chunk_split(&world, IVec3::ZERO).water;
        // Interior water-water faces are culled: the only water faces are the
        // top surface (recessed) and the four outer side walls.
        assert_eq!(count_quads(&water, IVec3::Y, 1, 6.0 - WATER_TOP_RECESS), 1, "one merged top");
        assert_eq!(covered_area(&water, IVec3::Y, 1, 6.0 - WATER_TOP_RECESS), 16);
        assert_eq!(count_quads(&water, IVec3::Y, 1, 5.0), 0, "water-water contact is interior");
        assert_eq!(covered_area(&water, IVec3::NEG_Y, 1, 4.0), 0, "pool bottom is culled by the sand");
    }

    #[test]
    fn water_top_face_is_recessed() {
        let mut world = lit_world(&[IVec3::ZERO], true);
        water_pool(&mut world, 6, 4, 2);
        let water = mesh_chunk_split(&world, IVec3::ZERO).water;
        let top_y = water
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0])
            .map(|v| v.position[1])
            .fold(0.0f32, f32::max);
        assert!((top_y - (6.0 - WATER_TOP_RECESS)).abs() < 1e-6, "surface sinks by the recess");
        // Side walls keep their full height (they seal the recessed top).
        let side_top = water
            .vertices
            .iter()
            .filter(|v| v.normal == [1.0, 0.0, 0.0])
            .map(|v| v.position[1])
            .fold(0.0f32, f32::max);
        assert!((side_top - 6.0).abs() < 1e-6, "side faces stay flush");
    }

    #[test]
    fn flat_ocean_merges_to_one_quad_per_chunk() {
        // A full-chunk-wide ocean slice: 32x32 surface, evenly sky-lit, must
        // greedy-merge to a single quad.
        let mut world = lit_world(&[IVec3::ZERO], true);
        for x in 0..32 {
            for z in 0..32 {
                world.place_block(IVec3::new(x, 4, z), WATER, BlockSize::S1).unwrap();
            }
        }
        let water = mesh_chunk_split(&world, IVec3::ZERO).water;
        assert_eq!(
            count_quads(&water, IVec3::Y, 1, 5.0 - WATER_TOP_RECESS),
            1,
            "flat ocean surface = one quad"
        );
        assert_eq!(covered_area(&water, IVec3::Y, 1, 5.0 - WATER_TOP_RECESS), 32 * 32);
        assert_eq!(
            water.indices.len(),
            6,
            "unloaded neighbor halos must not emit vertical water boundary curtains"
        );
    }

    #[test]
    fn opaque_faces_exposed_to_water_are_meshed() {
        // The sand floor under the pool keeps its top faces: they are hidden
        // from the opaque pass only by air, and water is not opaque.
        let mut world = lit_world(&[IVec3::ZERO], true);
        water_pool(&mut world, 8, 4, 2);
        let opaque = mesh_chunk_split(&world, IVec3::ZERO).opaque;
        assert_eq!(covered_area(&opaque, IVec3::Y, 1, 4.0), 32 * 32, "lake bed stays visible");
    }

    #[test]
    fn water_corner_light_ignores_water_as_occluder() {
        // AO must not darken the ocean surface next to deeper water: water is
        // not an occluder, so every surface corner reads full sky and ao 1.
        let mut world = lit_world(&[IVec3::ZERO], true);
        water_pool(&mut world, 10, 8, 6);
        let water = mesh_chunk_split(&world, IVec3::ZERO).water;
        let top: Vec<&MeshVertex> = water
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0])
            .collect();
        assert!(!top.is_empty());
        assert!(top.iter().all(|v| v.color[0] == 1.0), "ocean surface reads full skylight");
        assert!(top.iter().all(|v| v.color[3] == 1.0), "water never occludes AO");
    }

    #[test]
    fn lod_water_pass_splits_from_opaque() {
        // A Lod1 chunk: solid stone bottom half, water slab on top. The water
        // macro-cells must land in the water mesh, the stone in the opaque one.
        let mut chunk = sky_air_chunk(LodLevel::Lod1);
        for z in 0..16 {
            for x in 0..16 {
                for y in 0..4 {
                    chunk.set(IVec3::new(x, y, z), lod_cell(1));
                }
                for y in 4..6 {
                    chunk.set(IVec3::new(x, y, z), LodCell { block_id: WATER, light: 15 << 4 });
                }
            }
        }
        let sky_below = sky_air_chunk(LodLevel::Lod1);
        let grid = PaddedLodGrid::from_chunk(
            &chunk,
            [None, None, None, None, None, Some(&sky_below)],
        );
        let opts = LodMeshOptions { scale: 2.0, skirts: [false; 4] };
        let meshes = mesh_lod_split(&grid, &opts);
        assert!(meshes.opaque.vertices.iter().all(|v| v.block_id == 1));
        assert!(!meshes.water.vertices.is_empty());
        assert!(meshes.water.vertices.iter().all(|v| v.block_id == WATER));
        // The coarse ocean surface merges to one quad, recessed by the same
        // meniscus as at full detail.
        assert_eq!(
            quads_at(&meshes.water, [0.0, 1.0, 0.0], 1, 12.0 - WATER_TOP_RECESS).len(),
            1,
            "coarse ocean surface = one quad"
        );
        assert_eq!(
            meshes.water.indices.len(),
            6,
            "missing LOD neighbors must not emit vertical water boundary curtains"
        );
    }

    // -- Coarse (LOD) meshing ---------------------------------------------------

    use crate::lod::{LodCell, LodChunk, LodLevel};

    fn lod_cell(id: u16) -> LodCell {
        LodCell { block_id: id, light: 15 << 4 }
    }

    /// A chunk whose air cells carry full skylight — what the terrain
    /// generator actually produces, and what `PaddedLodGrid`'s missing-
    /// neighbor halo reads as, so faces merge across chunk boundaries.
    fn sky_air_chunk(level: LodLevel) -> LodChunk {
        let mut chunk = LodChunk::new(level);
        let sky_air = LodCell {
            block_id: 0,
            light: crate::chunk::LightLevel::FULL_SKY.0,
        };
        for cell in chunk.cells.iter_mut() {
            *cell = sky_air;
        }
        chunk
    }

    /// Quads whose first vertex has the given normal and lies on `plane`
    /// along `axis`.
    fn quads_at(mesh: &ChunkMesh, normal: [f32; 3], axis: usize, plane: f32) -> Vec<[f32; 3]> {
        mesh.vertices
            .chunks(4)
            .filter(|q| q[0].normal == normal && (q[0].position[axis] - plane).abs() < 1e-4)
            .map(|q| q[0].position)
            .collect()
    }

    #[test]
    fn test_lod_mesher_scale_and_uvs() {
        // A lone solid macro-cell in a Lod2 chunk (step 4, dim 8).
        let mut chunk = LodChunk::new(LodLevel::Lod2);
        chunk.set(IVec3::new(0, 0, 0), lod_cell(1));
        let grid = PaddedLodGrid::from_chunk(&chunk, [None; 6]);
        let mesh = mesh_lod(&grid, &LodMeshOptions { scale: 4.0, skirts: [false; 4] });
        assert_eq!(
            mesh.quad_count(),
            5,
            "a lone macro-cell on the bottom layer has 5 faces (the missing -Y halo defaults to solid rock)"
        );

        let face: Vec<&MeshVertex> =
            mesh.vertices.iter().filter(|v| v.normal == [1.0, 0.0, 0.0]).collect();
        assert_eq!(face.len(), 4);
        for v in &face {
            assert_eq!(v.position[0], 4.0, "+X face sits at (cell + 1) * scale");
            for p in [v.position[1], v.position[2]] {
                assert!((0.0..=4.0).contains(&p), "quad positions span 4.0 world units");
            }
            for u in v.uv {
                assert!((0.0..=4.0).contains(&u), "UVs span 0.0..=4.0 (scale-tiled)");
            }
        }
        let hi = |get: &dyn Fn(&MeshVertex) -> f32| {
            face.iter().fold(0.0f32, |m, v| m.max(get(v)))
        };
        assert_eq!(hi(&|v| v.position[1]), 4.0);
        assert_eq!(hi(&|v| v.uv[0]), 4.0);
        assert_eq!(hi(&|v| v.uv[1]), 4.0);

        // A cell further along the grid lands at its scaled position.
        let mut chunk = LodChunk::new(LodLevel::Lod2);
        chunk.set(IVec3::new(2, 0, 0), lod_cell(1));
        let grid = PaddedLodGrid::from_chunk(&chunk, [None; 6]);
        let mesh = mesh_lod(&grid, &LodMeshOptions { scale: 4.0, skirts: [false; 4] });
        assert!(mesh
            .vertices
            .iter()
            .any(|v| v.normal == [1.0, 0.0, 0.0] && v.position[0] == 12.0));
    }

    #[test]
    fn test_lod_border_skirts() {
        // A lone solid cell on the +X boundary of a Lod1 chunk (step 2,
        // dim 16) whose outward side is air — the finer-ring side.
        let mut chunk = LodChunk::new(LodLevel::Lod1);
        chunk.set(IVec3::new(15, 3, 8), lod_cell(1));
        let grid = PaddedLodGrid::from_chunk(&chunk, [None; 6]);
        let base = mesh_lod(&grid, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        let skirted =
            mesh_lod(&grid, &LodMeshOptions { scale: 2.0, skirts: [true, false, false, false] });

        // Boundary faces on skirted sides are nudged outward by SEAM_NUDGE.
        let plane = 32.0 + SEAM_NUDGE;
        assert_eq!(quads_at(&base, [1.0, 0.0, 0.0], 0, 32.0).len(), 1, "the cell's own +X face");
        let on_plane = quads_at(&skirted, [1.0, 0.0, 0.0], 0, plane);
        assert_eq!(on_plane.len(), 2, "skirt adds one +X quad on the boundary plane");

        // The skirt hangs 0.5 * scale = 1.0 below the cell's bottom edge (y = 6).
        let skirt_min = skirted
            .vertices
            .chunks(4)
            .filter(|q| q[0].normal == [1.0, 0.0, 0.0] && (q[0].position[0] - plane).abs() < 1e-4)
            .flat_map(|q| q.iter().map(|v| v.position[1]))
            .fold(f32::MAX, f32::min);
        assert_eq!(skirt_min, 5.0, "skirt bottom = cell bottom - 0.5 * scale");
        assert_eq!(skirted.quad_count(), base.quad_count() + 1);

        // Every triangle (skirt included) winds consistently with its normal.
        for tri in skirted.indices.chunks(3) {
            let [a, b, c] = [
                glam::Vec3::from(skirted.vertices[tri[0] as usize].position),
                glam::Vec3::from(skirted.vertices[tri[1] as usize].position),
                glam::Vec3::from(skirted.vertices[tri[2] as usize].position),
            ];
            let cross = (b - a).cross(c - a);
            let n = glam::Vec3::from(skirted.vertices[tri[0] as usize].normal);
            assert!(cross.dot(n) > 0.0, "skirt winding must face outward");
        }

        // Top face on the skirted boundary extends out to meet the nudged side
        // wall so no SEAM_NUDGE-wide slot opens along the top edge.
        let top_max_x = skirted
            .vertices
            .iter()
            .filter(|v| v.normal == [0.0, 1.0, 0.0])
            .map(|v| v.position[0])
            .fold(f32::MIN, f32::max);
        assert!(
            (top_max_x - plane).abs() < 1e-4,
            "top face must meet nudged boundary wall at {plane}, got {top_max_x}"
        );

        // Unflagged sides keep exactly their own faces.
        assert_eq!(
            skirted.vertices.iter().filter(|v| v.normal == [-1.0, 0.0, 0.0]).count(),
            4,
            "-X face untouched, no skirt there"
        );

        // Circular ring staircase corner: two perpendicular skirted sides (+X
        // and +Z) on the corner cell (15, 3, 15) must nudge both boundary
        // planes together so the top face corner meets both walls watertight.
        let mut corner_chunk = LodChunk::new(LodLevel::Lod1);
        corner_chunk.set(IVec3::new(15, 3, 15), lod_cell(1));
        let corner_grid = PaddedLodGrid::from_chunk(&corner_chunk, [None; 6]);
        let dual = mesh_lod(
            &corner_grid,
            &LodMeshOptions { scale: 2.0, skirts: [true, false, true, false] },
        );
        let has_watertight_corner = dual.vertices.iter().any(|v| {
            v.normal == [0.0, 1.0, 0.0]
                && (v.position[0] - plane).abs() < 1e-4
                && (v.position[2] - plane).abs() < 1e-4
        });
        assert!(has_watertight_corner, "dual-skirt staircase corner must meet at ({plane}, _, {plane})");
    }

    #[test]
    fn skirt_only_seals_the_bottom_edge_of_a_run() {
        // Two stacked boundary cells: only the lower one (bottom of the
        // exposed run) gets a skirt — otherwise it would z-fight with the
        // upper cell's own face.
        let mut chunk = sky_air_chunk(LodLevel::Lod1);
        chunk.set(IVec3::new(15, 3, 8), lod_cell(1));
        chunk.set(IVec3::new(15, 2, 8), lod_cell(1));
        let grid = PaddedLodGrid::from_chunk(&chunk, [None; 6]);
        let base = mesh_lod(&grid, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        let skirted =
            mesh_lod(&grid, &LodMeshOptions { scale: 2.0, skirts: [true, false, false, false] });
        // The run merges to one 1x2 face per side; exactly one skirt hangs
        // below the run's bottom edge.
        assert_eq!(
            base.quad_count(),
            6,
            "stacked pair: shared faces culled, each face merges to one quad: {}",
            base.quad_count()
        );
        assert_eq!(skirted.quad_count(), base.quad_count() + 1);
        let skirt_min = skirted
            .vertices
            .chunks(4)
            .filter(|q| q[0].normal == [1.0, 0.0, 0.0]
                && (q[0].position[0] - (32.0 + SEAM_NUDGE)).abs() < 1e-4)
            .flat_map(|q| q.iter().map(|v| v.position[1]))
            .fold(f32::MAX, f32::min);
        assert_eq!(skirt_min, 3.0, "skirt seals below the run's bottom edge (y = 4)");
    }

    #[test]
    fn lod_greedy_merge_collapses_flat_coarse_terrain() {
        // Bottom half of a Lod2 chunk solid with uniform light: every face is
        // one evenly-lit rectangle, so the whole box collapses to 6 quads.
        let mut chunk = sky_air_chunk(LodLevel::Lod2);
        for z in 0..8 {
            for x in 0..8 {
                for y in 0..4 {
                    chunk.set(IVec3::new(x, y, z), lod_cell(3));
                }
            }
        }
        let sky_below = sky_air_chunk(LodLevel::Lod2);
        let grid = PaddedLodGrid::from_chunk(&chunk, [None, None, None, None, None, Some(&sky_below)]);
        let mesh = mesh_lod(&grid, &LodMeshOptions { scale: 4.0, skirts: [false; 4] });
        assert_eq!(
            mesh.quad_count(),
            6,
            "greedy merge across 8x8 macro-faces (with a sky-lit -Y neighbor the box keeps all 6 faces)"
        );
        assert_eq!(quads_at(&mesh, [0.0, 1.0, 0.0], 1, 16.0).len(), 1, "one merged top quad");
    }

    #[test]
    fn lod_neighbor_halo_culls_shared_boundary_faces() {
        // Two adjacent Lod1 chunks, both solid at their shared boundary: with
        // the neighbor supplied, neither draws faces into the seam.
        let mut a = LodChunk::new(LodLevel::Lod1);
        let mut b = LodChunk::new(LodLevel::Lod1);
        for y in 0..16 {
            a.set(IVec3::new(15, y, 8), lod_cell(1));
            b.set(IVec3::new(0, y, 8), lod_cell(1));
        }
        let alone = PaddedLodGrid::from_chunk(&a, [None; 6]);
        let meshed_alone = mesh_lod(&alone, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        assert!(
            quads_at(&meshed_alone, [1.0, 0.0, 0.0], 0, 32.0).len() >= 1,
            "without the neighbor the +X boundary face is drawn"
        );
        let with_n = PaddedLodGrid::from_chunk(&a, [Some(&b), None, None, None, None, None]);
        let meshed = mesh_lod(&with_n, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        assert!(
            quads_at(&meshed, [1.0, 0.0, 0.0], 0, 32.0).is_empty(),
            "the same-level neighbor must cull the shared face (no coplanar z-fight)"
        );
    }

    #[test]
    fn lod_vertical_halos_cull_stacked_seam_faces() {
        // Two vertically stacked Lod1 chunks (a mountain crossing the
        // `cy = 0` / `cy = 1` boundary): the lower chunk is fully solid, the
        // upper chunk solid in its bottom layer. The `+Y` halo must cull the
        // lower chunk's upward faces at the seam, and the solid-rock `-Y`
        // default must keep the world-floor underside from emitting false
        // floor faces.
        let mut lower = LodChunk::new(LodLevel::Lod1);
        for p in 0..lower.cells.len() {
            lower.cells[p] = lod_cell(3);
        }
        let mut upper = sky_air_chunk(LodLevel::Lod1);
        for z in 0..16 {
            for x in 0..16 {
                upper.set(IVec3::new(x, 0, z), lod_cell(3));
            }
        }
        let alone = PaddedLodGrid::from_chunk(&lower, [None; 6]);
        let meshed_alone = mesh_lod(&alone, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        assert_eq!(
            quads_at(&meshed_alone, [0.0, 1.0, 0.0], 1, 32.0).len(),
            1,
            "without the +Y neighbor the top layer emits its upward faces at the seam"
        );
        assert!(
            quads_at(&meshed_alone, [0.0, -1.0, 0.0], 1, 0.0).is_empty(),
            "the missing -Y halo defaults to solid rock: no false floor faces at y = 0"
        );
        let with_n = PaddedLodGrid::from_chunk(&lower, [None, None, None, None, Some(&upper), None]);
        let meshed = mesh_lod(&with_n, &LodMeshOptions { scale: 2.0, skirts: [false; 4] });
        assert!(
            quads_at(&meshed, [0.0, 1.0, 0.0], 1, 32.0).is_empty(),
            "the same-level +Y neighbor must cull the horizontal seam between stacked chunks"
        );
    }
}

