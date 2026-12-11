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

use glam::IVec3;

use crate::chunk::LightLevel;
use crate::types::{CellData, FaceDir, CHUNK_SIZE, PADDED_SIZE, PADDED_VOLUME};
use crate::world::VoxelWorld;

/// Flat 34^3 snapshot of a chunk plus a 1-cell halo from its 26 neighbors.
/// Unloaded neighbor cells read as air (and dark).
pub struct PaddedChunk {
    cells: Vec<CellData>,
    /// Packed light parallel to `cells`, so lighting stays lock-free too.
    light: Vec<u8>,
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

    /// Copies the chunk at `coord` plus its 1-cell halo from `world`.
    pub fn from_world(world: &VoxelWorld, coord: IVec3) -> Self {
        let origin = coord * CHUNK_SIZE as i32 - IVec3::ONE;
        let mut cells = vec![CellData::AIR; PADDED_VOLUME];
        let mut light = vec![0u8; PADDED_VOLUME];
        for z in 0..PADDED_SIZE as i32 {
            for y in 0..PADDED_SIZE as i32 {
                for x in 0..PADDED_SIZE as i32 {
                    let global = origin + IVec3::new(x, y, z);
                    let i = Self::index(IVec3::new(x, y, z));
                    cells[i] = world.get_cell(global).unwrap_or(CellData::AIR);
                    light[i] = world.get_light(global).unwrap_or(LightLevel::ZERO).0;
                }
            }
        }
        Self { cells, light }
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
    /// `face.corners`.
    fn push_quad(
        &mut self,
        face: &FaceSpec,
        min: IVec3,
        dim: IVec3,
        uv_base: [f32; 2],
        block_id: u16,
        corners: [VertexLight; 4],
    ) {
        let base = self.vertices.len() as u32;
        let n = face.dir.normal();
        let dims = [dim.x as f32, dim.y as f32, dim.z as f32];
        for (i, c) in face.corners.iter().enumerate() {
            self.vertices.push(MeshVertex {
                position: [
                    min.x as f32 + c[0] * dims[0],
                    min.y as f32 + c[1] * dims[1],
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
    /// Normalized `[skylight, blocklight, face shade, 1.0]` for the client.
    ///
    /// Solid cells are already excluded from the divisors, so walls cannot bleed
    /// darkness into the open air they enclose.
    fn color(self, shade: f32) -> [f32; 4] {
        let ao = AO_CURVE[self.ao as usize];
        let sky = self.sky_sum as f32 / self.sky_n.max(1) as f32 / 15.0 * ao;
        let block = self.block_sum as f32 / self.block_n.max(1) as f32 / 15.0 * ao;
        [sky, block, shade, 1.0]
    }
}

/// Light for one corner of the sub-face of `cell`, looking outward along `n`.
///
/// The four cells sharing that corner on the exterior side are the air cell in
/// front of the face (`forward_air`) plus `side1`, `side2` and `corner` one
/// step out along the face normal; `side1`/`side2`/`corner` are the occluders.
fn corner_light(
    padded: &PaddedChunk,
    forward: IVec3,
    u_axis: usize,
    v_axis: usize,
    du: usize,
    dv: usize,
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

    let side1_solid = !padded.get(side1).is_air();
    let side2_solid = !padded.get(side2).is_air();
    let corner_solid = !padded.get(corner).is_air();

    // Both occluders touching the same edge crush the corner completely.
    let ao = if side1_solid && side2_solid {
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
        let light = padded.get_light(pos);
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

/// Meshes a padded snapshot with greedy sub-face merging. For each of the 6
/// face directions and 32 planes, exposed cells are covered by maximal
/// rectangles of equal `block_id` **and** identical per-corner light.
///
/// The light merge rule is what keeps smooth vertex lighting exact: a merged
/// rectangle only interpolates its four corners, so it is only allowed when
/// every sub-face inside it would have shaded identically anyway. Flat,
/// evenly-lit terrain still collapses to one quad per face; AO corners and
/// light gradients split rectangles down to the sub-face that needs them.
pub fn mesh_padded(padded: &PaddedChunk) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    // Reused per plane: corner light for every exposed cell of the plane.
    let mut corners: Vec<Corners> = vec![[VertexLight::default(); 4]; CHUNK_SIZE * CHUNK_SIZE];
    for face in &FACE_SPECS {
        let n = face.dir.normal();
        // The face's three axes are a permutation of {x, y, z}.
        let n_axis = 3 - face.u_axis - face.v_axis;
        for k in 0..CHUNK_SIZE as i32 {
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
                    if !cell.is_air() && padded.get(p + IVec3::ONE + n).is_air() {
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
                        corner_light(padded, forward, face.u_axis, face.v_axis, 0, 0),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 1, 0),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 0, 1),
                        corner_light(padded, forward, face.u_axis, face.v_axis, 1, 1),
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
                    mesh.push_quad(face, min, dim, uv_base, id, quad);
                }
            }
        }
    }
    mesh
}

/// Convenience: snapshot + mesh one chunk of `world` in one call.
pub fn mesh_chunk(world: &VoxelWorld, coord: IVec3) -> ChunkMesh {
    mesh_padded(&PaddedChunk::from_world(world, coord))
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
        assert_eq!(max, 1.0, "open ground keeps full light");
        assert!(min < max, "corners beside the pillar must be occluded ({min})");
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
}

