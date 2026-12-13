//! Micro-voxel vegetation: grass, flowers, shrubs and multi-species trees
//! built from sub-voxel (`voxel_scale < 1`) micro-grids with their own LOD.
//!
//! Pure `voxel_core`: everything here — the [`MicroGrid`] mesher, the
//! procedural archetype library, deterministic per-chunk placement, and the
//! chunk-batch stamping — is deterministic from `(seed, chunk_coord,
//! terrain)` and unit-testable in milliseconds with zero Bevy deps.
//!
//! Design (see `plan-micro-voxel-vegetation.md`):
//!
//! * `CellData` stays strictly on the 1×1×1 shared grid; vegetation never
//!   touches `VoxelWorld` storage. Instead each chunk's vegetation is
//!   re-derived from the terrain heightmap, with a `cleared` set so mining the
//!   block under a tree (or burying it) suppresses that instance cleanly.
//! * Every `(VegKind, variant, VegLodLevel)` archetype is meshed ONCE into
//!   [`VegArchetypeLibrary`]; per-chunk meshing just stamps pre-meshed
//!   templates at `(world_pos, yaw, scale, tint)` — flat `Vec` transforms,
//!   ~0.3 ms per chunk on a compute thread.
//! * Vegetation LOD ([`VegLodLevel`]) is fully independent of terrain
//!   `LodLevel`: near = full micro-voxels, mid = 2× downsampled trees/shrubs
//!   (grass dropped), far = 4× coarse tree silhouettes only.
//! * Every baked vertex carries `sway_weight` (0 at trunk/roots → 1 at leaf
//!   and blade tips) plus its height above the instance base, so the client's
//!   wind shader can animate and distance-shrink grass without any CPU work.

use std::collections::HashSet;

use glam::IVec3;

use crate::lod::in_lod_disk;
use crate::terrain::{ColumnSample, SCREE_SLOPE, TerrainGenerator};
use crate::types::CHUNK_SIZE;

// -- Hashing & value noise ----------------------------------------------------

/// Splitmix-style 64-bit finalizer: the base of every deterministic hash here.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic per-position hash: `(seed, x, z, salt)` -> 64 bits.
#[inline]
pub fn veg_hash(seed: u32, x: i32, z: i32, salt: u32) -> u64 {
    mix64(
        (x as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (z as u32 as u64).rotate_left(32).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (seed as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ (salt as u64).wrapping_mul(0x27D4_EB2F_1656_67C5),
    )
}

/// A float in `[0, 1)` from a hash (top 24 bits, exactly representable).
#[inline]
fn unit(h: u64) -> f32 {
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Smooth bilinear value noise over the [`veg_hash`] lattice — the low-frequency
/// "forest density" / "meadow density" field. Returns `[0, 1]`.
fn value_noise(seed: u32, x: f32, z: f32, scale: f32, salt: u32) -> f32 {
    let gx = (x / scale).floor();
    let gz = (z / scale).floor();
    let fx = x / scale - gx;
    let fz = z / scale - gz;
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let lattice = |ix: f32, iz: f32| unit(veg_hash(seed, ix as i32, iz as i32, salt));
    let sx = smooth(fx);
    let sz = smooth(fz);
    let a = lattice(gx, gz);
    let b = lattice(gx + 1.0, gz);
    let c = lattice(gx, gz + 1.0);
    let d = lattice(gx + 1.0, gz + 1.0);
    (a * (1.0 - sx) + b * sx) * (1.0 - sz) + (c * (1.0 - sx) + d * sx) * sz
}

/// Tiny deterministic splitmix RNG for archetype construction (seeded per
/// `(kind, variant)` so every build of the library is byte-identical).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.0)
    }

    fn f(&mut self) -> f32 {
        unit(self.next())
    }

    /// Integer in `[lo, hi]` inclusive.
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        lo + (self.next() % (hi - lo + 1) as u64) as i32
    }
}

// -- Micro material palette -----------------------------------------------------

/// Micro-voxel material indices stored in a [`MicroGrid`] (`0` = air). The
/// client's vegetation shader receives the *resolved* albedo per vertex, so
/// these indices only need to be stable inside `voxel_core`.
pub const MAT_GRASS: u8 = 1;
pub const MAT_STEM: u8 = 2;
pub const MAT_FLOWER_YELLOW: u8 = 3;
pub const MAT_FLOWER_RED: u8 = 4;
pub const MAT_FLOWER_LAVENDER: u8 = 5;
pub const MAT_SHRUB_LEAF: u8 = 6;
pub const MAT_OAK_LEAF: u8 = 7;
pub const MAT_PINE_LEAF: u8 = 8;
pub const MAT_BIRCH_LEAF: u8 = 9;
pub const MAT_TRUNK: u8 = 10;
pub const MAT_PINE_BARK: u8 = 11;
pub const MAT_BIRCH_BARK: u8 = 12;

/// Linear-space base albedo for one micro material.
pub fn veg_material_rgb(mat: u8) -> [f32; 3] {
    match mat {
        MAT_GRASS => [0.16, 0.42, 0.13],
        MAT_STEM => [0.20, 0.36, 0.12],
        MAT_FLOWER_YELLOW => [0.85, 0.70, 0.12],
        MAT_FLOWER_RED => [0.75, 0.10, 0.10],
        MAT_FLOWER_LAVENDER => [0.55, 0.40, 0.80],
        MAT_SHRUB_LEAF => [0.26, 0.42, 0.17],
        MAT_OAK_LEAF => [0.22, 0.48, 0.17],
        MAT_PINE_LEAF => [0.14, 0.36, 0.20],
        MAT_BIRCH_LEAF => [0.32, 0.50, 0.19],
        MAT_TRUNK => [0.30, 0.20, 0.11],
        MAT_PINE_BARK => [0.24, 0.16, 0.10],
        MAT_BIRCH_BARK => [0.52, 0.51, 0.47],
        _ => [1.0, 0.0, 1.0], // unknown material: loud magenta, like unknown blocks
    }
}

/// `true` when a micro material sways in the wind (leaves, blades, blossoms;
/// trunks and bark stay rigid).
pub fn veg_material_sways(mat: u8) -> bool {
    !matches!(mat, MAT_TRUNK | MAT_PINE_BARK | MAT_BIRCH_BARK)
}

// -- VegKind / VegLodLevel ------------------------------------------------------

/// The procedural vegetation species this module can generate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VegKind {
    /// Small tuft of angled grass blades.
    GrassTuft,
    /// Stem + colored blossom.
    Wildflower,
    /// Irregular rounded micro-voxel bush.
    Shrub,
    /// Broadleaf oak: forked trunk + layered rounded crown.
    OakTree,
    /// Conical pine/spruce: slender trunk + tiered whorls.
    PineTree,
    /// Slender white-barked birch with a sparse high crown.
    BirchTree,
    /// Tall shoreline cattail/reed (crossed 2D sprite at lake edges).
    ShoreReed,
    /// Floating water lily pad on calm lake shallows (horizontal 2D sprite).
    LilyPad,
    /// Small subtle ground stone/rock scattered on grass & hillsides.
    GroundStone,
    /// Small smooth pebble scattered on sand beaches & shorelines.
    BeachPebble,
    /// Multi-faceted 3D rock boulder / cliff outcrop embedded in slopes & foothills.
    Boulder,
    /// 3D mossy fallen timber log / root cluster on forest floors.
    FallenLog,
}

impl VegKind {
    pub const ALL: [VegKind; 6] = [
        VegKind::GrassTuft,
        VegKind::Wildflower,
        VegKind::Shrub,
        VegKind::OakTree,
        VegKind::PineTree,
        VegKind::BirchTree,
    ];

    /// Number of pre-baked variants for this kind.
    pub fn variant_count(self) -> usize {
        match self {
            Self::GrassTuft => 4,
            Self::Wildflower => 3,
            Self::Shrub => 2,
            Self::OakTree => 4,
            Self::PineTree => 4,
            Self::BirchTree => 3,
            Self::ShoreReed => 1,
            Self::LilyPad => 1,
            Self::GroundStone => 3,
            Self::BeachPebble => 3,
            Self::Boulder => 3,
            Self::FallenLog => 2,
        }
    }

    /// `true` for the tree kinds (the only ones that survive to [`VegLodLevel::VegLod2`]).
    pub fn is_tree(self) -> bool {
        matches!(self, Self::OakTree | Self::PineTree | Self::BirchTree)
    }

    /// `true` for small ground/shoreline cover that only exists at
    /// [`VegLodLevel::VegLod0`] and gets the shader-side distance shrink.
    pub fn is_ground_cover(self) -> bool {
        matches!(
            self,
            Self::GrassTuft
                | Self::Wildflower
                | Self::ShoreReed
                | Self::LilyPad
                | Self::GroundStone
                | Self::BeachPebble
                | Self::Boulder
                | Self::FallenLog
        )
    }
}

/// Vegetation's own LOD ladder, independent of the terrain `LodLevel`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VegLodLevel {
    /// Near: full micro-voxel detail, every kind active.
    VegLod0 = 0,
    /// Mid: trees/shrubs downsampled 2×; grass and flowers dropped entirely.
    VegLod1 = 1,
    /// Far: trees only, downsampled 4× into a handful of coarse boxes.
    VegLod2 = 2,
}

impl VegLodLevel {
    pub const ALL: [VegLodLevel; 3] = [Self::VegLod0, Self::VegLod1, Self::VegLod2];

    /// Does `kind` still have geometry at this level?
    pub fn keeps(self, kind: VegKind) -> bool {
        match self {
            Self::VegLod0 => true,
            Self::VegLod1 => !kind.is_ground_cover(),
            Self::VegLod2 => kind.is_tree(),
        }
    }

    /// Micro-grid downsample applied to the Lod0 archetype at this level.
    fn downsample(self) -> u32 {
        match self {
            Self::VegLod0 => 1,
            Self::VegLod1 => 2,
            // 6x folds a tree into a 4–6 cell coarse silhouette (~a handful
            // of merged boxes), matching the plan's "ultra-cheap" far LOD.
            Self::VegLod2 => 6,
        }
    }
}

/// Ring radii (in chunks) for the dedicated vegetation LOD, mirroring
/// [`crate::lod::in_lod_disk`] circle math but on its own radii.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VegQuality {
    /// 2/7/18 — sparse distant forests, fewest veg chunks.
    Low,
    /// 3/10/26 — the shipped default (~830 m of trees).
    Medium,
    /// 4/12/32 — deepest vegetation view.
    High,
}

impl VegQuality {
    /// Disk radii in chunks: `[veg0, veg1, veg2]`.
    /// `veg0` = small grass/flowers/stones/boulders; `veg1` = mid 3D trees;
    /// `veg2` = far 2D crossed-card forest trees batched in 4×4 super-chunks
    /// all the way out to the distant mountains.
    pub fn radii(self) -> [i32; 3] {
        match self {
            Self::Low => [2, 7, 32],
            Self::Medium => [3, 10, 46],
            Self::High => [4, 12, 60],
        }
    }

    /// Parse the `--veg-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Concentric vegetation disk radii in chunks (plain data; the client holds it
/// on a `Resource`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VegLodConfig {
    /// The preset these radii came from (settings-screen display; write via
    /// [`VegLodConfig::apply_quality`] so radii and label stay in sync).
    #[allow(dead_code)]
    pub quality: VegQuality,
    /// Full-detail radius: all kinds active.
    pub lod0_radius: i32,
    /// Mid radius: trees/shrubs coarse, no grass.
    pub lod1_radius: i32,
    /// Far radius: coarse tree silhouettes only; beyond = culled.
    pub lod2_radius: i32,
}

impl Default for VegLodConfig {
    fn default() -> Self {
        Self::from_quality(VegQuality::Medium)
    }
}

impl VegLodConfig {
    /// Build the disk radii from a quality preset.
    pub fn from_quality(q: VegQuality) -> Self {
        let [r0, r1, r2] = q.radii();
        Self { quality: q, lod0_radius: r0, lod1_radius: r1, lod2_radius: r2 }
    }

    /// Retune the radii from `q` in place (the settings-screen write path).
    pub fn apply_quality(&mut self, q: VegQuality) {
        *self = Self::from_quality(q);
    }

    /// Target vegetation level for `column` relative to `center`; `None`
    /// beyond the outer disk (despawned).
    pub fn level_at(&self, center: IVec3, column: IVec3) -> Option<VegLodLevel> {
        if in_lod_disk(center, column, self.lod0_radius) {
            Some(VegLodLevel::VegLod0)
        } else if in_lod_disk(center, column, self.lod1_radius) {
            Some(VegLodLevel::VegLod1)
        } else if in_lod_disk(center, column, self.lod2_radius) {
            Some(VegLodLevel::VegLod2)
        } else {
            None
        }
    }
}

// -- MicroGrid ------------------------------------------------------------------

/// A small 3D box of `u8` micro-material indices (`0` = air) plus the world
/// size of one micro-voxel. Archetypes build one of these and call
/// [`Self::to_mesh`]; coarser vegetation LODs come from [`Self::downsample`].
#[derive(Clone)]
pub struct MicroGrid {
    /// Grid extents `(w, h, d)` in micro-voxels.
    pub dim: [u32; 3],
    /// World-space edge length of one micro-voxel (e.g. `0.25`).
    pub voxel_scale: f32,
    voxels: Vec<u8>,
}

impl MicroGrid {
    pub fn new(dim: [u32; 3], voxel_scale: f32) -> Self {
        let n = (dim[0] * dim[1] * dim[2]) as usize;
        Self { dim, voxel_scale, voxels: vec![0; n] }
    }

    #[inline]
    fn index(&self, x: u32, y: u32, z: u32) -> usize {
        (x + y * self.dim[0] + z * self.dim[0] * self.dim[1]) as usize
    }

    /// Material at `(x, y, z)`; out of bounds reads as air.
    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if x < 0 || y < 0 || z < 0 {
            return 0;
        }
        let (x, y, z) = (x as u32, y as u32, z as u32);
        if x >= self.dim[0] || y >= self.dim[1] || z >= self.dim[2] {
            return 0;
        }
        self.voxels[self.index(x, y, z)]
    }

    /// Set the material at `(x, y, z)`; out-of-bounds writes are ignored so
    /// builders can lean blades past the edge without bounds checks.
    pub fn set(&mut self, x: i32, y: i32, z: i32, mat: u8) {
        if x < 0 || y < 0 || z < 0 {
            return;
        }
        let (x, y, z) = (x as u32, y as u32, z as u32);
        if x >= self.dim[0] || y >= self.dim[1] || z >= self.dim[2] {
            return;
        }
        let i = self.index(x, y, z);
        self.voxels[i] = mat;
    }

    /// Fill the inclusive box `[min, max]` with `mat`.
    pub fn fill_box(&mut self, min: [i32; 3], max: [i32; 3], mat: u8) {
        for z in min[2].max(0)..=max[2] {
            for y in min[1].max(0)..=max[1] {
                for x in min[0].max(0)..=max[0] {
                    self.set(x, y, z, mat);
                }
            }
        }
    }

    /// Fold the grid into blocks of `f × f × f` micro-voxels (majority
    /// material, ties resolved toward the topmost cell so canopies keep their
    /// leaf crust). The result's `voxel_scale` is `f` times larger.
    pub fn downsample(&self, f: u32) -> MicroGrid {
        let dim = [
            self.dim[0].div_ceil(f),
            self.dim[1].div_ceil(f),
            self.dim[2].div_ceil(f),
        ];
        let mut out = MicroGrid::new(dim, self.voxel_scale * f as f32);
        for oz in 0..dim[2] {
            for oy in 0..dim[1] {
                for ox in 0..dim[0] {
                    let mut counts = [0u32; 16];
                    let mut best_mat = 0u8;
                    let mut best_count = 0u32;
                    for dz in 0..f {
                        for dy in 0..f {
                            for dx in 0..f {
                                let m = self.get(
                                    (ox * f + dx) as i32,
                                    (oy * f + dy) as i32,
                                    (oz * f + dz) as i32,
                                );
                                if m == 0 {
                                    continue;
                                }
                                let c = &mut counts[m as usize % 16];
                                *c += 1;
                                // `>=` keeps the topmost material on ties.
                                if *c >= best_count {
                                    best_count = *c;
                                    best_mat = m;
                                }
                            }
                        }
                    }
                    out.set(ox as i32, oy as i32, oz as i32, best_mat);
                }
            }
        }
        out
    }

    /// Corner ambient occlusion for a face cell: the classic 3-neighbor probe
    /// in the plane just outside the face. `(u, v)` is the face cell in the
    /// in-plane axes, `w` the neighbor-plane coordinate, `du/dv` the corner
    /// offset (`-1`/`+1`) relative to the cell.
    fn face_corner_ao(&self, axis: usize, u: i32, v: i32, w: i32, du: i32, dv: i32) -> f32 {
        // Map the (axis, u, v, w) face-cell frame back to grid coords.
        let at = |du: i32, dv: i32| -> bool {
            let [x, y, z] = match axis {
                0 => [w, u + du, v + dv], // normal along X, u=Y, v=Z
                1 => [u + du, w, v + dv], // normal along Y, u=Z, v=X
                _ => [u + du, v + dv, w], // normal along Z, u=X, v=Y
            };
            self.get(x, y, z) != 0
        };
        let s1 = at(du, 0);
        let s2 = at(0, dv);
        let c = at(du, dv);
        // Occlusion count 3..0 indexes the classic AO ramp (same values as the
        // terrain mesher so vegetation and terrain agree on contact darkness).
        const AO: [f32; 4] = [0.45, 0.65, 0.82, 1.0];
        if s1 && s2 {
            AO[3]
        } else {
            AO[3 - (s1 as usize + s2 as usize + c as usize)]
        }
    }

    /// Face-direction lambert shade (matches the terrain mesher's ramp).
    fn face_shade(axis: usize, positive: bool) -> f32 {
        match (axis, positive) {
            (1, true) => 1.0,   // +Y top
            (1, false) => 0.55, // -Y bottom
            (0, _) => 0.80,     // ±X
            _ => 0.70,          // ±Z
        }
    }

    /// Greedy-merge mesher: internal face culling (only faces touching air),
    /// per-corner AO, a height/exposure canopy gradient on swaying materials,
    /// and the `sway_weight` + height-above-base channels the wind shader
    /// needs. Faces merge only across cells with equal material AND equal,
    /// uniform corner AO — exactly the terrain mesher's merge discipline.
    pub fn to_mesh(&self) -> MicroMesh {
        let mut mesh = MicroMesh::default();
        let s = self.voxel_scale;
        let dim = [self.dim[0] as i32, self.dim[1] as i32, self.dim[2] as i32];
        let total = (self.dim[0] * self.dim[1] * self.dim[2]) as usize;
        // Per-cell canopy shade: swaying materials darken toward the interior
        // and the base, brighten toward sunlit crown tips.
        let mut canopy = vec![1.0f32; total];
        for z in 0..dim[2] {
            for y in 0..dim[1] {
                for x in 0..dim[0] {
                    let m = self.get(x, y, z);
                    if m == 0 || !veg_material_sways(m) {
                        continue;
                    }
                    let air = (self.get(x + 1, y, z) == 0) as i32
                        + (self.get(x - 1, y, z) == 0) as i32
                        + (self.get(x, y + 1, z) == 0) as i32
                        + (self.get(x, y - 1, z) == 0) as i32
                        + (self.get(x, y, z + 1) == 0) as i32
                        + (self.get(x, y, z - 1) == 0) as i32;
                    let air = air as f32 / 6.0;
                    let hf = (y as f32 + 0.5) / dim[1] as f32;
                    canopy[self.index(x as u32, y as u32, z as u32)] =
                        0.70 + 0.30 * (0.5 * hf + 0.5 * air);
                }
            }
        }

        for axis in 0..3usize {
            // In-plane axes in `(u, v)` order so `cross(e_u, e_v) = +normal`.
            let (ua, va) = match axis {
                0 => (1usize, 2usize),
                1 => (2usize, 0usize),
                _ => (0usize, 1usize),
            };
            let cell_at = |axis: usize, w: i32, u: i32, v: i32| -> [i32; 3] {
                let mut c = [0i32; 3];
                c[axis] = w;
                c[ua] = u;
                c[va] = v;
                c
            };
            for positive in [true, false] {
                let step = if positive { 1 } else { -1 };
                for w in 0..dim[axis] {
                    // Face mask for the slice boundary between `w` and `w+step`:
                    // solid cell at `w`, air (or out of bounds) at `w+step`.
                    let mut mask = vec![0u8; (dim[ua] * dim[va]) as usize];
                    for v in 0..dim[va] {
                        for u in 0..dim[ua] {
                            let c = cell_at(axis, w, u, v);
                            let mat = self.get(c[0], c[1], c[2]);
                            if mat == 0 {
                                continue;
                            }
                            let mut nb = c;
                            nb[axis] += step;
                            if self.get(nb[0], nb[1], nb[2]) != 0 {
                                continue; // buried face
                            }
                            if axis == 1 && !positive && w == 0 {
                                continue; // the archetype base (-Y floor) sits on the ground
                            }
                            mask[(u + v * dim[ua]) as usize] = mat;
                        }
                    }
                    // Uniform corner AO per face cell (`-1` = not mergeable):
                    // a cell only merges when all four of its corner AOs match
                    // each other and the neighbor cell's.
                    let corner = |u: i32, v: i32, du: i32, dv: i32| {
                        self.face_corner_ao(axis, u, v, w + step, du, dv)
                    };
                    let uniform_ao = |u: i32, v: i32| -> f32 {
                        let a = corner(u, v, -1, -1);
                        if a != corner(u, v, 1, -1) || a != corner(u, v, -1, 1) || a != corner(u, v, 1, 1) {
                            -1.0
                        } else {
                            a
                        }
                    };
                    let mut done = vec![false; mask.len()];
                    for v in 0..dim[va] {
                        for u in 0..dim[ua] {
                            let i = (u + v * dim[ua]) as usize;
                            let mat = mask[i];
                            if mat == 0 || done[i] {
                                continue;
                            }
                            let ao = uniform_ao(u, v);
                            // Extend along u while material + uniform AO match.
                            let mut w_u: i32 = 1;
                            while u + w_u < dim[ua] {
                                let j = (u + w_u + v * dim[ua]) as usize;
                                if mask[j] != mat || done[j] || ao < 0.0 || uniform_ao(u + w_u, v) != ao {
                                    break;
                                }
                                w_u += 1;
                            }
                            // Extend along v while every column in the row matches.
                            let mut h_v: i32 = 1;
                            'v_ext: while v + h_v < dim[va] {
                                for du in 0..w_u {
                                    let j = (u + du + (v + h_v) * dim[ua]) as usize;
                                    if mask[j] != mat || done[j] || ao < 0.0 || uniform_ao(u + du, v + h_v) != ao {
                                        break 'v_ext;
                                    }
                                }
                                h_v += 1;
                            }
                            for dv in 0..h_v {
                                for du in 0..w_u {
                                    done[(u + du + (v + dv) * dim[ua]) as usize] = true;
                                }
                            }

                            // Emit the quad. The face plane sits at `w + 1`
                            // (positive) or `w` (negative) along the normal axis.
                            let plane = (w + if positive { 1 } else { 0 }) as f32;
                            let shade = Self::face_shade(axis, positive)
                                * canopy[self.index(
                                    cell_at(axis, w, u, v)[0].max(0) as u32,
                                    cell_at(axis, w, u, v)[1].max(0) as u32,
                                    cell_at(axis, w, u, v)[2].max(0) as u32,
                                )];
                            let sway_at = |y: f32| -> f32 {
                                if veg_material_sways(mat) {
                                    (y / (dim[1] as f32 * s)).powf(1.2)
                                } else {
                                    0.0
                                }
                            };
                            let mut normal = [0f32; 3];
                            normal[axis] = if positive { 1.0 } else { -1.0 };
                            let corner_pos = |cu: i32, cv: i32| -> [f32; 3] {
                                let mut c = [0f32; 3];
                                c[axis] = plane;
                                c[ua] = (u + cu) as f32;
                                c[va] = (v + cv) as f32;
                                [c[0] * s, c[1] * s, c[2] * s]
                            };
                            // CCW-from-outside winding: (p00, p10, p11, p01)
                            // for +normal faces (cross(e_u, e_v) = +normal),
                            // reversed for -normal faces.
                            let quad = if positive {
                                [
                                    corner_pos(0, 0),
                                    corner_pos(w_u, 0),
                                    corner_pos(w_u, h_v),
                                    corner_pos(0, h_v),
                                ]
                            } else {
                                [
                                    corner_pos(0, 0),
                                    corner_pos(0, h_v),
                                    corner_pos(w_u, h_v),
                                    corner_pos(w_u, 0),
                                ]
                            };
                            let base = mesh.vertices.len() as u32;
                            // Per-corner AO: merged rects are uniform by
                            // construction; a lone non-uniform cell gets its
                            // four real corner AOs (each quad vertex is its
                            // own corner).
                            let ao_quad = if ao >= 0.0 {
                                [ao; 4]
                            } else {
                                let c = |du: i32, dv: i32| {
                                    self.face_corner_ao(axis, u, v, w + step, du, dv)
                                };
                                if positive {
                                    // quad order p00, p10, p11, p01
                                    [c(-1, -1), c(1, -1), c(1, 1), c(-1, 1)]
                                } else {
                                    // quad order p00, p01, p11, p10
                                    [c(-1, -1), c(-1, 1), c(1, 1), c(1, -1)]
                                }
                            };
                            for (ci, position) in quad.into_iter().enumerate() {
                                let sway = sway_at(position[1]);
                                mesh.vertices.push(MicroVertex {
                                    position,
                                    normal,
                                    shade,
                                    ao: ao_quad[ci],
                                    sway,
                                    height: position[1],
                                    material: mat,
                                });
                            }
                            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                        }
                    }
                }
            }
        }
        mesh.height = mesh.vertices.iter().map(|v| v.position[1]).fold(0.0f32, f32::max);
        mesh.extent = [dim[0] as f32 * s, dim[1] as f32 * s, dim[2] as f32 * s];
        mesh
    }
}

/// One baked micro-voxel mesh vertex (archetype space: base at `y = 0`).
#[derive(Clone, Copy, Debug)]
pub struct MicroVertex {
    /// Local position in world units (already scaled by `voxel_scale`).
    pub position: [f32; 3],
    /// Outward face normal.
    pub normal: [f32; 3],
    /// Face shade × canopy gradient (multiplies the material albedo).
    pub shade: f32,
    /// Corner ambient occlusion `[0.45, 1.0]` (`1.0` when unmergeable-gradient).
    pub ao: f32,
    /// Wind sway weight: `0` at trunk/roots, `1` at leaf/blade tips.
    pub sway: f32,
    /// Height above the archetype base in world units (grass shrink anchor).
    pub height: f32,
    /// Micro material index (resolved to albedo at stamp time).
    pub material: u8,
}

/// A pre-meshed archetype template.
#[derive(Clone, Default)]
pub struct MicroMesh {
    pub vertices: Vec<MicroVertex>,
    pub indices: Vec<u32>,
    /// Max local `y` (world units) — the archetype's height.
    pub height: f32,
    /// Full grid extent in world units `(w, h, d)`; stamping centers the
    /// template on its base point using `extent.xz`.
    pub extent: [f32; 3],
}

impl MicroMesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Triangle count (LOD monotonicity gate).
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
}

// -- Archetype builders -----------------------------------------------------------

/// Build the Lod0 micro-grid for one `(kind, variant)` archetype. All
/// randomness comes from a seed derived from the pair, so the library is
/// reproducible across runs and platforms.
fn build_archetype(kind: VegKind, variant: u8) -> MicroGrid {
    let seed = veg_hash(0x9E37_79B9 ^ (kind as u32), variant as i32, 0, 9);
    let mut rng = Rng(seed);
    match kind {
        VegKind::GrassTuft => build_grass_tuft(&mut rng),
        VegKind::Wildflower => build_wildflower(&mut rng, variant),
        VegKind::Shrub => build_shrub(&mut rng),
        VegKind::OakTree => build_oak_tree(&mut rng),
        VegKind::PineTree => build_pine_tree(&mut rng),
        VegKind::BirchTree => build_birch_tree(&mut rng),
        VegKind::ShoreReed
        | VegKind::LilyPad
        | VegKind::GroundStone
        | VegKind::BeachPebble
        | VegKind::Boulder
        | VegKind::FallenLog => MicroGrid::new([1, 1, 1], 1.0),
    }
}

/// 3–5 angled/stepped blades, 3..7 micro-voxels tall, `scale = 0.20`.
fn build_grass_tuft(rng: &mut Rng) -> MicroGrid {
    let mut g = MicroGrid::new([6, 8, 6], 0.20);
    let blades = rng.range(3, 5);
    for _ in 0..blades {
        let bx = rng.range(1, 4);
        let bz = rng.range(1, 4);
        let h = rng.range(4, 8);
        let lean_x = rng.range(-1, 1);
        let lean_z = rng.range(-1, 1);
        for step in 0..h {
            // Lean one cell sideways every two levels of height.
            let off = step / 2;
            g.set(bx + lean_x * off, step, bz + lean_z * off, MAT_GRASS);
        }
    }
    g
}

/// Stem + 2×2 blossom; the variant picks the petal color.
fn build_wildflower(rng: &mut Rng, variant: u8) -> MicroGrid {
    let mut g = MicroGrid::new([5, 9, 5], 0.20);
    let stem_h = rng.range(5, 7);
    let petal = match variant % 3 {
        0 => MAT_FLOWER_YELLOW,
        1 => MAT_FLOWER_RED,
        _ => MAT_FLOWER_LAVENDER,
    };
    g.fill_box([2, 0, 2], [2, stem_h - 1, 2], MAT_STEM);
    // One small leaf for silhouette variety.
    g.set(3, stem_h / 2, 2, MAT_GRASS);
    g.fill_box([2, stem_h, 2], [3, stem_h + 1, 3], petal);
    g
}

/// Irregular rounded bush (~8×6×8 micro-voxels, `scale = 0.25`), hollowed so
/// only the visible shell is meshed.
fn build_shrub(rng: &mut Rng) -> MicroGrid {
    let mut g = MicroGrid::new([8, 6, 8], 0.25);
    let (cx, cy, cz) = (3.5f32, 2.6, 3.5);
    let (rx, ry, rz) = (3.6f32, 2.9, 3.6);
    for z in 0..8 {
        for y in 0..6 {
            for x in 0..8 {
                let dx = (x as f32 - cx) / rx;
                let dy = (y as f32 - cy) / ry;
                let dz = (z as f32 - cz) / rz;
                let jitter = rng.f() * 0.30;
                if dx * dx + dy * dy + dz * dz <= 1.0 - 0.18 + jitter {
                    g.set(x as i32, y as i32, z as i32, MAT_SHRUB_LEAF);
                }
            }
        }
    }
    hollow_interior(&mut g);
    g
}

/// Clears fully-enclosed cells (they can never be seen and would only bloat
/// the greedy mesher's work).
fn hollow_interior(g: &mut MicroGrid) {
    let dim = g.dim;
    let mut buf = Vec::new();
    for z in 1..dim[2] as i32 - 1 {
        for y in 1..dim[1] as i32 - 1 {
            for x in 1..dim[0] as i32 - 1 {
                if g.get(x, y, z) != 0
                    && g.get(x + 1, y, z) != 0
                    && g.get(x - 1, y, z) != 0
                    && g.get(x, y + 1, z) != 0
                    && g.get(x, y - 1, z) != 0
                    && g.get(x, y, z + 1) != 0
                    && g.get(x, y, z - 1) != 0
                {
                    buf.push((x, y, z));
                }
            }
        }
    }
    for (x, y, z) in buf {
        g.set(x, y, z, 0);
    }
}

/// Scatter `n` leaf cells inside an ellipsoid with an eroded (ragged) edge.
fn leaf_ellipsoid(g: &mut MicroGrid, rng: &mut Rng, c: [f32; 3], r: [f32; 3], mat: u8, erode: f32) {
    let lo = [
        (c[0] - r[0]).floor() as i32,
        (c[1] - r[1]).floor() as i32,
        (c[2] - r[2]).floor() as i32,
    ];
    let hi = [
        (c[0] + r[0]).ceil() as i32,
        (c[1] + r[1]).ceil() as i32,
        (c[2] + r[2]).ceil() as i32,
    ];
    for z in lo[2]..=hi[2] {
        for y in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let dx = (x as f32 - c[0]) / r[0];
                let dy = (y as f32 - c[1]) / r[1];
                let dz = (z as f32 - c[2]) / r[2];
                let d = dx * dx + dy * dy + dz * dz;
                if d <= 1.0 - erode + rng.f() * erode * 1.6 {
                    g.set(x, y, z, mat);
                }
            }
        }
    }
}

/// Oak: rooted 2×2-micro trunk with forks + asymmetric layered leaf crown,
/// `scale = 0.5` (trunk = 1×1 world unit, crown ~9–14 world units tall).
fn build_oak_tree(rng: &mut Rng) -> MicroGrid {
    let mut g = MicroGrid::new([28, 30, 28], 0.5);
    let cx = 13;
    let trunk_h = rng.range(8, 15);
    let lean_x = rng.range(-1, 1);
    let lean_z = rng.range(-1, 1);
    for y in 0..=trunk_h {
        let shift = if y > trunk_h / 2 { 1 } else { 0 };
        let tx = cx + lean_x * shift;
        let tz = 13 + lean_z * shift;
        g.fill_box([tx, y, tz], [tx + 1, y, tz + 1], MAT_TRUNK);
    }
    let top_x = cx + lean_x;
    let top_z = 13 + lean_z;
    // Two to four fork branches angling up into the crown.
    let forks = rng.range(2, 4);
    for _ in 0..forks {
        let dir_x = rng.range(-1, 1);
        let dir_z = rng.range(-1, 1);
        let (mut x, mut y, mut z) = (top_x, trunk_h, top_z);
        for _ in 0..rng.range(3, 6) {
            x += dir_x;
            z += dir_z;
            y += 1;
            g.set(x, y, z, MAT_TRUNK);
            g.set(x + 1, y, z, MAT_TRUNK);
            g.set(x, y, z + 1, MAT_TRUNK);
            g.set(x + 1, y, z + 1, MAT_TRUNK);
        }
    }
    // Asymmetric layered crown: varied width/height + offset side lobe so
    // neighboring oaks don't look like stamped clones.
    let base = trunk_h + 1;
    let rx = 5.5 + rng.f() * 2.8;
    let rz = 5.5 + rng.f() * 2.8;
    let ry = 3.2 + rng.f() * 1.8;
    let ox = top_x as f32 + 0.5 + (rng.f() - 0.5) * 2.0;
    let oz = top_z as f32 + 0.5 + (rng.f() - 0.5) * 2.0;
    let top_c = [
        ox + (rng.f() - 0.5) * 3.0,
        base as f32 + 5.8 + rng.f() * 1.5,
        oz + (rng.f() - 0.5) * 3.0,
    ];
    leaf_ellipsoid(&mut g, rng, [ox, base as f32 + 2.8, oz], [rx, ry, rz], MAT_OAK_LEAF, 0.38);
    leaf_ellipsoid(&mut g, rng, top_c, [rx * 0.68, ry * 0.72, rz * 0.68], MAT_OAK_LEAF, 0.34);
    hollow_interior(&mut g);
    g
}

/// Pine/spruce: slender trunk + tiered conical whorls, `scale = 0.5`,
/// 11–18 world units tall — the mountain highland tree.
fn build_pine_tree(rng: &mut Rng) -> MicroGrid {
    let mut g = MicroGrid::new([24, 38, 24], 0.5);
    let cx = 11;
    let top = rng.range(24, 36);
    g.fill_box([cx, 0, 11], [cx + 1, top, 12], MAT_PINE_BARK);
    // Conical whorls: varied skirt height, width, and subtle tier gaps.
    let start = rng.range(4, 9);
    let max_r = 7.0 + rng.f() * 3.5;
    for y in start..top {
        let t = (y - start) as f32 / (top - start).max(1) as f32;
        let tier = if (y - start) % 4 == 0 { 1.12 } else { 0.92 };
        let r = ((1.0 - t) * max_r + 0.8) * tier + rng.f() * 0.9;
        let ri = r.floor() as i32;
        for dz in -ri..=ri {
            for dx in -ri..=ri {
                let d = (dx as f32 * dx as f32 + dz as f32 * dz as f32).sqrt();
                if d <= r && rng.f() > 0.16 * (d / r.max(0.001)) {
                    g.set(cx + dx, y, 11 + dz, MAT_PINE_LEAF);
                }
            }
        }
    }
    // Snow-tip apex cell so the silhouette ends in a point.
    g.set(cx, top + 1, 11, MAT_PINE_LEAF);
    hollow_interior(&mut g);
    g
}

/// Birch: slender white trunk, tall and narrow with a sparse high crown.
fn build_birch_tree(rng: &mut Rng) -> MicroGrid {
    let mut g = MicroGrid::new([22, 34, 22], 0.5);
    let cx = 10;
    let trunk_h = rng.range(16, 25);
    let bend_x = rng.range(-1, 1);
    let bend_z = rng.range(-1, 1);
    for y in 0..=trunk_h {
        let s = if y > trunk_h * 2 / 3 { 1 } else { 0 };
        g.fill_box([cx + bend_x * s, y, 10 + bend_z * s], [cx + 1 + bend_x * s, y, 11 + bend_z * s], MAT_BIRCH_BARK);
    }
    let ox = (cx + bend_x) as f32 + 0.5;
    let oz = (10 + bend_z) as f32 + 0.5;
    let rw = 3.8 + rng.f() * 2.0;
    let b_ry1 = 3.2 + rng.f() * 1.4;
    let b_top_c = [
        ox + (rng.f() - 0.5) * 2.0,
        trunk_h as f32 + 4.8,
        oz + (rng.f() - 0.5) * 2.0,
    ];
    let b_ry2 = 2.2 + rng.f() * 1.0;
    leaf_ellipsoid(&mut g, rng, [ox, trunk_h as f32 + 1.5, oz], [rw, b_ry1, rw], MAT_BIRCH_LEAF, 0.48);
    leaf_ellipsoid(&mut g, rng, b_top_c, [rw * 0.65, b_ry2, rw * 0.65], MAT_BIRCH_LEAF, 0.44);
    hollow_interior(&mut g);
    g
}

/// Pre-baked `(VegKind, variant, VegLodLevel)` template meshes. Built once,
/// shared via `Arc`, and stamped per chunk.
pub struct VegArchetypeLibrary {
    entries: Vec<MicroMesh>,
}

impl VegArchetypeLibrary {
    /// Generate every archetype variant at every LOD (a few ms, once).
    pub fn new() -> Self {
        let mut entries = Vec::new();
        for &kind in VegKind::ALL.iter() {
            // Fixed stride of 4 variants per kind (padded) so `template` can
            // index without a prefix sum.
            for variant in 0..4u8 {
                let grid = if (variant as usize) < kind.variant_count() {
                    Some(build_archetype(kind, variant))
                } else {
                    None
                };
                for &lod in VegLodLevel::ALL.iter() {
                    let mesh = match &grid {
                        Some(grid) if lod.keeps(kind) => {
                            let f = lod.downsample();
                            let g = if f == 1 { grid.clone() } else { grid.downsample(f) };
                            g.to_mesh()
                        }
                        _ => MicroMesh::default(),
                    };
                    entries.push(mesh);
                }
            }
        }
        Self { entries }
    }

    /// The template for `(kind, variant, lod)` — empty when the kind is culled
    /// at that level.
    pub fn template(&self, kind: VegKind, variant: u8, lod: VegLodLevel) -> &MicroMesh {
        let kind_i = VegKind::ALL.iter().position(|&k| k == kind).unwrap();
        let variant_i = (variant as usize).min(kind.variant_count() - 1);
        &self.entries[(kind_i * 4 + variant_i) * 3 + lod as usize]
    }
}

impl Default for VegArchetypeLibrary {
    fn default() -> Self {
        Self::new()
    }
}

// -- Deterministic placement -------------------------------------------------------

/// One placed vegetation instance: a template stamp at a world position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VegInstance {
    pub kind: VegKind,
    pub variant: u8,
    /// World X/Z of the instance base (fractional, cell centers).
    pub x: f32,
    /// World Y of the first air cell above the surface (integer cell for light/cleared).
    pub y: i32,
    /// Continuous smooth-terrain surface Y at `(x, z)` so grass, trees, rocks,
    /// and logs sit flush on smooth Surface Nets slopes without floating.
    pub surface_y: f32,
    pub z: f32,
    /// Yaw rotation around Y in radians (free, from the placement hash).
    pub yaw: f32,
    /// Uniform size jitter (~0.85..1.2).
    pub scale: f32,
    /// Per-instance albedo multiplier (tint jitter around 1.0).
    pub tint: [f32; 3],
}

/// Solid trunk collision cylinder for a placed tree instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeCollider {
    pub x: f32,
    pub z: f32,
    pub y_min: f32,
    pub y_max: f32,
    pub radius: f32,
}

/// Returns the solid trunk collider for a tree instance, or `None` for
/// non-colliding ground cover (grass, wildflowers, shrubs).
pub fn tree_collider(inst: &VegInstance) -> Option<TreeCollider> {
    let (base_r, base_h) = match inst.kind {
        VegKind::OakTree => (0.52, 6.5),
        VegKind::PineTree => (0.44, 12.0),
        VegKind::BirchTree => (0.40, 9.5),
        _ => return None,
    };
    Some(TreeCollider {
        x: inst.x,
        z: inst.z,
        y_min: inst.y as f32,
        y_max: inst.y as f32 + base_h * inst.scale,
        radius: base_r * inst.scale,
    })
}

/// True if an axis-aligned box `[min, max]` overlaps any tree trunk collider.
pub fn aabb_collides_trees(min: [f32; 3], max: [f32; 3], colliders: &[TreeCollider]) -> bool {
    for c in colliders {
        if max[1] <= c.y_min || min[1] >= c.y_max {
            continue;
        }
        let closest_x = c.x.clamp(min[0], max[0]);
        let closest_z = c.z.clamp(min[2], max[2]);
        let dx = c.x - closest_x;
        let dz = c.z - closest_z;
        if dx * dx + dz * dz < c.radius * c.radius {
            return true;
        }
    }
    false
}

/// Max surface slope for tree placement (sheer cliffs stay bare).
pub const TREE_MAX_SLOPE: f32 = 0.85;
/// Max surface slope for ground cover (a bit more forgiving than trees).
pub const COVER_MAX_SLOPE: f32 = 1.10;

/// Deterministically populate one chunk *column* `(coord.x, coord.z)` with
/// vegetation derived from the terrain heightmap.
///
/// * Trees sit on a 4×4-cell jittered grid (guaranteed minimum trunk spacing)
///   with density modulated by a low-frequency forest noise, so worlds get
///   open meadows AND dense stands.
/// * Grass / flowers / shrubs fill the remaining grass cells with clumping
///   density noise; shrubs favor the scree bands below cliffs.
/// * Nothing spawns on sheer cliffs (`slope > 0.85`), snow peaks, beaches, or
///   underwater — placement requires a `GRASS` crust above the sea line.
/// * `cleared` holds world cells the player mined or built on: an instance
///   whose surface cell `(wx, h, wz)` or the cell right above it is in the set
///   is suppressed, so chopping a tree or paving grass removes it cleanly.
pub fn sample_chunk_vegetation(
    gen: &TerrainGenerator,
    coord: IVec3,
    cleared: &HashSet<IVec3>,
) -> Vec<VegInstance> {
    let seed = gen.config.seed;
    let sea = gen.config.sea_level;
    let snow = gen.config.snow_line_y;
    let origin = IVec3::new(coord.x * CHUNK_SIZE as i32, 0, coord.z * CHUNK_SIZE as i32);
    let dim = CHUNK_SIZE as i32;

    // One column sample per cell (height + slope + biome), reused by both the
    // tree grid and the ground cover pass.
    let mut samples = vec![ColumnSample::default(); (dim * dim) as usize];
    for lz in 0..dim {
        for lx in 0..dim {
            samples[(lx + lz * dim) as usize] = gen.sample_column(origin.x + lx, origin.z + lz);
        }
    }
    let sample_at = |wx: i32, wz: i32| -> Option<&ColumnSample> {
        let lx = wx - origin.x;
        let lz = wz - origin.z;
        if lx < 0 || lz < 0 || lx >= dim || lz >= dim {
            return None;
        }
        Some(&samples[(lx + lz * dim) as usize])
    };

    let mut out = Vec::new();
    let mut occupied = HashSet::new();

    // -- Trees: 4×4 jittered grid, ~80% sparser than original with multi-scale
    // grove/clearing noise so stands look organic rather than uniform.
    for gz in 0..(dim / 4) {
        for gx in 0..(dim / 4) {
            let bx = coord.x * (dim / 4) + gx;
            let bz = coord.z * (dim / 4) + gz;
            let h_tree = veg_hash(seed, bx, bz, 7);
            let wx0 = origin.x + gx * 4;
            let wz0 = origin.z + gz * 4;
            let forest = value_noise(seed, wx0 as f32, wz0 as f32, 110.0, 11);
            let grove = value_noise(seed, wx0 as f32, wz0 as f32, 38.0, 19);
            let density = forest * 0.65 + grove * 0.35;
            // Dense natural forest groves on mountain slopes and valleys while
            // keeping open meadows where `density` is low.
            let mut p = 0.025 + 0.34 * density * density;
            let s_center = sample_at(wx0 + 2, wz0 + 2).copied().unwrap_or_default();
            if s_center.continent > 0.35 {
                p *= 1.30;
            }
            if unit(h_tree) >= p {
                continue;
            }
            let jx = (h_tree >> 3) % 4;
            let jz = (h_tree >> 7) % 4;
            let wx = wx0 + jx as i32;
            let wz = wz0 + jz as i32;
            let Some(s) = sample_at(wx, wz) else { continue };
            if !tree_site_ok(gen, s, sea, snow) {
                continue;
            }
            if cleared.contains(&IVec3::new(wx, s.height, wz))
                || cleared.contains(&IVec3::new(wx, s.height + 1, wz))
            {
                continue;
            }
            // Species mix: highlands lean pine, lowlands lean oak, birch
            // everywhere as the in-between tree.
            let r = unit(h_tree >> 11);
            let (kind, variant) = if s.continent > 0.35 {
                match r {
                    v if v < 0.65 => (VegKind::PineTree, (h_tree as u8) % 4),
                    v if v < 0.80 => (VegKind::BirchTree, (h_tree as u8) % 3),
                    _ => (VegKind::OakTree, (h_tree as u8) % 4),
                }
            } else {
                match r {
                    v if v < 0.55 => (VegKind::OakTree, (h_tree as u8) % 4),
                    v if v < 0.75 => (VegKind::BirchTree, (h_tree as u8) % 3),
                    _ => (VegKind::PineTree, (h_tree as u8) % 4),
                }
            };
            occupied.insert((wx, wz));
            // Wide scale variation (0.65..1.35) + fractional XZ jitter so trees
            // vary naturally from young saplings to tall old-growth stands.
            let mut inst = stamp_instance(kind, variant, wx, s.height, wz, h_tree, 0.65, 0.70);
            inst.x += (unit(h_tree >> 33) - 0.5) * 0.7;
            inst.z += (unit(h_tree >> 37) - 0.5) * 0.7;
            out.push(inst);
        }
    }

    // -- Ground cover: clumped grass, flowers, shrubs, stones, pebbles, reeds, lilies
    for lz in 0..dim {
        for lx in 0..dim {
            let wx = origin.x + lx;
            let wz = origin.z + lz;
            if occupied.contains(&(wx, wz)) {
                continue;
            }
            let s = &samples[(lx + lz * dim) as usize];
            if s.height >= snow {
                continue;
            }
            if cleared.contains(&IVec3::new(wx, s.height, wz))
                || cleared.contains(&IVec3::new(wx, s.height + 1, wz))
            {
                continue;
            }
            let h = veg_hash(seed, wx, wz, 5);
            let r = unit(h);
            let surf = gen.surface_material(s);

            // Calm shallow lake water: occasional floating lily pads
            if s.height < sea {
                if s.height >= sea - 3 {
                    let lily_patch = value_noise(seed, wx as f32, wz as f32, 16.0, 31);
                    if lily_patch > 0.60 && r < 0.10 {
                        let mut inst = stamp_instance(
                            VegKind::LilyPad,
                            0,
                            wx,
                            sea,
                            wz,
                            h,
                            0.85,
                            0.35,
                        );
                        inst.x += (unit(h >> 33) - 0.5) * 0.4;
                        inst.z += (unit(h >> 37) - 0.5) * 0.4;
                        out.push(inst);
                    }
                }
                continue;
            }

            if s.slope > COVER_MAX_SLOPE {
                continue;
            }

            // Sand beaches & shorelines: smooth pebbles + shoreline cattail reeds
            if surf == crate::blocks::SAND {
                if s.height <= sea + 1 && r < 0.095 {
                    let reed_patch = value_noise(seed, wx as f32, wz as f32, 14.0, 29);
                    if reed_patch > 0.48 {
                        out.push(stamp_instance(
                            VegKind::ShoreReed,
                            0,
                            wx,
                            s.height,
                            wz,
                            h,
                            0.90,
                            0.45,
                        ));
                        continue;
                    }
                }
                if r > 0.945 {
                    let mut inst = stamp_instance(
                        VegKind::BeachPebble,
                        (h as u8) % 3,
                        wx,
                        s.height,
                        wz,
                        h,
                        0.75,
                        0.55,
                    );
                    inst.x += (unit(h >> 33) - 0.5) * 0.5;
                    inst.z += (unit(h >> 37) - 0.5) * 0.5;
                    out.push(inst);
                }
                continue;
            }

            if surf != crate::blocks::GRASS || s.height <= sea {
                continue;
            }

            // Two-scale patch noise: lush clumped grass batches with open turf between
            let patch = value_noise(seed, wx as f32, wz as f32, 18.0, 13) * 0.65
                + value_noise(seed, wx as f32, wz as f32, 7.0, 23) * 0.35;
            // Scree bands below cliffs get shrubs and ground stones.
            if s.slope > SCREE_SLOPE {
                if r < 0.07 {
                    out.push(stamp_instance(
                        VegKind::Shrub,
                        (h as u8) % 2,
                        wx,
                        s.height,
                        wz,
                        h,
                        0.85,
                        0.30,
                    ));
                } else if r < 0.11 {
                    out.push(stamp_instance(
                        VegKind::GroundStone,
                        (h as u8) % 3,
                        wx,
                        s.height,
                        wz,
                        h,
                        0.80,
                        0.50,
                    ));
                }
                continue;
            }
            let clump = ((patch - 0.44) / 0.34).clamp(0.0, 1.0);
            let p_grass = clump * clump * 0.80;
            let p_flower = if patch > 0.42 { 0.042 } else { 0.007 };
            if r < p_grass {
                out.push(stamp_instance(
                    VegKind::GrassTuft,
                    (h as u8) % 4,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.80,
                    0.48,
                ));
            } else if r < p_grass + p_flower {
                out.push(stamp_instance(
                    VegKind::Wildflower,
                    (h as u8) % 3,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.88,
                    0.28,
                ));
            } else if r > 0.990 {
                out.push(stamp_instance(
                    VegKind::Shrub,
                    (h as u8) % 2,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.85,
                    0.30,
                ));
            } else if r > 0.985 && s.slope > 0.22 {
                // 3D boulders & rocky outcrops along hillsides and foothills.
                let mut inst = stamp_instance(
                    VegKind::Boulder,
                    (h as u8) % 3,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.80,
                    0.85,
                );
                inst.x += (unit(h >> 33) - 0.5) * 0.4;
                inst.z += (unit(h >> 37) - 0.5) * 0.4;
                out.push(inst);
            } else if r > 0.982 && s.slope < 0.35 && s.continent > 0.10 {
                // 3D fallen mossy logs on gentler forest/meadow ground.
                out.push(stamp_instance(
                    VegKind::FallenLog,
                    (h as u8) % 2,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.85,
                    0.50,
                ));
            } else if r > 0.974 {
                let mut inst = stamp_instance(
                    VegKind::GroundStone,
                    (h as u8) % 3,
                    wx,
                    s.height,
                    wz,
                    h,
                    0.75,
                    0.55,
                );
                inst.x += (unit(h >> 33) - 0.5) * 0.5;
                inst.z += (unit(h >> 37) - 0.5) * 0.5;
                out.push(inst);
            }
        }
    }
    // Snap every land instance to the exact continuous Surface Nets surface Y
    // (`height + 1.0`, matching the voxel top-face grid) so nothing floats or
    // sinks on smooth slopes (`LilyPad` rides sea level).
    for inst in &mut out {
        if inst.kind != VegKind::LilyPad {
            inst.surface_y = gen.surface_height_f32(inst.x, inst.z) + 1.0;
        }
    }
    out
}

/// Fast distant tree-only sampler for `VegLod2` (2D billboard forest cards).
/// Evaluates only the 4×4 tree grid (`64` sites instead of `1,024` cells — ~16×
/// faster than [`sample_chunk_vegetation`]) using the exact same hashes,
/// density, species, and smooth `surface_y` so distant billboards match 3D
/// trees 1-to-1 on transition.
pub fn sample_chunk_trees_only(gen: &TerrainGenerator, coord: IVec3) -> Vec<VegInstance> {
    let seed = gen.config.seed;
    let sea = gen.config.sea_level;
    let snow = gen.config.snow_line_y;
    let origin = IVec3::new(coord.x * CHUNK_SIZE as i32, 0, coord.z * CHUNK_SIZE as i32);
    let dim = CHUNK_SIZE as i32;
    let mut out = Vec::new();

    for gz in 0..(dim / 4) {
        for gx in 0..(dim / 4) {
            let bx = coord.x * (dim / 4) + gx;
            let bz = coord.z * (dim / 4) + gz;
            let h_tree = veg_hash(seed, bx, bz, 7);
            let wx0 = origin.x + gx * 4;
            let wz0 = origin.z + gz * 4;
            let forest = value_noise(seed, wx0 as f32, wz0 as f32, 110.0, 11);
            let grove = value_noise(seed, wx0 as f32, wz0 as f32, 38.0, 19);
            let density = forest * 0.65 + grove * 0.35;
            let mut p = 0.025 + 0.34 * density * density;
            let s_center = gen.sample_column(wx0 + 2, wz0 + 2);
            if s_center.continent > 0.35 {
                p *= 1.30;
            }
            if unit(h_tree) >= p {
                continue;
            }
            let jx = (h_tree >> 3) % 4;
            let jz = (h_tree >> 7) % 4;
            let wx = wx0 + jx as i32;
            let wz = wz0 + jz as i32;
            let s = gen.sample_column(wx, wz);
            if !tree_site_ok(gen, &s, sea, snow) {
                continue;
            }
            let r = unit(h_tree >> 11);
            let (kind, variant) = if s.continent > 0.35 {
                match r {
                    v if v < 0.65 => (VegKind::PineTree, (h_tree as u8) % 4),
                    v if v < 0.80 => (VegKind::BirchTree, (h_tree as u8) % 3),
                    _ => (VegKind::OakTree, (h_tree as u8) % 4),
                }
            } else {
                match r {
                    v if v < 0.55 => (VegKind::OakTree, (h_tree as u8) % 4),
                    v if v < 0.82 => (VegKind::BirchTree, (h_tree as u8) % 3),
                    _ => (VegKind::PineTree, (h_tree as u8) % 4),
                }
            };
            let mut inst = stamp_instance(kind, variant, wx, s.height, wz, h_tree, 0.85, 0.35);
            inst.surface_y = gen.surface_height_f32(inst.x, inst.z) + 1.0;
            out.push(inst);
        }
    }
    out
}

/// Stamps distant trees as lightweight 2D crossed billboard cards (4 triangles
/// per tree, `sprite_id` 10..=12 for Oak/Pine/Birch) relative to `origin`.
/// Designed to batch an entire `4×4` super-chunk (`128×128 m`) into 1 draw call.
pub fn mesh_far_tree_cards(origin: IVec3, instances: &[VegInstance]) -> VegMesh {
    let mut out = VegMesh::default();
    out.vertices.reserve(instances.len() * 8);
    out.indices.reserve(instances.len() * 12);

    for inst in instances {
        let (sprite_id, half_w, height) = match inst.kind {
            VegKind::OakTree => (10.0f32, 3.2 * inst.scale, 7.6 * inst.scale),
            VegKind::PineTree => (11.0f32, 2.5 * inst.scale, 12.2 * inst.scale),
            VegKind::BirchTree => (12.0f32, 2.4 * inst.scale, 9.8 * inst.scale),
            _ => continue,
        };
        let ox = inst.x - origin.x as f32;
        let oz = inst.z - origin.z as f32;
        let oy = (inst.surface_y - origin.y as f32) - 0.35;
        let tint_rgb = [inst.tint[0], inst.tint[1], inst.tint[2]];

        // Two crossed vertical planes rotated by `inst.yaw` and `inst.yaw + 90°`.
        for plane in 0..2 {
            let ang = inst.yaw + (plane as f32) * std::f32::consts::FRAC_PI_2;
            let (s, c) = ang.sin_cos();
            let dx = c * half_w;
            let dz = s * half_w;
            // Tilted normal per plane gives natural sun/shadow contrast across
            // the crossed silhouette so 2D tree cards match 3D canopy volume.
            let n = [-s * 0.55, 0.835, c * 0.55];
            let base = out.vertices.len() as u32;
            out.vertices.push(VegVertex {
                position: [ox - dx, oy, oz - dz],
                normal: n,
                color: [0.62, 0.0, 0.0, sprite_id],
                tint: [tint_rgb[0] * 0.62, tint_rgb[1] * 0.62, tint_rgb[2] * 0.62, 0.0],
                uv: [0.0, 1.0],
            });
            out.vertices.push(VegVertex {
                position: [ox + dx, oy, oz + dz],
                normal: n,
                color: [0.62, 0.0, 0.0, sprite_id],
                tint: [tint_rgb[0] * 0.62, tint_rgb[1] * 0.62, tint_rgb[2] * 0.62, 0.0],
                uv: [1.0, 1.0],
            });
            out.vertices.push(VegVertex {
                position: [ox + dx, oy + height, oz + dz],
                normal: n,
                color: [0.86, 0.0, 0.0, sprite_id],
                tint: [tint_rgb[0] * 0.84, tint_rgb[1] * 0.84, tint_rgb[2] * 0.84, height],
                uv: [1.0, 0.0],
            });
            out.vertices.push(VegVertex {
                position: [ox - dx, oy + height, oz - dz],
                normal: n,
                color: [0.86, 0.0, 0.0, sprite_id],
                tint: [tint_rgb[0] * 0.84, tint_rgb[1] * 0.84, tint_rgb[2] * 0.84, height],
                uv: [0.0, 0.0],
            });
            out.indices.extend_from_slice(&[
                base, base + 1, base + 2,
                base, base + 2, base + 3,
            ]);
        }
    }
    out
}

/// A column can host a tree: grass crust, gentle-enough slope, above the sea
/// line and below the snow line.
fn tree_site_ok(gen: &TerrainGenerator, s: &ColumnSample, sea: i32, snow: i32) -> bool {
    s.height > sea
        && s.height < snow
        && s.slope <= TREE_MAX_SLOPE
        && gen.surface_material(s) == crate::blocks::GRASS
}

/// Build a [`VegInstance`] from a placement hash: yaw, scale jitter and tint
/// jitter all derive from different bit ranges of the same hash.
fn stamp_instance(
    kind: VegKind,
    variant: u8,
    wx: i32,
    surface_h: i32,
    wz: i32,
    h: u64,
    scale_lo: f32,
    scale_span: f32,
) -> VegInstance {
    let yaw = unit(h >> 13) * std::f32::consts::TAU;
    let scale = scale_lo + unit(h >> 21) * scale_span;
    let base_tint = 0.80 + unit(h >> 29) * 0.38;
    let tint = [
        base_tint * (0.90 + unit(h >> 5) * 0.20),
        base_tint * (0.92 + unit(h >> 17) * 0.16),
        base_tint * (0.88 + unit(h >> 25) * 0.22),
    ];
    VegInstance {
        kind,
        variant,
        x: wx as f32 + 0.5,
        y: surface_h + 1,
        surface_y: (surface_h + 1) as f32,
        z: wz as f32 + 0.5,
        yaw,
        scale,
        tint,
    }
}

// -- Chunk-batched stamping ----------------------------------------------------------

/// One vertex of a chunk-batched vegetation mesh (chunk-local space).
#[derive(Clone, Copy, Debug)]
pub struct VegVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// `[sky * ao, blocklight * ao, sway_weight, sprite_id]` where `sprite_id`
    /// is `0.0` for solid 3D micro-voxels (trees/shrubs) and `1.0..=7.0` for
    /// Minecraft-style crossed 2D sprite quads (grass/flowers; also triggers
    /// the VegLod0 grass distance shrink since `sprite_id > 0.5`).
    pub color: [f32; 4],
    /// `[r, g, b]` baked albedo (or per-instance tint multiplier for sprites)
    /// + height above base.
    pub tint: [f32; 4],
    /// Texture coordinates for crossed 2D sprite quads (`[0, 0]` on 3D voxels).
    pub uv: [f32; 2],
}

/// A chunk's batched vegetation mesh: ALL micro-voxel foliage in one
/// `(chunk_xz)` column, one draw call per `(column, VegLod)`.
#[derive(Clone, Default)]
pub struct VegMesh {
    pub vertices: Vec<VegVertex>,
    pub indices: Vec<u32>,
}

impl VegMesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Stamp every instance of one chunk column into a single batched mesh at
/// `lod`.
///
/// * `origin` is the chunk column origin `(cx * 32, 0, cz * 32)`; output
///   vertices are local to it (the client renders the entity there).
/// * `light_of` samples packed world light `(skylight, blocklight)` (0..=15)
///   at a world cell. Each instance samples its base and its crown and lerps
///   per vertex by normalized height, so canopies brighten toward the sunlit
///   tips and grass under a canopy darkens with the trunk.
pub fn mesh_chunk_vegetation(
    origin: IVec3,
    instances: &[VegInstance],
    lod: VegLodLevel,
    lib: &VegArchetypeLibrary,
    light_of: &dyn Fn(IVec3) -> (u8, u8),
) -> VegMesh {
    let mut out = VegMesh::default();
    for inst in instances {
        if !lod.keeps(inst.kind) {
            continue;
        }
        let (sy, cy) = inst.yaw.sin_cos();
        let s = inst.scale;
        let ox = inst.x - origin.x as f32;
        let oz = inst.z - origin.z as f32;
        let embed = if matches!(
            inst.kind,
            VegKind::OakTree
                | VegKind::PineTree
                | VegKind::BirchTree
                | VegKind::Shrub
                | VegKind::Boulder
                | VegKind::FallenLog
        ) {
            0.18
        } else {
            0.03
        };
        let oy = (inst.surface_y - origin.y as f32) - embed;
        let wx = inst.x.floor() as i32;
        let wz = inst.z.floor() as i32;

        // Ground cover: crossed 2D sprite quads (grass, flowers, shore reeds),
        // flat floating lily pads, and tiny 3D stones/pebbles.
        if inst.kind.is_ground_cover() {
            let (sky0, blk0) = light_of(IVec3::new(wx, inst.y, wz));
            let sky = sky0 as f32 / 15.0;
            let blk = blk0 as f32 / 15.0;
            let tint_rgb = [inst.tint[0], inst.tint[1], inst.tint[2]];

            // Floating water lily pad: 1 horizontal quad at water surface + 0.03
            if inst.kind == VegKind::LilyPad {
                let half = 0.42 * s;
                let y = oy - 0.09; // water top is recessed ~0.12 below top of cell
                let base = out.vertices.len() as u32;
                let corners = [
                    (-half, -half, [0.0, 0.0]),
                    (half, -half, [1.0, 0.0]),
                    (half, half, [1.0, 1.0]),
                    (-half, half, [0.0, 1.0]),
                ];
                for &(cx, cz, uv) in &corners {
                    let rx = cx * cy + cz * sy;
                    let rz = -cx * sy + cz * cy;
                    out.vertices.push(VegVertex {
                        position: [ox + rx, y, oz + rz],
                        normal: [0.0, 1.0, 0.0],
                        color: [sky, blk, 0.0, 9.0],
                        tint: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 0.0],
                        uv,
                    });
                }
                out.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                continue;
            }

            // 3D multi-faceted boulder / cliff outcrop (tapered rock cluster)
            if inst.kind == VegKind::Boulder {
                let (rx, ry, rz, base_col) = match inst.variant % 3 {
                    0 => (0.58 * s, 0.44 * s, 0.48 * s, [0.42, 0.41, 0.40]),
                    1 => (0.72 * s, 0.36 * s, 0.52 * s, [0.38, 0.40, 0.38]),
                    _ => (0.50 * s, 0.54 * s, 0.46 * s, [0.46, 0.44, 0.41]),
                };
                let c = [
                    base_col[0] * tint_rgb[0],
                    base_col[1] * tint_rgb[1],
                    base_col[2] * tint_rgb[2],
                ];
                let push_quad = |out: &mut VegMesh, pts: [[f32; 3]; 4], n: [f32; 3], shade: f32| {
                    let b = out.vertices.len() as u32;
                    let rn = [n[0] * cy + n[2] * sy, n[1], -n[0] * sy + n[2] * cy];
                    for p in pts {
                        let px = p[0] * cy + p[2] * sy;
                        let pz = -p[0] * sy + p[2] * cy;
                        out.vertices.push(VegVertex {
                            position: [ox + px, oy + p[1], oz + pz],
                            normal: rn,
                            color: [sky * 0.92, blk * 0.92, 0.0, 0.0],
                            tint: [c[0] * shade, c[1] * shade, c[2] * shade, p[1]],
                            uv: [0.0, 0.0],
                        });
                    }
                    out.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
                };
                let tx = rx * 0.68;
                let tz = rz * 0.68;
                push_quad(&mut out, [[-tx, ry, -tz], [tx, ry, -tz], [tx, ry, tz], [-tx, ry, tz]], [0.0, 1.0, 0.0], 1.05);
                push_quad(&mut out, [[-rx, 0.0, rz], [rx, 0.0, rz], [tx, ry, tz], [-tx, ry, tz]], [0.0, 0.35, 0.93], 0.85);
                push_quad(&mut out, [[rx, 0.0, -rz], [-rx, 0.0, -rz], [-tx, ry, -tz], [tx, ry, -tz]], [0.0, 0.35, -0.93], 0.72);
                push_quad(&mut out, [[rx, 0.0, rz], [rx, 0.0, -rz], [tx, ry, -tz], [tx, ry, tz]], [0.93, 0.35, 0.0], 0.80);
                push_quad(&mut out, [[-rx, 0.0, -rz], [-rx, 0.0, rz], [-tx, ry, tz], [-tx, ry, -tz]], [-0.93, 0.35, 0.0], 0.68);
                continue;
            }

            // 3D mossy fallen timber log on forest floor
            if inst.kind == VegKind::FallenLog {
                let len = (1.15 + (inst.variant as f32) * 0.45) * s;
                let r = 0.16 * s;
                let bark = [0.34 * tint_rgb[0], 0.25 * tint_rgb[1], 0.17 * tint_rgb[2]];
                let moss = [0.24 * tint_rgb[0], 0.38 * tint_rgb[1], 0.18 * tint_rgb[2]];
                let push_quad = |out: &mut VegMesh, pts: [[f32; 3]; 4], n: [f32; 3], col: [f32; 3]| {
                    let b = out.vertices.len() as u32;
                    let rn = [n[0] * cy + n[2] * sy, n[1], -n[0] * sy + n[2] * cy];
                    for p in pts {
                        let px = p[0] * cy + p[2] * sy;
                        let pz = -p[0] * sy + p[2] * cy;
                        out.vertices.push(VegVertex {
                            position: [ox + px, oy + p[1], oz + pz],
                            normal: rn,
                            color: [sky * 0.90, blk * 0.90, 0.0, 0.0],
                            tint: [col[0], col[1], col[2], p[1]],
                            uv: [0.0, 0.0],
                        });
                    }
                    out.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
                };
                push_quad(&mut out, [[-len, r * 2.0, -r], [len, r * 2.0, -r], [len, r * 2.0, r], [-len, r * 2.0, r]], [0.0, 1.0, 0.0], moss);
                push_quad(&mut out, [[-len, 0.0, r], [len, 0.0, r], [len, r * 2.0, r], [-len, r * 2.0, r]], [0.0, 0.0, 1.0], bark);
                push_quad(&mut out, [[len, 0.0, -r], [-len, 0.0, -r], [-len, r * 2.0, -r], [len, r * 2.0, -r]], [0.0, 0.0, -1.0], [bark[0] * 0.8, bark[1] * 0.8, bark[2] * 0.8]);
                push_quad(&mut out, [[len, 0.0, r], [len, 0.0, -r], [len, r * 2.0, -r], [len, r * 2.0, r]], [1.0, 0.0, 0.0], [0.55, 0.42, 0.28]);
                push_quad(&mut out, [[-len, 0.0, -r], [-len, 0.0, r], [-len, r * 2.0, r], [-len, r * 2.0, -r]], [-1.0, 0.0, 0.0], [0.55, 0.42, 0.28]);
                continue;
            }

            // Small 3D ground stones & beach pebbles: low beveled micro-box (5 faces, 10 tris)
            if matches!(inst.kind, VegKind::GroundStone | VegKind::BeachPebble) {
                let (rx, ry, rz, base_col) = match (inst.kind, inst.variant % 3) {
                    (VegKind::GroundStone, 0) => (0.18 * s, 0.11 * s, 0.15 * s, [0.44, 0.43, 0.42]),
                    (VegKind::GroundStone, 1) => (0.22 * s, 0.14 * s, 0.16 * s, [0.38, 0.39, 0.41]),
                    (VegKind::GroundStone, _) => (0.14 * s, 0.09 * s, 0.13 * s, [0.48, 0.46, 0.42]),
                    (VegKind::BeachPebble, 0) => (0.13 * s, 0.055 * s, 0.10 * s, [0.62, 0.58, 0.50]),
                    (VegKind::BeachPebble, 1) => (0.11 * s, 0.050 * s, 0.09 * s, [0.50, 0.50, 0.52]),
                    _ => (0.14 * s, 0.060 * s, 0.11 * s, [0.68, 0.62, 0.52]),
                };
                let c = [
                    base_col[0] * tint_rgb[0],
                    base_col[1] * tint_rgb[1],
                    base_col[2] * tint_rgb[2],
                ];
                let push_quad = |out: &mut VegMesh, pts: [[f32; 3]; 4], n: [f32; 3], shade: f32| {
                    let b = out.vertices.len() as u32;
                    let rn = [n[0] * cy + n[2] * sy, n[1], -n[0] * sy + n[2] * cy];
                    for p in pts {
                        let px = p[0] * cy + p[2] * sy;
                        let pz = -p[0] * sy + p[2] * cy;
                        out.vertices.push(VegVertex {
                            position: [ox + px, oy + p[1], oz + pz],
                            normal: rn,
                            color: [sky * 0.9, blk * 0.9, 0.0, 0.0],
                            tint: [c[0] * shade, c[1] * shade, c[2] * shade, p[1]],
                            uv: [0.0, 0.0],
                        });
                    }
                    out.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
                };
                // Top + 4 sides (bottom buried in ground)
                push_quad(&mut out, [[-rx, ry, -rz], [rx, ry, -rz], [rx, ry, rz], [-rx, ry, rz]], [0.0, 1.0, 0.0], 1.0);
                push_quad(&mut out, [[-rx, 0.0, rz], [rx, 0.0, rz], [rx, ry, rz], [-rx, ry, rz]], [0.0, 0.0, 1.0], 0.84);
                push_quad(&mut out, [[rx, 0.0, -rz], [-rx, 0.0, -rz], [-rx, ry, -rz], [rx, ry, -rz]], [0.0, 0.0, -1.0], 0.78);
                push_quad(&mut out, [[rx, 0.0, rz], [rx, 0.0, -rz], [rx, ry, -rz], [rx, ry, rz]], [1.0, 0.0, 0.0], 0.86);
                push_quad(&mut out, [[-rx, 0.0, -rz], [-rx, 0.0, rz], [-rx, ry, rz], [-rx, ry, -rz]], [-1.0, 0.0, 0.0], 0.76);
                continue;
            }

            let sprite_id = match inst.kind {
                VegKind::GrassTuft => 1.0 + (inst.variant % 4) as f32,
                VegKind::Wildflower => 5.0 + (inst.variant % 3) as f32,
                VegKind::ShoreReed => 8.0,
                _ => 1.0,
            };
            let (half_w, h) = match inst.kind {
                VegKind::GrassTuft => (0.44 * s, 0.80 * s),
                VegKind::ShoreReed => (0.46 * s, 1.55 * s),
                _ => (0.36 * s, 0.72 * s),
            };
            // Two quads rotated +/-45 deg around Y (then by instance yaw).
            let angles = [std::f32::consts::FRAC_PI_4, -std::f32::consts::FRAC_PI_4];
            for &a in &angles {
                let (sa, ca) = (inst.yaw + a).sin_cos();
                let dx = half_w * ca;
                let dz = half_w * sa;
                let base = out.vertices.len() as u32;
                let n = [0.0, 1.0, 0.0];
                out.vertices.push(VegVertex {
                    position: [ox - dx, oy, oz - dz],
                    normal: n,
                    color: [sky * 0.82, blk * 0.82, 0.0, sprite_id],
                    tint: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 0.0],
                    uv: [0.0, 1.0],
                });
                out.vertices.push(VegVertex {
                    position: [ox + dx, oy, oz + dz],
                    normal: n,
                    color: [sky * 0.82, blk * 0.82, 0.0, sprite_id],
                    tint: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 0.0],
                    uv: [1.0, 1.0],
                });
                out.vertices.push(VegVertex {
                    position: [ox + dx, oy + h, oz + dz],
                    normal: n,
                    color: [sky, blk, 1.0, sprite_id],
                    tint: [tint_rgb[0], tint_rgb[1], tint_rgb[2], h],
                    uv: [1.0, 0.0],
                });
                out.vertices.push(VegVertex {
                    position: [ox - dx, oy + h, oz - dz],
                    normal: n,
                    color: [sky, blk, 1.0, sprite_id],
                    tint: [tint_rgb[0], tint_rgb[1], tint_rgb[2], h],
                    uv: [0.0, 0.0],
                });
                out.indices.extend_from_slice(&[
                    base, base + 1, base + 2,
                    base, base + 2, base + 3,
                ]);
            }
            continue;
        }

        let tpl = lib.template(inst.kind, inst.variant, lod);
        if tpl.is_empty() {
            continue;
        }
        let arch_h = tpl.height.max(0.001);
        // Center the template on its base point so yaw rotation pivots the
        // tree/shrub around its trunk, not a grid corner.
        let half_x = tpl.extent[0] * 0.5;
        let half_z = tpl.extent[2] * 0.5;
        // Base light at the surface cell, crown light at the archetype top.
        let (sky0, blk0) = light_of(IVec3::new(wx, inst.y, wz));
        let (sky1, blk1) = light_of(IVec3::new(wx, inst.y + arch_h as i32, wz));
        let base = out.vertices.len() as u32;
        out.vertices.reserve(tpl.vertices.len());
        for v in &tpl.vertices {
            // Center, yaw-rotate around Y, scale, translate to the instance base.
            let px = (v.position[0] - half_x) * s;
            let pz = (v.position[2] - half_z) * s;
            let position = [
                ox + px * cy + pz * sy,
                oy + v.position[1] * s,
                oz - px * sy + pz * cy,
            ];
            let normal = [
                v.normal[0] * cy + v.normal[2] * sy,
                v.normal[1],
                -v.normal[0] * sy + v.normal[2] * cy,
            ];
            let t = (v.height / arch_h).clamp(0.0, 1.0);
            let sky = (sky0 as f32 + (sky1 as f32 - sky0 as f32) * t) / 15.0 * v.ao;
            let blk = (blk0 as f32 + (blk1 as f32 - blk0 as f32) * t) / 15.0 * v.ao;
            let rgb = veg_material_rgb(v.material);
            let shade = v.shade;
            out.vertices.push(VegVertex {
                position,
                normal,
                color: [sky, blk, v.sway, 0.0],
                tint: [
                    rgb[0] * shade * inst.tint[0],
                    rgb[1] * shade * inst.tint[1],
                    rgb[2] * shade * inst.tint[2],
                    v.height * s,
                ],
                uv: [0.0, 0.0],
            });
        }
        for &i in &tpl.indices {
            out.indices.push(base + i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::TerrainConfig;

    fn full_sky(_: IVec3) -> (u8, u8) {
        (15, 0)
    }

    // -- MicroGrid mesher -----------------------------------------------------

    #[test]
    fn micro_grid_greedy_merges_a_cube_to_six_quads() {
        let mut g = MicroGrid::new([4, 4, 4], 0.5);
        g.fill_box([0, 0, 0], [3, 3, 3], MAT_TRUNK);
        let m = g.to_mesh();
        // 6 faces × 1 merged quad each; the bottom face is skipped (sits on
        // the ground), so 5 quads = 10 triangles.
        assert_eq!(m.triangles(), 10, "solid 4³ cube must greedy-merge to 5 quads");
        assert_eq!(m.vertices.len(), 20);
    }

    #[test]
    fn micro_grid_culls_internal_faces() {
        let mut g = MicroGrid::new([4, 4, 4], 0.5);
        g.fill_box([0, 0, 0], [3, 3, 3], MAT_TRUNK);
        let solid = g.to_mesh().triangles();
        let mut g2 = MicroGrid::new([4, 4, 4], 0.5);
        // Two touching 1×1×4 columns: the shared interior faces must not add
        // triangles over a single 2×1×4 block of the same material.
        g2.fill_box([0, 0, 0], [0, 3, 3], MAT_TRUNK);
        g2.fill_box([1, 0, 0], [1, 3, 3], MAT_TRUNK);
        let joined = g2.to_mesh().triangles();
        let mut g3 = MicroGrid::new([4, 4, 4], 0.5);
        g3.fill_box([0, 0, 0], [1, 3, 3], MAT_TRUNK);
        let single = g3.to_mesh().triangles();
        assert_eq!(joined, single, "touching same-material cells share no faces");
        assert!(solid > 0);
    }

    #[test]
    fn micro_mesh_vertex_winding_matches_normals() {
        let lib = VegArchetypeLibrary::new();
        for &kind in VegKind::ALL.iter() {
            let m = lib.template(kind, 0, VegLodLevel::VegLod0);
            assert!(!m.is_empty());
            for tri in m.indices.chunks(3) {
                let p = |i: usize| m.vertices[tri[i] as usize].position;
                let n = m.vertices[tri[0] as usize].normal;
                let (a, b, c) = (p(0), p(1), p(2));
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cross = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let dot = cross[0] * n[0] + cross[1] * n[1] + cross[2] * n[2];
                assert!(dot > 0.0, "{kind:?} triangle {tri:?} winds against its normal");
            }
        }
    }

    #[test]
    fn archetype_templates_exist_for_every_kind_and_lod() {
        let lib = VegArchetypeLibrary::new();
        for &kind in VegKind::ALL.iter() {
            for variant in 0..kind.variant_count() as u8 {
                for &lod in VegLodLevel::ALL.iter() {
                    let tpl = lib.template(kind, variant, lod);
                    assert_eq!(
                        tpl.is_empty(),
                        !lod.keeps(kind),
                        "{kind:?} v{variant} at {lod:?} emptiness must match keeps()"
                    );
                }
            }
        }
    }

    #[test]
    fn tree_triangle_counts_drop_monotonically_with_lod() {
        let lib = VegArchetypeLibrary::new();
        for &kind in [VegKind::OakTree, VegKind::PineTree, VegKind::BirchTree, VegKind::Shrub].iter() {
            let t0 = lib.template(kind, 0, VegLodLevel::VegLod0).triangles();
            let t1 = lib.template(kind, 0, VegLodLevel::VegLod1).triangles();
            assert!(t0 > t1, "{kind:?}: VegLod0 ({t0}) must exceed VegLod1 ({t1})");
            if kind.is_tree() {
                let t2 = lib.template(kind, 0, VegLodLevel::VegLod2).triangles();
                assert!(t1 > t2, "{kind:?}: VegLod1 ({t1}) must exceed VegLod2 ({t2})");
                // "ultra-cheap" far LOD: a coarse silhouette, not a mesh.
                assert!(t2 <= 150, "{kind:?} VegLod2 should be a handful of boxes, got {t2}");
            }
        }
        // Ground cover vanishes past VegLod0.
        assert!(lib.template(VegKind::GrassTuft, 0, VegLodLevel::VegLod1).is_empty());
        assert!(lib.template(VegKind::Wildflower, 0, VegLodLevel::VegLod1).is_empty());
    }

    #[test]
    fn archetype_generation_is_deterministic() {
        let a = VegArchetypeLibrary::new();
        let b = VegArchetypeLibrary::new();
        for &kind in VegKind::ALL.iter() {
            let ta = a.template(kind, 0, VegLodLevel::VegLod0);
            let tb = b.template(kind, 0, VegLodLevel::VegLod0);
            assert_eq!(ta.indices, tb.indices);
            assert_eq!(ta.vertices.len(), tb.vertices.len());
            for (x, y) in ta.vertices.iter().zip(&tb.vertices) {
                assert_eq!(x.position, y.position);
                assert_eq!(x.color_key(), y.color_key());
            }
        }
    }

    impl MicroVertex {
        /// Comparable key for determinism checks (floats are bit-identical
        /// across runs of the same build).
        fn color_key(&self) -> (u32, u32, u32, u32, u8) {
            (
                self.shade.to_bits(),
                self.ao.to_bits(),
                self.sway.to_bits(),
                self.height.to_bits(),
                self.material,
            )
        }
    }

    #[test]
    fn sway_weight_is_zero_at_base_and_one_at_tips() {
        let lib = VegArchetypeLibrary::new();
        let grass = lib.template(VegKind::GrassTuft, 0, VegLodLevel::VegLod0);
        let (min_sway, max_sway) = grass
            .vertices
            .iter()
            .fold((1.0f32, 0.0f32), |(lo, hi), v| (lo.min(v.sway), hi.max(v.sway)));
        assert!(min_sway <= 0.01, "blade bases must not sway (min {min_sway})");
        assert!(max_sway > 0.8, "blade tips must sway fully (max {max_sway})");
        let oak = lib.template(VegKind::OakTree, 0, VegLodLevel::VegLod0);
        let trunk_zero = oak
            .vertices
            .iter()
            .filter(|v| v.material == MAT_TRUNK)
            .all(|v| v.sway == 0.0);
        assert!(trunk_zero, "trunk vertices must never sway");
        let leaf_sways = oak
            .vertices
            .iter()
            .filter(|v| v.material == MAT_OAK_LEAF)
            .any(|v| v.sway > 0.5);
        assert!(leaf_sways, "crown tips must sway");
    }

    // -- Placement --------------------------------------------------------------

    fn gen(seed: u32) -> TerrainGenerator {
        TerrainConfig { seed, ..TerrainConfig::default() }.generator()
    }

    #[test]
    fn placement_is_deterministic_per_seed() {
        let g = gen(42);
        let coord = IVec3::new(1, 0, -2);
        let a = sample_chunk_vegetation(&g, coord, &HashSet::new());
        let b = sample_chunk_vegetation(&g, coord, &HashSet::new());
        assert_eq!(a, b);
        assert!(!a.is_empty(), "seed 42 chunk (1,0,-2) should have vegetation");
        let other_seed = gen(43);
        let c = sample_chunk_vegetation(&other_seed, coord, &HashSet::new());
        assert_ne!(
            a.iter().map(|i| (i.kind, i.x, i.z)).collect::<Vec<_>>(),
            c.iter().map(|i| (i.kind, i.x, i.z)).collect::<Vec<_>>(),
            "different seeds must place different vegetation"
        );
    }

    #[test]
    fn placement_respects_slope_elevation_and_surface_rules() {
        let g = gen(42);
        let sea = g.config.sea_level;
        let snow = g.config.snow_line_y;
        let mut checked = 0;
        for cz in -6..6 {
            for cx in -6..6 {
                for inst in sample_chunk_vegetation(&g, IVec3::new(cx, 0, cz), &HashSet::new()) {
                    let wx = inst.x.floor() as i32;
                    let wz = inst.z.floor() as i32;
                    let s = g.sample_column(wx, wz);
                    checked += 1;
                    assert!(s.height < snow, "nothing spawns on snow peaks");
                    match inst.kind {
                        VegKind::LilyPad => {
                            assert!(s.height < sea && s.height >= sea - 3, "lily pads float on shallow water");
                            assert_eq!(inst.y, sea + 1);
                        }
                        VegKind::BeachPebble | VegKind::ShoreReed => {
                            assert!(s.height >= sea, "shoreline scatter sits at/above sea level");
                            assert_eq!(g.surface_material(&s), crate::blocks::SAND);
                            assert_eq!(inst.y, s.height + 1);
                        }
                        _ => {
                            assert!(s.height > sea, "land veg sits above sea level");
                            assert!(
                                s.slope <= if inst.kind.is_tree() { TREE_MAX_SLOPE } else { COVER_MAX_SLOPE },
                                "{:?} spawned on slope {}",
                                inst.kind,
                                s.slope
                            );
                            assert_eq!(g.surface_material(&s), crate::blocks::GRASS);
                            assert_eq!(inst.y, s.height + 1, "instance sits on the surface cell");
                        }
                    }
                }
            }
        }
        assert!(checked > 500, "seed 42 region must contain vegetation, got {checked}");
    }

    #[test]
    fn trees_keep_minimum_spacing() {
        let g = gen(42);
        for cz in -4..4 {
            for cx in -4..4 {
                let insts = sample_chunk_vegetation(&g, IVec3::new(cx, 0, cz), &HashSet::new());
                let trees: Vec<(i32, i32)> = insts
                    .iter()
                    .filter(|i| i.kind.is_tree())
                    .map(|i| (i.x.floor() as i32, i.z.floor() as i32))
                    .collect();
                for (i, a) in trees.iter().enumerate() {
                    for b in &trees[i + 1..] {
                        let dx = a.0 - b.0;
                        let dz = a.1 - b.1;
                        assert!(
                            dx * dx + dz * dz >= 1,
                            "trees at {a:?} and {b:?} share a trunk cell"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cleared_set_suppresses_removed_instances() {
        let g = gen(42);
        let coord = IVec3::new(2, 0, 0);
        let base = sample_chunk_vegetation(&g, coord, &HashSet::new());
        assert!(!base.is_empty());
        // Mine the surface cell under the first instance: it must vanish, and
        // no other instance may change.
        let first = base[0];
        let wx = first.x.floor() as i32;
        let wz = first.z.floor() as i32;
        let mut cleared = HashSet::new();
        cleared.insert(IVec3::new(wx, first.y - 1, wz));
        let after = sample_chunk_vegetation(&g, coord, &cleared);
        assert!(
            !after.iter().any(|i| i.x.floor() as i32 == wx && i.z.floor() as i32 == wz),
            "mined column must lose its vegetation"
        );
        assert_eq!(after.len(), base.len() - 1, "only the mined column's instance is removed");
        // Building on top suppresses too.
        let mut cleared = HashSet::new();
        cleared.insert(IVec3::new(wx, first.y, wz));
        let after = sample_chunk_vegetation(&g, coord, &cleared);
        assert!(!after.iter().any(|i| i.x.floor() as i32 == wx && i.z.floor() as i32 == wz));
    }

    // -- Chunk batching -------------------------------------------------------------

    #[test]
    fn chunk_batch_stamps_instances_into_one_mesh() {
        let g = gen(42);
        let lib = VegArchetypeLibrary::new();
        let coord = IVec3::new(1, 0, 1);
        let origin = IVec3::new(coord.x * CHUNK_SIZE as i32, 0, coord.z * CHUNK_SIZE as i32);
        let insts = sample_chunk_vegetation(&g, coord, &HashSet::new());
        assert!(
            insts.iter().any(|i| i.kind.is_tree()),
            "test chunk must contain a tree for the LOD ladder check"
        );
        let mesh = mesh_chunk_vegetation(origin, &insts, VegLodLevel::VegLod0, &lib, &full_sky);
        assert!(!mesh.is_empty());
        // Every vertex stays inside the chunk column footprint horizontally and
        // above the surface vertically (tree crowns lean past the chunk edge
        // into the neighbor's airspace, so allow a generous margin).
        for v in &mesh.vertices {
            assert!(v.position[0] > -8.0 && v.position[0] < CHUNK_SIZE as f32 + 8.0);
            assert!(v.position[2] > -8.0 && v.position[2] < CHUNK_SIZE as f32 + 8.0);
            assert!(v.position[1] >= 0.0);
        }
        // VegLod1 drops the ground cover: strictly fewer triangles.
        let mesh1 = mesh_chunk_vegetation(origin, &insts, VegLodLevel::VegLod1, &lib, &full_sky);
        assert!(mesh1.indices.len() < mesh.indices.len());
        // VegLod2 keeps only trees.
        let mesh2 = mesh_chunk_vegetation(origin, &insts, VegLodLevel::VegLod2, &lib, &full_sky);
        assert!(mesh2.indices.len() < mesh1.indices.len());
    }

    #[test]
    fn baked_channels_are_in_range_and_sway_is_baked() {
        let g = gen(7);
        let lib = VegArchetypeLibrary::new();
        let coord = IVec3::new(0, 0, 0);
        let insts = sample_chunk_vegetation(&g, coord, &HashSet::new());
        let mesh = mesh_chunk_vegetation(IVec3::ZERO, &insts, VegLodLevel::VegLod0, &lib, &full_sky);
        assert!(!mesh.is_empty());
        let mut saw_grass_flag = false;
        let mut saw_sway = false;
        for v in &mesh.vertices {
            assert!((0.0..=1.0).contains(&v.color[0]) && (0.0..=1.0).contains(&v.color[1]));
            assert!((0.0..=1.0).contains(&v.color[2]));
            assert!((0.0..=9.0).contains(&v.color[3]));
            saw_grass_flag |= v.color[3] > 0.5;
            saw_sway |= v.color[2] > 0.5;
            assert!(v.tint[0] >= 0.0 && v.tint[1] >= 0.0 && v.tint[2] >= 0.0);
            assert!(v.tint[3] >= 0.0, "height above base must be non-negative");
        }
        assert!(saw_grass_flag, "ground cover must carry the grass fade flag");
        assert!(saw_sway, "some vertex must sway");
    }

    #[test]
    fn light_sampler_darkens_vegetation_in_caves() {
        let g = gen(42);
        let lib = VegArchetypeLibrary::new();
        let coord = IVec3::new(1, 0, 1);
        let insts = sample_chunk_vegetation(&g, coord, &HashSet::new());
        let lit = mesh_chunk_vegetation(IVec3::ZERO, &insts, VegLodLevel::VegLod0, &lib, &full_sky);
        let dark = mesh_chunk_vegetation(IVec3::ZERO, &insts, VegLodLevel::VegLod0, &lib, &|_| (0, 0));
        let lit_sky: f32 = lit.vertices.iter().map(|v| v.color[0]).sum();
        let dark_sky: f32 = dark.vertices.iter().map(|v| v.color[0]).sum();
        assert!(lit_sky > 0.0 && dark_sky == 0.0, "light sampling must flow into baked sky channel");
    }

    #[test]
    fn veg_lod_config_disks_are_ordered() {
        let cfg = VegLodConfig::default();
        let center = IVec3::ZERO;
        assert_eq!(cfg.level_at(center, IVec3::ZERO), Some(VegLodLevel::VegLod0));
        assert_eq!(
            cfg.level_at(center, IVec3::new(cfg.lod1_radius, 0, 0)),
            Some(VegLodLevel::VegLod1)
        );
        assert_eq!(
            cfg.level_at(center, IVec3::new(cfg.lod2_radius, 0, 0)),
            Some(VegLodLevel::VegLod2)
        );
        assert_eq!(
            cfg.level_at(center, IVec3::new(cfg.lod2_radius + 1, 0, 0)),
            None
        );
    }

    #[test]
    fn tree_colliders_block_trunk_and_ignore_ground_cover() {
        let oak = VegInstance {
            kind: VegKind::OakTree,
            variant: 0,
            x: 10.5,
            y: 20,
            surface_y: 20.0,
            z: 10.5,
            yaw: 0.0,
            scale: 1.0,
            tint: [1.0; 3],
        };
        let grass = VegInstance { kind: VegKind::GrassTuft, ..oak };
        assert!(tree_collider(&grass).is_none());
        let col = tree_collider(&oak).expect("oak must produce a collider");
        // Overlapping trunk
        assert!(aabb_collides_trees([10.0, 20.0, 10.0], [10.6, 21.8, 10.6], &[col]));
        // Clearly beside trunk
        assert!(!aabb_collides_trees([12.0, 20.0, 10.0], [12.6, 21.8, 10.6], &[col]));
        // Above trunk height
        assert!(!aabb_collides_trees([10.2, 30.0, 10.2], [10.8, 31.8, 10.8], &[col]));
    }
}

