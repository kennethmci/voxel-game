//! Static 1km × 1km island tree sectors (`8 × 8` grid of `128 m × 128 m`
//! sectors) with 2-level distance LOD (low-poly 3D near, 2D billboard far).
//!
//! All trees are placed and baked once at startup across parallel worker
//! threads (~18 ms total), with O(1) trunk collider lookup and a <0.005 ms
//! per-frame visibility toggle. Grass is handled separately on the GPU in
//! [`crate::grass_gpu`].

use std::sync::Arc;

use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use voxel_core::heightmap::{TerrainHeightmap, TERRAIN_HALF, TERRAIN_SIZE};
use voxel_core::vegetation::{
    aabb_collides_trees, build_tree_sector_meshes, place_island_trees, tree_collider, tree_sector,
    TreeCollider, VegMeshData, VegQuality, TREE_SECTOR_GRID, TREE_SECTOR_SIZE,
};

use crate::vegetation::{VegetationMaterial, ATTRIBUTE_VEG_TINT};

/// Runtime vegetation quality resource (settings-screen seam).
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VegConfig {
    pub quality: VegQuality,
}

impl Default for VegConfig {
    fn default() -> Self {
        Self { quality: VegQuality::Medium }
    }
}

/// Shared vegetation material and sprite-array texture handles.
#[derive(Resource)]
pub struct VegAssets {
    pub material: Handle<VegetationMaterial>,
    pub sprites: Handle<Image>,
}

/// Number of spatial trunk-collider buckets per axis (`16 × 16` cells of `64 m`).
const COLLIDER_GRID: usize = 16;
const COLLIDER_CELL_SIZE: f32 = TERRAIN_SIZE as f32 / COLLIDER_GRID as f32;

struct SectorRender {
    center_xz: Vec2,
    near: Option<Entity>,
    far: Option<Entity>,
    showing_near: Option<bool>,
}

/// Baked static tree sectors and spatial trunk-collider buckets.
#[derive(Resource)]
pub struct VegManager {
    sectors: Vec<SectorRender>,
    collider_buckets: Vec<Vec<TreeCollider>>,
}

impl VegManager {
    /// True if axis-aligned player box `[min, max]` overlaps any tree trunk.
    pub fn collides_player(&self, min: Vec3, max: Vec3) -> bool {
        let bmin = [min.x, min.y, min.z];
        let bmax = [max.x, max.y, max.z];
        let x0 = (((min.x - 1.5) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let x1 = (((max.x + 1.5) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let z0 = (((min.z - 1.5) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let z1 = (((max.z + 1.5) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        for bz in z0..=z1 {
            for bx in x0..=x1 {
                let cols = &self.collider_buckets[bz * COLLIDER_GRID + bx];
                if aabb_collides_trees(bmin, bmax, cols) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns tree trunk colliders within `radius` meters of `pos` (for `ambient_fx`).
    pub fn nearby_trees(&self, pos: Vec3, radius: f32) -> Vec<TreeCollider> {
        let r2 = radius * radius;
        let x0 = (((pos.x - radius) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let x1 = (((pos.x + radius) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let z0 = (((pos.z - radius) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let z1 = (((pos.z + radius) + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let mut out = Vec::new();
        for bz in z0..=z1 {
            for bx in x0..=x1 {
                for &c in &self.collider_buckets[bz * COLLIDER_GRID + bx] {
                    let dx = c.x - pos.x;
                    let dz = c.z - pos.z;
                    if dx * dx + dz * dz <= r2 {
                        out.push(c);
                    }
                }
            }
        }
        out
    }
}

#[derive(Resource)]
struct PendingTreeInit {
    heightmap: Arc<TerrainHeightmap>,
}

/// Installs the static tree sector manager, material, and LOD visibility toggle.
pub fn build(app: &mut App, quality: VegQuality, heightmap: Arc<TerrainHeightmap>) {
    crate::vegetation::build(app);
    app.insert_resource(VegConfig { quality })
        .insert_resource(PendingTreeInit { heightmap })
        .add_systems(Startup, (setup_veg_assets, setup_veg_sectors).chain())
        .add_systems(
            Update,
            (
                update_tree_lod,
                crate::vegetation::sync_vegetation_material
                    .after(crate::atmosphere::sync_voxel_material),
            ),
        );
}

pub(crate) fn setup_veg_assets(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<VegetationMaterial>>,
) {
    let sprites = images.add(crate::textures::veg_sprite_texture_array());
    let material = materials.add(VegetationMaterial {
        sun_color: LinearRgba::WHITE,
        torch_color: LinearRgba::WHITE,
        fog_color: LinearRgba::WHITE,
        sun_dir: Vec4::Y,
        params0: Vec4::new(0.1, 1e9, 1e9 + 1.0, 0.0),
        wind: Vec4::new(1.0, 0.0, 0.15, 0.0),
        sky_zenith: Vec4::new(0.2, 0.2, 0.25, 1.0),
        ground_bounce: Vec4::new(0.05, 0.045, 0.04, 1.0),
        fog_params: Vec4::ZERO,
        sprites: sprites.clone(),
    });
    commands.insert_resource(VegAssets { material, sprites });
}

fn to_bevy_veg_mesh(data: VegMeshData) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, data.positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, data.normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, data.light);
    mesh.insert_attribute(ATTRIBUTE_VEG_TINT, data.tint);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, data.uvs);
    mesh.insert_indices(Indices::U32(data.indices));
    mesh
}

fn setup_veg_sectors(
    mut commands: Commands,
    init: Res<PendingTreeInit>,
    veg_assets: Res<VegAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let hm = &init.heightmap;
    let trees = place_island_trees(hm, hm.seed);

    let sector_count = TREE_SECTOR_GRID * TREE_SECTOR_GRID;
    let mut sector_trees: Vec<Vec<_>> = vec![Vec::new(); sector_count];
    let mut collider_buckets: Vec<Vec<TreeCollider>> = vec![Vec::new(); COLLIDER_GRID * COLLIDER_GRID];

    for t in &trees {
        let (sx, sz) = tree_sector(t.x, t.z);
        sector_trees[sz * TREE_SECTOR_GRID + sx].push(*t);

        let bx = ((t.x + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        let bz = ((t.z + TERRAIN_HALF) / COLLIDER_CELL_SIZE)
            .floor()
            .clamp(0.0, (COLLIDER_GRID - 1) as f32) as usize;
        collider_buckets[bz * COLLIDER_GRID + bx].push(tree_collider(t));
    }

    // Bake all 64 sector mesh pairs in parallel.
    let mut baked: Vec<(Option<VegMeshData>, Option<VegMeshData>)> = (0..sector_count)
        .map(|_| (None, None))
        .collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let per_worker = sector_count.div_ceil(workers);

    std::thread::scope(|s| {
        for (w, out_slice) in baked.chunks_mut(per_worker).enumerate() {
            let start = w * per_worker;
            let src = &sector_trees;
            s.spawn(move || {
                for (offset, slot) in out_slice.iter_mut().enumerate() {
                    let idx = start + offset;
                    if !src[idx].is_empty() {
                        *slot = build_tree_sector_meshes(&src[idx]);
                    }
                }
            });
        }
    });

    let mut sectors = Vec::with_capacity(sector_count);
    for (idx, (near_opt, far_opt)) in baked.into_iter().enumerate() {
        let sx = idx % TREE_SECTOR_GRID;
        let sz = idx / TREE_SECTOR_GRID;
        let center_xz = Vec2::new(
            -TERRAIN_HALF + (sx as f32 + 0.5) * TREE_SECTOR_SIZE,
            -TERRAIN_HALF + (sz as f32 + 0.5) * TREE_SECTOR_SIZE,
        );
        let near = near_opt.map(|m| {
            commands
                .spawn((
                    Mesh3d(meshes.add(to_bevy_veg_mesh(m))),
                    MeshMaterial3d(veg_assets.material.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                ))
                .id()
        });
        let far = far_opt.map(|m| {
            commands
                .spawn((
                    Mesh3d(meshes.add(to_bevy_veg_mesh(m))),
                    MeshMaterial3d(veg_assets.material.clone()),
                    Transform::default(),
                    Visibility::Inherited,
                    bevy::light::NotShadowCaster,
                ))
                .id()
        });
        if near.is_some() || far.is_some() {
            sectors.push(SectorRender {
                center_xz,
                near,
                far,
                showing_near: Some(false),
            });
        }
    }

    commands.insert_resource(VegManager { sectors, collider_buckets });
    commands.remove_resource::<PendingTreeInit>();
}

fn update_tree_lod(
    config: Res<VegConfig>,
    mut mgr: Option<ResMut<VegManager>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut vis_q: Query<&mut Visibility>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::VegLod);
    let Some(ref mut mgr) = mgr.as_deref_mut() else {
        return;
    };
    let Ok(cam) = cameras.single() else { return };
    let cam_xz = Vec2::new(cam.translation().x, cam.translation().z);
    // Include half sector diagonal (~90.5 m) so sectors stay 3D whenever any
    // tree inside them is within `tree_3d_distance`.
    let threshold = config.quality.tree_3d_distance() + TREE_SECTOR_SIZE * 0.71;
    let thresh_sq = threshold * threshold;

    for sector in &mut mgr.sectors {
        let want_near = (sector.center_xz - cam_xz).length_squared() <= thresh_sq;
        if sector.showing_near == Some(want_near) {
            continue;
        }
        sector.showing_near = Some(want_near);
        if let Some(e) = sector.near {
            if let Ok(mut v) = vis_q.get_mut(e) {
                *v = if want_near { Visibility::Inherited } else { Visibility::Hidden };
            }
        }
        if let Some(e) = sector.far {
            if let Ok(mut v) = vis_q.get_mut(e) {
                *v = if want_near { Visibility::Hidden } else { Visibility::Inherited };
            }
        }
    }
}
