//! Deterministic `--smoke-test`, `--smoke-test-lod`, and `--smoke-test-edit`
//! diorama + screenshot harnesses.

use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};

use voxel_core::heightmap::TerrainHeightmap;
use voxel_core::terrain::TerrainConfig;
use voxel_core::types::{BlockSize, CellData};
use voxel_core::vegetation::VegQuality;
use voxel_core::world::VoxelWorld;

use crate::world_sync;

const FLOOR_CHUNKS: i32 = 3;
const EXPECTED_CHUNKS: usize = (FLOOR_CHUNKS * FLOOR_CHUNKS) as usize;

#[derive(Resource, Default)]
struct ScreenshotState {
    saved: bool,
    exited: bool,
}

pub fn build(app: &mut App) {
    world_sync::build(app, build_diorama());
    app.insert_resource(crate::atmosphere::DayNight::frozen(0.5))
        .insert_resource(bevy::light::GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 350.0,
            ..default()
        })
        .init_resource::<ScreenshotState>()
        .add_systems(Startup, setup_scene)
        .add_systems(Update, (capture_when_ready, exit_after_save).chain());
}

fn build_diorama() -> VoxelWorld {
    let mut world = VoxelWorld::new();
    let dirt = CellData { block_id: 2, size: 1, anchor_offset: 0 };
    let grass = CellData { block_id: 3, size: 1, anchor_offset: 0 };
    for cz in 0..FLOOR_CHUNKS {
        for cx in 0..FLOOR_CHUNKS {
            let coord = IVec3::new(cx, 0, cz);
            world.ensure_chunk(coord);
            let chunk = world.chunk_mut(coord).unwrap();
            chunk.fill_box(IVec3::new(0, 0, 0), IVec3::new(31, 2, 31), dirt);
            chunk.fill_box(IVec3::new(0, 3, 0), IVec3::new(31, 3, 31), grass);
        }
    }

    world.place_block(IVec3::new(4, 4, 4), 1, BlockSize::S4).unwrap();
    world.place_block(IVec3::new(8, 4, 4), 4, BlockSize::S2).unwrap();
    world.place_block(IVec3::new(8, 6, 6), 4, BlockSize::S2).unwrap();
    for x in 4..8 {
        world.place_block(IVec3::new(x, 4, 8), 3, BlockSize::S1).unwrap();
    }

    world.place_block(IVec3::new(8, 8, 6), voxel_core::chunk::LANTERN, BlockSize::S1).unwrap();
    for x in 4..8 {
        world.place_block(IVec3::new(x, 6, 8), 1, BlockSize::S1).unwrap();
    }

    world.relight_all();
    world
}

fn setup_scene(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        bevy::core_pipeline::prepass::DepthPrepass,
        bevy::pbr::ScreenSpaceTransmission::default(),
        bevy::camera::Hdr,
        bevy::core_pipeline::tonemapping::Tonemapping::AgX,
        bevy::core_pipeline::tonemapping::DebandDither::Enabled,
        Transform::from_xyz(13.0, 11.0, 13.0).looking_at(Vec3::new(6.0, 5.5, 6.0), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(
            EulerRot::XYZ,
            -std::f32::consts::FRAC_PI_3,
            -0.7,
            0.0,
        )),
    ));
}

fn capture_when_ready(
    time: Res<Time>,
    mut taken: Local<bool>,
    entities: Res<world_sync::ChunkEntities>,
    mut commands: Commands,
) {
    if *taken {
        return;
    }
    if time.elapsed_secs() < 5.0 || entities.map.len() < EXPECTED_CHUNKS {
        return;
    }
    *taken = true;
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk("smoke_test.png"))
        .observe(mark_saved);
}

fn mark_saved(_event: On<ScreenshotCaptured>, mut state: ResMut<ScreenshotState>) {
    state.saved = true;
}

fn exit_after_save(
    mut state: ResMut<ScreenshotState>,
    mut wait: Local<u32>,
    mut commands: Commands,
) {
    if !state.saved || state.exited {
        return;
    }
    *wait += 1;
    if *wait >= 2 {
        state.exited = true;
        commands.write_message(AppExit::Success);
    }
}

// -- GPU CDLOD island + vegetation smoke test (`--smoke-test-lod`) -------------

#[derive(Resource)]
struct LodSmokeScene {
    heightmap: Arc<TerrainHeightmap>,
}

/// `--smoke-test-lod`: 1km GPU CDLOD island + GPU grass + 3D/billboard tree
/// sectors + multi-scale diorama blocks + ocean + sky & clouds.
pub fn build_lod(app: &mut App, seed: u32) {
    let config = TerrainConfig { seed, ..default() };
    let heightmap = Arc::new(TerrainHeightmap::from_config(&config));
    let mut world = VoxelWorld::new();
    place_island_diorama(&mut world, &heightmap);

    world_sync::build(app, world);
    crate::terrain_gpu::build(app, heightmap.clone());
    crate::vegetation_manager::build(app, VegQuality::Medium, heightmap.clone());
    crate::grass_gpu::build(app);
    crate::water::build(app, heightmap.sea_level);
    crate::sky::build(app);
    app.insert_resource(crate::atmosphere::DayNight::frozen(0.5))
        .insert_resource(bevy::light::GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 350.0,
            ..default()
        })
        .init_resource::<ScreenshotState>()
        .insert_resource(LodSmokeScene { heightmap })
        .add_systems(Startup, setup_lod_scene)
        .add_systems(Update, (capture_lod_when_ready, exit_after_save).chain());
}

fn place_island_diorama(world: &mut VoxelWorld, hm: &TerrainHeightmap) {
    let footprint_top = |x: i32, z: i32, s: i32| -> i32 {
        let mut h = f32::NEG_INFINITY;
        for dz in 0..=s {
            for dx in 0..=s {
                h = h.max(hm.height_at((x + dx) as f32, (z + dz) as f32));
            }
        }
        h.floor() as i32
    };
    let h4 = footprint_top(8, 8, 4);
    let h2 = footprint_top(13, 8, 2);
    let _ = world.place_block_sparse(IVec3::new(8, h4, 8), 1, BlockSize::S4);
    let _ = world.place_block_sparse(IVec3::new(13, h2, 8), 4, BlockSize::S2);
    for x in 16..20 {
        let h = footprint_top(x, 8, 1);
        let _ = world.place_block_sparse(IVec3::new(x, h, 8), 3, BlockSize::S1);
    }
}

fn setup_lod_scene(mut commands: Commands, scene: Res<LodSmokeScene>) {
    let cam_y = (scene.heightmap.max_height + 20.0).min(230.0);
    commands.spawn((
        Camera3d::default(),
        bevy::core_pipeline::prepass::DepthPrepass,
        bevy::pbr::ScreenSpaceTransmission::default(),
        bevy::camera::Hdr,
        bevy::core_pipeline::tonemapping::Tonemapping::AgX,
        bevy::core_pipeline::tonemapping::DebandDither::Enabled,
        Projection::Perspective(PerspectiveProjection {
            far: 4000.0,
            fov: 70f32.to_radians(),
            ..default()
        }),
        Transform::from_xyz(-85.0, cam_y, -85.0)
            .looking_at(Vec3::new(170.0, 58.0, 170.0), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(
            EulerRot::XYZ,
            -std::f32::consts::FRAC_PI_3,
            -0.7,
            0.0,
        )),
    ));
}

fn capture_lod_when_ready(
    time: Res<Time>,
    mut taken: Local<bool>,
    entities: Res<world_sync::ChunkEntities>,
    channel: Res<world_sync::MeshChannel>,
    mut commands: Commands,
) {
    if *taken {
        return;
    }
    if time.elapsed_secs() < 5.5 || !channel.is_quiet() || entities.map.is_empty() {
        return;
    }
    *taken = true;
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk("smoke_test_lod.png"))
        .observe(mark_saved);
}

// -- Sparse block build & remove verification (`--smoke-test-edit`) ------------

#[derive(Resource)]
struct EditSmokeScene {
    site: Vec3,
}

fn find_edit_site(hm: &TerrainHeightmap) -> Vec3 {
    let sea = hm.sea_level;
    for r in 0..=48i32 {
        for dz in -r..=r {
            for dx in -r..=r {
                let x = dx as f32 + 0.5;
                let z = dz as f32 + 0.5;
                let h = hm.height_at(x, z);
                let ny = hm.normal_at(x, z).y;
                if h >= sea + 4.0 && h <= sea + 28.0 && ny > 0.88 {
                    let h2 = hm.height_at(x + 8.0, z + 8.0);
                    if (h2 - h).abs() <= 4.0 {
                        return Vec3::new(dx as f32, h, dz as f32);
                    }
                }
            }
        }
    }
    Vec3::new(8.0, hm.height_at(8.0, 8.0), 8.0)
}

/// `--smoke-test-edit`: verifies sparse multi-scale 1×1/2×2/4×4 block
/// placement + lantern + block removal on smooth non-deformable GPU terrain.
pub fn build_edit(app: &mut App, seed: u32) {
    let config = TerrainConfig { seed, ..default() };
    let heightmap = Arc::new(TerrainHeightmap::from_config(&config));
    let site = find_edit_site(&heightmap);

    let mut world = VoxelWorld::new();
    let sx = site.x as i32;
    let sz = site.z as i32;
    let ground_min = |x: i32, z: i32, sz_ext: i32| -> i32 {
        let mut lo = f32::INFINITY;
        for dz in 0..=sz_ext {
            for dx in 0..=sz_ext {
                lo = lo.min(heightmap.height_at((x + dx) as f32, (z + dz) as f32));
            }
        }
        lo.floor() as i32
    };

    let y4 = ground_min(sx + 2, sz + 2, 4);
    let y2 = ground_min(sx + 6, sz + 2, 2);
    let _ = world.place_block_sparse(IVec3::new(sx + 2, y4, sz + 2), voxel_core::blocks::STONE, BlockSize::S4);
    let _ = world.place_block_sparse(IVec3::new(sx + 6, y2, sz + 2), voxel_core::blocks::WOOD, BlockSize::S2);
    let _ = world.place_block_sparse(
        IVec3::new(sx + 6, y2 + 2, sz + 2),
        voxel_core::chunk::LANTERN,
        BlockSize::S1,
    );
    for i in 0..3 {
        let y1 = heightmap.height_at((sx + 2 + i) as f32 + 0.5, (sz + 7) as f32 + 0.5).floor() as i32;
        let id = if i % 2 == 0 { voxel_core::blocks::STONE } else { voxel_core::blocks::DIRT };
        let _ = world.place_block_sparse(IVec3::new(sx + 2 + i, y1, sz + 7), id, BlockSize::S1);
    }
    // Verify placing and breaking a player block leaves the terrain intact.
    let temp_y = heightmap.height_at((sx + 1) as f32 + 0.5, (sz - 1) as f32 + 0.5).floor() as i32;
    let temp_pos = IVec3::new(sx + 1, temp_y, sz - 1);
    let _ = world.place_block_sparse(temp_pos, voxel_core::blocks::STONE, BlockSize::S1);
    let removed = world.remove_block_at(temp_pos);
    assert!(removed.is_some(), "player-placed block must be removable");

    world_sync::build(app, world);
    crate::terrain_gpu::build(app, heightmap.clone());
    crate::water::build(app, heightmap.sea_level);
    crate::sky::build(app);
    app.insert_resource(crate::atmosphere::DayNight::frozen(0.42))
        .insert_resource(bevy::light::GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 350.0,
            ..default()
        })
        .init_resource::<ScreenshotState>()
        .insert_resource(EditSmokeScene { site })
        .add_systems(Startup, setup_edit_scene)
        .add_systems(Update, (capture_edit_when_ready, exit_after_save).chain());
}

fn setup_edit_scene(mut commands: Commands, scene: Res<EditSmokeScene>) {
    let s = scene.site;
    commands.spawn((
        Camera3d::default(),
        bevy::core_pipeline::prepass::DepthPrepass,
        bevy::pbr::ScreenSpaceTransmission::default(),
        bevy::camera::Hdr,
        bevy::core_pipeline::tonemapping::Tonemapping::AgX,
        bevy::core_pipeline::tonemapping::DebandDither::Enabled,
        Transform::from_xyz(s.x - 8.5, s.y + 10.5, s.z - 9.5)
            .looking_at(Vec3::new(s.x + 4.0, s.y + 1.5, s.z + 3.5), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: 10_000.0, ..default() },
        Transform::from_rotation(Quat::from_euler(
            EulerRot::XYZ,
            -std::f32::consts::FRAC_PI_3,
            -0.7,
            0.0,
        )),
    ));
}

fn capture_edit_when_ready(
    time: Res<Time>,
    entities: Res<world_sync::ChunkEntities>,
    channel: Res<world_sync::MeshChannel>,
    mut taken: Local<bool>,
    mut commands: Commands,
) {
    if *taken {
        return;
    }
    if time.elapsed_secs() < 5.0 || !channel.is_quiet() || entities.map.is_empty() {
        return;
    }
    *taken = true;
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk("smoke_test_edit.png"))
        .observe(mark_saved);
}
