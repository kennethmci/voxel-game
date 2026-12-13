//! Deterministic `--smoke-test` / `--smoke-test-lod` diorama + screenshot
//! harnesses.
//!
//! `cargo run -p voxel_client -- --smoke-test` must exit `0` after writing
//! `smoke_test.png`: a fixed multi-scale diorama, a fixed camera, and a
//! `Screenshot` entity observed by `save_to_disk` a few frames in.
//!
//! `cargo run -p voxel_client -- --smoke-test-lod` must exit `0` after writing
//! `smoke_test_lod.png`: an elevated camera over a Lod0 diorama whose terrain
//! rolls through the Lod1/Lod2/Lod3 rings into the distance fog.

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};

use voxel_core::terrain::TerrainConfig;
use voxel_core::types::{BlockSize, CellData};
use voxel_core::world::VoxelWorld;

use crate::lod_manager::{self, LodWorldManager};
use crate::world_sync;

const FLOOR_CHUNKS: i32 = 3;
const EXPECTED_CHUNKS: usize = (FLOOR_CHUNKS * FLOOR_CHUNKS) as usize;

/// Outer circular ring radius for the LOD smoke scene (kept smaller than the
/// interactive default so the screenshot converges quickly).
const LOD_SMOKE_RING: i32 = 32;
/// Lod0 streamed chunks: the circular `DEFAULT_LOD0_RADIUS` disk around center.
const EXPECTED_LOD0_CHUNKS: usize =
    voxel_core::lod::lod_disk_count(lod_manager::DEFAULT_LOD0_RADIUS);
/// Coarse chunks: everything inside the outer disk that is not Lod0.
const EXPECTED_COARSE_CHUNKS: usize =
    voxel_core::lod::lod_disk_count(LOD_SMOKE_RING) - EXPECTED_LOD0_CHUNKS;

/// Set once the `ScreenshotCaptured` observer chain (incl. `save_to_disk`)
/// has run; the app exits one frame later so the PNG is definitely flushed.
#[derive(Resource, Default)]
struct ScreenshotState {
    saved: bool,
    exited: bool,
}

pub fn build(app: &mut App) {
    world_sync::build(app, build_diorama(), None, 4);
    // Frozen clock at local noon: the screenshot must be byte-stable, and the
    // sun at its zenith puts a fully lit top face at ~1.0 linear.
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

/// Flat floor (3x1x3 chunks, solid y = 0..4, dirt with a grass top) plus the
/// fixed multi-scale test pattern from the spec.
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

    // Deterministic multi-scale test pattern.
    world.place_block(IVec3::new(4, 4, 4), 1, BlockSize::S4).unwrap();
    world.place_block(IVec3::new(8, 4, 4), 4, BlockSize::S2).unwrap();
    world.place_block(IVec3::new(8, 6, 6), 4, BlockSize::S2).unwrap();
    for x in 4..8 {
        world.place_block(IVec3::new(x, 4, 8), 3, BlockSize::S1).unwrap();
    }

    // Lighting showcase, placed inside the fixed camera's view: a lantern on
    // top of the wood block (warm blocklight falloff) and a stone shelf cantilevered
    // off the big cube (skylight gradient + AO on the step underneath it).
    world.place_block(IVec3::new(8, 8, 6), voxel_core::chunk::LANTERN, BlockSize::S1).unwrap();
    for x in 4..8 {
        world.place_block(IVec3::new(x, 6, 8), 1, BlockSize::S1).unwrap();
    }

    // The floor was written straight into the chunks, so lighting has to be
    // computed once by hand; every later edit keeps it current on its own.
    world.relight_all();
    world
}

/// Fixed camera at `(13, 11, 13)` looking at `(6, 5.5, 6)` with sunlight.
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

/// Waits until every floor chunk has a mesh entity (async meshing done and
/// uploaded), then takes the screenshot; `exit_after_save` quits once the
/// PNG is on disk.
fn capture_when_ready(
    time: Res<Time>,
    mut taken: Local<bool>,
    entities: Res<world_sync::ChunkEntities>,
    mut commands: Commands,
) {
    if *taken {
        return;
    }
    // Gate on wall-clock time, not frame count: first-run shader compilation
    // (RADV PBR pipelines) can outlive dozens of frames, and meshes are
    // silently skipped until their pipelines are prepared.
    if time.elapsed_secs() < 5.0 || entities.map.len() < EXPECTED_CHUNKS {
        return;
    }
    *taken = true;
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk("smoke_test.png"))
        .observe(mark_saved);
}

/// `save_to_disk` writes the PNG synchronously in its own observer on the
/// same event; we just record that the capture happened.
fn mark_saved(_event: On<ScreenshotCaptured>, mut state: ResMut<ScreenshotState>) {
    state.saved = true;
}

/// Exits with code 0 one frame after the screenshot was saved.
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

// -- LOD ring smoke test -------------------------------------------------------

/// Terrain generator for the diorama placement (same seed the rings stream with).
#[derive(Resource)]
struct LodSmokeScene {
    generator: std::sync::Arc<voxel_core::terrain::TerrainGenerator>,
}

/// `--smoke-test-lod`: Lod0 terrain + a multi-scale diorama in the center,
/// Lod1/Lod2/Lod3 rolling terrain out to the horizon, and material distance
/// fog blending the outer ring into the sky color.
pub fn build_lod(app: &mut App, seed: u32) {
    let config = TerrainConfig { seed, ..default() };
    let generator = std::sync::Arc::new(voxel_core::terrain::TerrainGenerator::new(config));
    let lod = lod_manager::LodConfig {
        lod3_radius: LOD_SMOKE_RING,
        ..default()
    };
    world_sync::build(app, VoxelWorld::new(), Some(generator.clone()), lod.lod0_radius);
    lod_manager::build(app, lod, generator.clone());
    // Micro-voxel vegetation is part of this gate: the shot must show lush
    // grass/trees nearby dissolving through VegLod1/VegLod2 into the fogged
    // horizon (plan-micro-voxel-vegetation.md). The diorama gate stays
    // vegetation-free (unchanged baseline).
    {
        let world = app.world().resource::<world_sync::SharedWorld>().0.clone();
        crate::vegetation_manager::build(
            app,
            voxel_core::vegetation::VegLodConfig::default(),
            generator.clone(),
            world,
        );
    }
    // Water is part of this gate: the streamed terrain carries oceans and
    // lakes through every ring, so the shot exercises the water material
    // (waves, Fresnel, depth tint, fog) end to end.
    crate::water::build(app, generator.config.sea_level as f32);
    // The sky dome + cloud layer are part of this gate: the shot must show the
    // sky gradient and clouds dissolving into the horizon fog with no seam.
    crate::sky::build(app);
    // Frozen noon (same as the diorama gate): the ring seams, fog gradient and
    // sky/cloud dissolve must read clearly; the diorama shot carries the
    // shadow/bloom evidence.
    app.insert_resource(crate::atmosphere::DayNight::frozen(0.5))
        .insert_resource(bevy::light::GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 350.0,
            ..default()
        })
        .init_resource::<ScreenshotState>()
        .insert_resource(LodSmokeScene { generator })
        .add_systems(Startup, setup_lod_scene)
        .add_systems(
            Update,
            (place_lod_diorama, capture_lod_when_ready, exit_after_save).chain(),
        );
}

/// Elevated camera looking from inside the Lod0 region, across the Lod0/Lod1
/// boundary, toward the fogged horizon — with the horizon itself in frame so
/// the sky gradient and the cloud layer's fade into the fog are verifiable.
fn setup_lod_scene(mut commands: Commands, scene: Res<LodSmokeScene>) {
    // High oblique view just below the cloud slab (base 300): the lower half
    // shows the Lod0/Lod1/Lod2 chunk grid rolling into the fog-faded horizon
    // — the angle where LOD seams, cracks, and shading artifacts are
    // impossible to hide — and the upper band shows the sky gradient with the
    // cloud layer dissolving into that fog. The wide fov keeps both the
    // ground under the camera and the horizon in one frame. The far plane must
    // clear the whole ring disk (48 chunks = 1536 units) and the 3000-unit dome.
    let cam_y = scene.generator.config.max_height as f32 + 40.0;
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
        Transform::from_xyz(-60.0, cam_y, -60.0)
            .looking_at(Vec3::new(200.0, cam_y - 140.0, 200.0), Vec3::Y),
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

/// One the center chunk has streamed in, stands the 1x1 / 2x2 / 4x4 diorama on
/// the terrain surface near the origin (deterministic: heights come from the
/// same heightmap the chunk was generated from). Each block sits on the
/// highest column under its footprint so placement can never be obstructed.
fn place_lod_diorama(
    world: Res<world_sync::SharedWorld>,
    scene: Res<LodSmokeScene>,
    mut done: Local<bool>,
) {
    if *done {
        return;
    }
    let gen = &scene.generator;
    // Surface height under the S x S footprint of a block anchored at (x, z).
    let footprint_top = |x: i32, z: i32, s: i32| -> i32 {
        let mut h = i32::MIN;
        for dz in 0..s {
            for dx in 0..s {
                h = h.max(gen.surface_height(x + dx, z + dz));
            }
        }
        h
    };
    let h4 = footprint_top(8, 8, 4);
    let h2 = footprint_top(13, 8, 2);
    let max_y = (h4 + 4).max(h2 + 2);
    let top_cy = max_y.div_euclid(voxel_core::types::CHUNK_SIZE as i32);

    let mut world = world.0.write().unwrap();
    for cy in 0..=top_cy {
        if !world.is_loaded(IVec3::new(0, cy, 0)) {
            return;
        }
    }
    *done = true;

    world.place_block(IVec3::new(8, h4 + 1, 8), 1, BlockSize::S4).unwrap();
    world.place_block(IVec3::new(13, h2 + 1, 8), 4, BlockSize::S2).unwrap();
    for x in 16..20 {
        let h = footprint_top(x, 8, 1);
        world.place_block(IVec3::new(x, h + 1, 8), 3, BlockSize::S1).unwrap();
    }
}

/// Fires once every Lod0 chunk has a mesh AND the coarse ring has fully
/// converged — including vertical stacks, so "converged" means both pipelines
/// are quiescent (nothing pending, nothing in flight) and stable for a few
/// frames (with a wall-clock fallback so the gate can never hang).
fn capture_lod_when_ready(
    time: Res<Time>,
    mut taken: Local<bool>,
    mut stable: Local<u32>,
    entities: Res<world_sync::ChunkEntities>,
    stream: Res<world_sync::TerrainStream>,
    lod: Res<LodWorldManager>,
    veg: Option<Res<crate::vegetation_manager::VegLodManager>>,
    mut commands: Commands,
) {
    if *taken {
        return;
    }
    let converged = entities.map.len() >= EXPECTED_LOD0_CHUNKS
        && lod.rendered.len() >= EXPECTED_COARSE_CHUNKS
        && stream.is_quiet()
        && lod.is_quiet()
        && veg.as_ref().is_none_or(|v| v.is_quiet());
    *stable = if converged { *stable + 1 } else { 0 };
    // Vertical stacks arrive in waves; require a quiet stretch before shooting.
    if time.elapsed_secs() < 6.0 || (*stable < 45 && time.elapsed_secs() < 40.0) {
        return;
    }
    *taken = true;
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk("smoke_test_lod.png"))
        .observe(mark_saved);
}
