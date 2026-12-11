//! Deterministic `--smoke-test` diorama + screenshot harness.
//!
//! `cargo run -p voxel_client -- --smoke-test` must exit `0` after writing
//! `smoke_test.png`: a fixed multi-scale diorama, a fixed camera, and a
//! `Screenshot` entity observed by `save_to_disk` a few frames in.

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};

use voxel_core::types::{BlockSize, CellData};
use voxel_core::world::VoxelWorld;

use crate::world_sync;

const FLOOR_CHUNKS: i32 = 3;
const EXPECTED_CHUNKS: usize = (FLOOR_CHUNKS * FLOOR_CHUNKS) as usize;

/// Set once the `ScreenshotCaptured` observer chain (incl. `save_to_disk`)
/// has run; the app exits one frame later so the PNG is definitely flushed.
#[derive(Resource, Default)]
struct ScreenshotState {
    saved: bool,
    exited: bool,
}

pub fn build(app: &mut App) {
    world_sync::build(app, build_diorama(), None);
    // Frozen clock at local noon: the screenshot must be byte-stable, and the
    // sun at its zenith puts a fully lit top face at ~1.0 linear.
    app.insert_resource(crate::material::DayNight::frozen(0.5))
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
