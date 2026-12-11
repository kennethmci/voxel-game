//! `voxel_client` entry point: CLI args + app assembly.
//!
//! `--smoke-test` runs the deterministic diorama/screenshot harness,
//! `--smoke-test-lod` the LOD-ring distance-horizon harness; otherwise the
//! interactive viewer starts (terrain + player arrive in Phase 4).

mod debris;
mod lod_manager;
mod material;
mod player;
mod smoke_test;
mod textures;
mod world_sync;

use bevy::prelude::*;
use voxel_core::terrain::TerrainConfig;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    let smoke_lod = args.iter().any(|a| a == "--smoke-test-lod");
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                // Bevy resolves `assets/` next to the executable, which only
                // happens to be right under `cargo run`. Bake the crate's real
                // asset directory in at compile time so launching
                // `./target/debug/voxel_client` from any directory still finds
                // `shaders/voxel_light.wesl`. Without it the custom material
                // has no shader and NO chunk geometry draws at all.
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").to_string(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "voxel-game".into(),
                    ..default()
                }),
                ..default()
            }),
    );

    if smoke {
        smoke_test::build(&mut app);
    } else if smoke_lod {
        smoke_test::build_lod(&mut app, seed);
    } else {
        build_interactive(&mut app, seed);
    }
    app.run();
}

/// Interactive mode: procedural terrain streamed around the player, the
/// concentric Lod1–Lod3 rings beyond it, plus the first-person controller.
fn build_interactive(app: &mut App, seed: u32) {
    let config = TerrainConfig { seed, ..default() };
    let lod = lod_manager::LodConfig::default();
    world_sync::build(
        app,
        voxel_core::world::VoxelWorld::new(),
        Some(config.clone()),
        lod.lod0_radius,
    );
    lod_manager::build(app, lod, config.clone());
    player::build(app);

    app.add_systems(Startup, move |mut commands: Commands| {
        commands.insert_resource(ClearColor(player::SKY_COLOR));
        player::spawn(&mut commands, &config);
        commands.spawn((
            DirectionalLight { illuminance: 10_000.0, ..default() },
            Transform::from_rotation(Quat::from_euler(
                EulerRot::XYZ,
                -std::f32::consts::FRAC_PI_6,
                -0.7,
                0.0,
            )),
        ));
        commands.insert_resource(bevy::light::GlobalAmbientLight {
            color: Color::WHITE,
            brightness: 350.0,
            ..default()
        });
    });
}
