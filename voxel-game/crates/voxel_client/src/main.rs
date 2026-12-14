//! `voxel_client` entry point: CLI args + app assembly.
//!
//! `--smoke-test` runs the deterministic diorama/screenshot harness,
//! `--smoke-test-lod` the 1km GPU CDLOD island + vegetation harness,
//! `--smoke-test-edit` the sparse block placement harness; otherwise the
//! interactive viewer starts.

mod ambient_fx;
mod atmosphere;
mod debris;
mod grass_gpu;
mod hud;
mod lighting;
mod material;
mod player;
mod profiler;
mod sky;
mod smoke_test;
mod terrain_gpu;
mod textures;
mod vegetation;
mod vegetation_manager;
mod water;
mod weather;
mod world_sync;

use std::sync::Arc;

use bevy::prelude::*;
use voxel_core::heightmap::TerrainHeightmap;
use voxel_core::terrain::TerrainConfig;
use voxel_core::vegetation::VegQuality;
use voxel_core::world::VoxelWorld;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    let smoke_lod = args.iter().any(|a| a == "--smoke-test-lod");
    let smoke_edit = args.iter().any(|a| a == "--smoke-test-edit");
    let perf_test = args.iter().any(|a| a == "--perf-test");
    let seed = arg_val(&args, "--seed").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let cli_time = arg_val(&args, "--time").and_then(|s| s.parse::<f32>().ok());
    let cli_day_length = arg_val(&args, "--day-length").and_then(|s| s.parse::<f32>().ok());
    let cli_cloud_quality =
        arg_val(&args, "--cloud-quality").and_then(sky::CloudQuality::parse);
    let cli_lighting_quality =
        arg_val(&args, "--lighting-quality").and_then(lighting::LightingQuality::parse);
    let cli_water_quality =
        arg_val(&args, "--water-quality").and_then(water::WaterQuality::parse);
    let cli_weather = arg_val(&args, "--weather").and_then(weather::WeatherKind::parse);
    let cli_weather_quality =
        arg_val(&args, "--weather-quality").and_then(weather::WeatherQuality::parse);
    let cli_veg_quality =
        arg_val(&args, "--veg-quality").and_then(VegQuality::parse);
    let cli_terrain_quality = arg_val(&args, "--terrain-quality")
        .or_else(|| arg_val(&args, "--lod-quality"))
        .and_then(terrain_gpu::TerrainDetailQuality::parse);

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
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
    } else if smoke_edit {
        smoke_test::build_edit(&mut app, seed);
    } else {
        build_interactive(
            &mut app,
            seed,
            cli_time,
            cli_day_length,
            cli_cloud_quality,
            cli_lighting_quality,
            cli_water_quality,
            cli_weather,
            cli_weather_quality,
            cli_veg_quality,
            cli_terrain_quality,
            perf_test,
        );
    }
    if (smoke || smoke_lod || smoke_edit) && cli_lighting_quality.is_some() {
        let q = cli_lighting_quality.unwrap();
        app.world_mut().resource_mut::<lighting::LightingConfig>().quality = q;
    }
    if (smoke_lod || smoke_edit) && cli_terrain_quality.is_some() {
        let q = cli_terrain_quality.unwrap();
        app.world_mut().resource_mut::<terrain_gpu::TerrainDetailConfig>().quality = q;
    }
    if smoke_lod && cli_veg_quality.is_some() {
        let q = cli_veg_quality.unwrap();
        if let Some(mut vc) = app.world_mut().get_resource_mut::<vegetation_manager::VegConfig>() {
            vc.quality = q;
        }
    }
    app.run();
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

#[allow(clippy::too_many_arguments)]
fn build_interactive(
    app: &mut App,
    seed: u32,
    cli_time: Option<f32>,
    cli_day_length: Option<f32>,
    cli_cloud_quality: Option<sky::CloudQuality>,
    cli_lighting_quality: Option<lighting::LightingQuality>,
    cli_water_quality: Option<water::WaterQuality>,
    cli_weather: Option<weather::WeatherKind>,
    cli_weather_quality: Option<weather::WeatherQuality>,
    cli_veg_quality: Option<VegQuality>,
    cli_terrain_quality: Option<terrain_gpu::TerrainDetailQuality>,
    perf_test: bool,
) {
    let config = TerrainConfig { seed, ..default() };
    let heightmap = Arc::new(TerrainHeightmap::from_config(&config));

    world_sync::build(app, VoxelWorld::new());
    if let Some(q) = cli_lighting_quality {
        app.world_mut().resource_mut::<lighting::LightingConfig>().quality = q;
    }
    terrain_gpu::build(app, heightmap.clone());
    if let Some(q) = cli_terrain_quality {
        app.world_mut().resource_mut::<terrain_gpu::TerrainDetailConfig>().quality = q;
    }
    if std::env::var("VOXEL_NO_VEG").is_err() {
        let veg_q = cli_veg_quality.unwrap_or(VegQuality::Medium);
        vegetation_manager::build(app, veg_q, heightmap.clone());
        grass_gpu::build(app);
    }
    sky::build(app);
    if let Some(q) = cli_cloud_quality {
        app.world_mut().resource_mut::<sky::CloudConfig>().quality = q;
    }
    water::build(app, heightmap.sea_level);
    if let Some(q) = cli_water_quality {
        app.world_mut().resource_mut::<water::WaterConfig>().quality = q;
    }
    weather::build_visuals(app, heightmap.snow_line_y, heightmap.sea_level);
    if let Some(q) = cli_weather_quality {
        app.world_mut().resource_mut::<weather::WeatherConfig>().quality = q;
    }
    {
        let mut w = app.world_mut().resource_mut::<weather::WeatherState>();
        match cli_weather {
            Some(kind) => {
                w.auto_cycle = false;
                w.snap_to(kind);
            }
            None => w.auto_cycle = true,
        }
    }
    atmosphere::add_time_controls(app);
    player::build(app);
    hud::build(app);
    ambient_fx::build(app);
    if perf_test {
        profiler::build_perf_test(app, heightmap.sea_level);
    }
    add_shot_hook(app);

    if cli_time.is_some() || cli_day_length.is_some() {
        let mut cycle = app.world_mut().resource_mut::<atmosphere::DayNight>();
        if let Some(t) = cli_time {
            cycle.time = t.rem_euclid(1.0);
            if std::env::var("VOXEL_SHOT").is_ok() {
                cycle.day_length_secs = 0.0;
            }
        }
        if let Some(d) = cli_day_length {
            cycle.day_length_secs = d;
        }
    }

    let spawn_hm = heightmap.clone();
    app.add_systems(Startup, move |mut commands: Commands| {
        player::spawn(&mut commands, &spawn_hm);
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

/// Headless screenshot hook for debugging shared views (`VOXEL_SHOT=1`).
fn add_shot_hook(app: &mut App) {
    if std::env::var("VOXEL_SHOT").is_err() {
        return;
    }
    let delay: f32 = std::env::var("VOXEL_SHOT_DELAY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
    #[derive(Resource, Default)]
    struct ShotState(bool);
    app.init_resource::<ShotState>().add_systems(
        Update,
        (
            move |time: Res<Time>,
                  mut players: Query<(&mut Transform, &mut player::Player)>,
                  mut done: Local<bool>| {
                if *done || time.elapsed_secs() < delay {
                    return;
                }
                *done = true;
                let Ok(view) = std::env::var("VOXEL_SHOT_VIEW") else { return };
                let v: Vec<f32> =
                    view.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                if v.len() != 5 {
                    return;
                }
                if let Ok((mut t, mut p)) = players.single_mut() {
                    t.translation = Vec3::new(v[0], v[1], v[2]);
                    p.yaw = v[3].to_radians();
                    p.pitch = v[4].to_radians();
                    p.flying = true;
                    p.velocity = Vec3::ZERO;
                }
            },
            move |time: Res<Time>,
                  mut commands: Commands,
                  mut fired: Local<bool>,
                  shot: Res<ShotState>,
                  channel: Option<Res<world_sync::MeshChannel>>| {
                if shot.0 {
                    commands.write_message(AppExit::Success);
                    return;
                }
                if *fired || time.elapsed_secs() < delay + 3.0 {
                    return;
                }
                if !channel.as_ref().is_none_or(|c| c.is_quiet()) {
                    return;
                }
                *fired = true;
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk("hud_check.png"))
                    .observe(|_: On<ScreenshotCaptured>, mut shot: ResMut<ShotState>| {
                        shot.0 = true;
                    });
            },
        )
            .chain(),
    );
}
