//! `voxel_client` entry point: CLI args + app assembly.
//!
//! `--smoke-test` runs the deterministic diorama/screenshot harness,
//! `--smoke-test-lod` the LOD-ring distance-horizon harness; otherwise the
//! interactive viewer starts (terrain + player arrive in Phase 4).

mod ambient_fx;
mod atmosphere;
mod debris;
mod hud;
mod lighting;
mod lod_manager;
mod material;
mod player;
mod profiler;
mod sky;
mod smoke_test;
mod terrain_material;
mod textures;
mod vegetation;
mod vegetation_manager;
mod water;
mod weather;
mod world_sync;

use bevy::prelude::*;
use voxel_core::terrain::{TerrainConfig, TerrainGenerator};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    let smoke_lod = args.iter().any(|a| a == "--smoke-test-lod");
    let smoke_edit = args.iter().any(|a| a == "--smoke-test-edit");
    let perf_test = args.iter().any(|a| a == "--perf-test");
    let seed = arg_val(&args, "--seed").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    // Interactive time controls for instant dawn/noon/sunset/midnight testing.
    let cli_time = arg_val(&args, "--time").and_then(|s| s.parse::<f32>().ok());
    let cli_day_length = arg_val(&args, "--day-length").and_then(|s| s.parse::<f32>().ok());
    let cli_cloud_quality =
        arg_val(&args, "--cloud-quality").and_then(sky::CloudQuality::parse);
    let cli_lod_quality =
        arg_val(&args, "--lod-quality").and_then(lod_manager::LodQuality::parse);
    let cli_stream_quality =
        arg_val(&args, "--stream-quality").and_then(world_sync::StreamQuality::parse);
    let cli_lighting_quality =
        arg_val(&args, "--lighting-quality").and_then(lighting::LightingQuality::parse);
    let cli_water_quality =
        arg_val(&args, "--water-quality").and_then(water::WaterQuality::parse);
    let cli_weather = arg_val(&args, "--weather").and_then(weather::WeatherKind::parse);
    let cli_weather_quality =
        arg_val(&args, "--weather-quality").and_then(weather::WeatherQuality::parse);
    let cli_veg_quality =
        arg_val(&args, "--veg-quality").and_then(voxel_core::vegetation::VegQuality::parse);
    let cli_terrain_quality =
        arg_val(&args, "--terrain-quality").and_then(terrain_material::TerrainDetailQuality::parse);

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
    } else if smoke_edit {
        smoke_test::build_edit(&mut app, seed);
    } else {
        build_interactive(
            &mut app,
            seed,
            cli_time,
            cli_day_length,
            cli_cloud_quality,
            cli_lod_quality,
            cli_stream_quality,
            cli_lighting_quality,
            cli_water_quality,
            cli_weather,
            cli_weather_quality,
            cli_veg_quality,
            cli_terrain_quality,
            perf_test,
        );
    }
    // The smoke gates honor `--lighting-quality` too, so the Low (no shadow
    // maps/bloom) and High (4 cascades) paths are verifiable headlessly.
    if (smoke || smoke_lod) && cli_lighting_quality.is_some() {
        let q = cli_lighting_quality.unwrap();
        app.world_mut().resource_mut::<lighting::LightingConfig>().quality = q;
    }
    if smoke_lod && cli_terrain_quality.is_some() {
        let q = cli_terrain_quality.unwrap();
        app.world_mut().resource_mut::<terrain_material::TerrainDetailConfig>().quality = q;
    }
    app.run();
}

/// Value following a `--flag <value>` pair in the argument list.
fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

/// Interactive mode: procedural terrain streamed around the player, the
/// concentric Lod1–Lod3 rings beyond it, the dynamic sky + cloud layer, plus
/// the first-person controller.
fn build_interactive(
    app: &mut App,
    seed: u32,
    cli_time: Option<f32>,
    cli_day_length: Option<f32>,
    cli_cloud_quality: Option<sky::CloudQuality>,
    cli_lod_quality: Option<lod_manager::LodQuality>,
    cli_stream_quality: Option<world_sync::StreamQuality>,
    cli_lighting_quality: Option<lighting::LightingQuality>,
    cli_water_quality: Option<water::WaterQuality>,
    cli_weather: Option<weather::WeatherKind>,
    cli_weather_quality: Option<weather::WeatherQuality>,
    cli_veg_quality: Option<voxel_core::vegetation::VegQuality>,
    cli_terrain_quality: Option<terrain_material::TerrainDetailQuality>,
    perf_test: bool,
) {
    let config = TerrainConfig { seed, ..default() };
    let generator = std::sync::Arc::new(TerrainGenerator::new(config.clone()));
    let lod = match cli_lod_quality {
        Some(q) => lod_manager::LodConfig::from_quality(q),
        None => lod_manager::LodConfig::default(),
    };
    world_sync::build(
        app,
        voxel_core::world::VoxelWorld::new(),
        Some(generator.clone()),
        lod.lod0_radius,
    );
    // `--stream-quality low|medium|high` — the settings-screen seam, CLI form.
    if let Some(q) = cli_stream_quality {
        app.world_mut().resource_mut::<world_sync::StreamConfig>().quality = q;
    }
    // `--lighting-quality low|medium|high` — shadows/bloom/specular seam.
    if let Some(q) = cli_lighting_quality {
        app.world_mut().resource_mut::<lighting::LightingConfig>().quality = q;
    }
    // `--terrain-quality low|medium|high` — POM / 0.5m near subdivision seam.
    if let Some(q) = cli_terrain_quality {
        app.world_mut().resource_mut::<terrain_material::TerrainDetailConfig>().quality = q;
    }
    if std::env::var("VOXEL_NO_LOD").is_err() {
        lod_manager::build(app, lod.clone(), generator.clone());
    }
    // Micro-voxel vegetation on its own dedicated LOD disks; `--veg-quality
    // low|medium|high` is the settings-screen seam, CLI form.
    if std::env::var("VOXEL_NO_VEG").is_err() {
        let veg = match cli_veg_quality {
            Some(q) => voxel_core::vegetation::VegLodConfig::from_quality(q),
            None => voxel_core::vegetation::VegLodConfig::default(),
        };
        let world = app.world().resource::<world_sync::SharedWorld>().0.clone();
        vegetation_manager::build(app, veg, generator.clone(), world);
    }
    sky::build(app);
    // `--cloud-quality low|medium|high` — the settings-screen seam, CLI form.
    if let Some(q) = cli_cloud_quality {
        app.world_mut().resource_mut::<sky::CloudConfig>().quality = q;
    }
    // Water material + underwater camera state; `--water-quality` is the
    // settings-screen seam, CLI form.
    water::build(app, config.sea_level as f32);
    if let Some(q) = cli_water_quality {
        app.world_mut().resource_mut::<water::WaterConfig>().quality = q;
    }
    // GPU precipitation (rain/snow streaks + ground splashes + roof
    // occlusion). Interactive default: auto-cycling weather starting clear.
    weather::build_visuals(app, config.snow_line_y as f32, config.sea_level as f32);
    if let Some(q) = cli_weather_quality {
        app.world_mut().resource_mut::<weather::WeatherConfig>().quality = q;
    }
    {
        let mut w = app.world_mut().resource_mut::<weather::WeatherState>();
        match cli_weather {
            // `--weather <kind>` pins the sky (no auto-cycle) for testing and
            // `VOXEL_SHOT` verification shots.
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
        profiler::build_perf_test(app, config.sea_level as f32);
    }
    add_shot_hook(app);

    // CLI time overrides (`--time 0.26`, `--day-length 60`). Under
    // `VOXEL_SHOT` a `--time` also freezes the clock so verification shots
    // are deterministic.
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

    app.add_systems(Startup, move |mut commands: Commands| {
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

/// Headless screenshot hook for debugging shared views:
/// `VOXEL_SHOT=1` captures the window once terrain/LOD/vegetation streaming
/// has converged after the teleport (30 quiet frames, 40 s ceiling) and exits;
/// `VOXEL_SHOT_VIEW="x,y,z,yaw_deg,pitch_deg"` teleports the player there (flying),
/// and optional `VOXEL_SHOT_DELAY=secs` waits before teleporting (so LOD rings
/// first converge around spawn, exercising ring-shift transitions).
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
                  mut stable: Local<u32>,
                  shot: Res<ShotState>,
                  stream: Option<Res<world_sync::TerrainStream>>,
                  lod: Option<Res<lod_manager::LodWorldManager>>,
                  veg: Option<Res<vegetation_manager::VegLodManager>>| {
                // Convergence gate (mirrors `capture_lod_when_ready`): wait
                // until terrain streaming, the LOD rings, AND the vegetation
                // disks are all quiet for 30 straight frames — a fixed timer
                // used to capture half-streamed scenes (coarse Lod1/2 ground
                // and mid-pop vegetation) after a teleport. The 40 s ceiling
                // guarantees the shot always fires.
                if shot.0 {
                    commands.write_message(AppExit::Success);
                    return;
                }
                if *fired || time.elapsed_secs() < delay + 2.0 {
                    return;
                }
                let quiet = stream.as_ref().is_none_or(|s| s.is_quiet())
                    && lod.as_ref().is_none_or(|l| l.is_quiet())
                    && veg.as_ref().is_none_or(|v| v.is_quiet());
                *stable = if quiet { *stable + 1 } else { 0 };
                if *stable < 30 && time.elapsed_secs() < delay + 40.0 {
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
