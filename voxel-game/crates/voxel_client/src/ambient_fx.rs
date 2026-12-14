//! Unified GPU ambient environmental FX:
//! - Floating dust motes / sunlit specks by day & subtle fireflies at night
//! - Slow-tumbling fallen leaves detaching from nearby tree canopies
//! - Occasional random rain drips from wet tree canopy edges
//! - Rising underwater bubbles & slanted volumetric underwater light beams
//! - Distant soaring bird silhouettes circling high over valleys & lakes
//! - Warm glowing embers rising from placed Lantern / Glowstone blocks
//!
//! All animation runs on the GPU in `assets/shaders/ambient_fx.wesl` across
//! two draw calls (`AmbientCameraFx` static mesh + `AmbientWorldFx` rebuilt
//! only when nearby trees/emitters change). Particle density respects
//! `WeatherConfig::quality` (Low / Medium / High) live without mesh rebuilds.

use bevy::{
    camera::visibility::NoFrustumCulling,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use voxel_core::blocks;
use voxel_core::types::CHUNK_SIZE;

use crate::atmosphere::AtmosphereState;
use crate::vegetation_manager::VegManager;
use crate::water::{UnderwaterState, WaterConfig};
use crate::weather::{WeatherConfig, WeatherQuality, WeatherState};
use crate::world_sync::{SharedWorld, StreamingCenter};

pub const AMBIENT_FX_SHADER: &str = "shaders/ambient_fx.wesl";

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct AmbientFxMaterial {
    /// xyz = camera world pos, w = elapsed seconds.
    #[uniform(0)]
    pub cam_time: Vec4,
    /// xyz = sun/moon light color, w = day_factor (`0..1`).
    #[uniform(0)]
    pub sun_day: Vec4,
    /// xy = wind dir XZ, z = wind strength, w = wetness.
    #[uniform(0)]
    pub wind_wet: Vec4,
    /// x = sea_level, y = eyes_submerged (0/1), z = rain_intensity, w = quality fraction.
    #[uniform(0)]
    pub env: Vec4,
    /// xyz = sun/moon dir, w = storm dimming.
    #[uniform(0)]
    pub sun_dir: Vec4,
}

impl Material for AmbientFxMaterial {
    fn vertex_shader() -> ShaderRef {
        AMBIENT_FX_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        AMBIENT_FX_SHADER.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

#[derive(Resource)]
struct AmbientFxAssets {
    material: Handle<AmbientFxMaterial>,
}

#[derive(Component)]
struct AmbientCameraFx;

#[derive(Component)]
struct AmbientWorldFx;

/// Installs the GPU ambient FX plugin and systems (interactive mode only).
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<AmbientFxMaterial>::default())
        .add_systems(Startup, spawn_ambient_fx)
        .add_systems(Update, (sync_ambient_uniforms, refresh_world_fx));
}

/// Tiny deterministic xorshift for particle seed generation.
struct SeedRng(u32);

impl SeedRng {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x as f32) / (u32::MAX as f32)
    }
}

fn push_particle_quad(
    positions: &mut Vec<[f32; 3]>,
    corners: &mut Vec<[f32; 2]>,
    infos: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u32>,
    seed_pos: [f32; 3],
    kind: f32,
    phase: f32,
    size: f32,
    rank: f32,
) {
    let base = positions.len() as u32;
    let quad_corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    for c in quad_corners {
        positions.push(seed_pos);
        corners.push(c);
        infos.push([kind, phase, size, rank]);
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn build_mesh(
    positions: Vec<[f32; 3]>,
    corners: Vec<[f32; 2]>,
    infos: Vec<[f32; 4]>,
    indices: Vec<u32>,
) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, corners);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, infos);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn build_camera_fx_mesh() -> Mesh {
    let mut rng = SeedRng(0xA1B2_C3D4);
    let mut positions = Vec::new();
    let mut corners = Vec::new();
    let mut infos = Vec::new();
    let mut indices = Vec::new();

    // Kind 0: Floating dust motes / subtle sunlit specks & dusk fireflies (220)
    for i in 0..220 {
        let seed = [rng.next_f32(), rng.next_f32(), rng.next_f32()];
        let phase = rng.next_f32();
        let size = 0.032 + rng.next_f32() * 0.036;
        push_particle_quad(
            &mut positions,
            &mut corners,
            &mut infos,
            &mut indices,
            seed,
            0.0,
            phase,
            size,
            i as f32 / 220.0,
        );
    }

    // Kind 3: Underwater rising bubbles (120)
    for i in 0..120 {
        let seed = [rng.next_f32(), rng.next_f32(), rng.next_f32()];
        let phase = rng.next_f32();
        let size = 0.038 + rng.next_f32() * 0.055;
        push_particle_quad(
            &mut positions,
            &mut corners,
            &mut infos,
            &mut indices,
            seed,
            3.0,
            phase,
            size,
            i as f32 / 120.0,
        );
    }

    // Kind 4: Underwater volumetric light beams (24 slanted shafts)
    for i in 0..24 {
        let seed = [rng.next_f32(), 0.0, rng.next_f32()];
        let phase = rng.next_f32();
        let size = 0.65 + rng.next_f32() * 0.75;
        push_particle_quad(
            &mut positions,
            &mut corners,
            &mut infos,
            &mut indices,
            seed,
            4.0,
            phase,
            size,
            i as f32 / 24.0,
        );
    }

    // Kind 5: Distant soaring birds circling high over valleys/lakes (18)
    for i in 0..18 {
        let phase = rng.next_f32();
        let size = 0.65 + rng.next_f32() * 0.45;
        push_particle_quad(
            &mut positions,
            &mut corners,
            &mut infos,
            &mut indices,
            [0.0, 0.0, 0.0],
            5.0,
            phase,
            size,
            i as f32 / 18.0,
        );
    }

    build_mesh(positions, corners, infos, indices)
}

fn spawn_ambient_fx(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<AmbientFxMaterial>>,
) {
    let material = materials.add(AmbientFxMaterial {
        cam_time: Vec4::ZERO,
        sun_day: Vec4::ONE,
        wind_wet: Vec4::new(1.0, 0.0, 0.15, 0.0),
        env: Vec4::new(0.0, 0.0, 0.0, 0.75),
        sun_dir: Vec4::Y,
    });
    let cam_mesh = meshes.add(build_camera_fx_mesh());
    commands.spawn((
        Mesh3d(cam_mesh),
        MeshMaterial3d(material.clone()),
        Transform::IDENTITY,
        NoFrustumCulling,
        AmbientCameraFx,
    ));

    commands.spawn((
        MeshMaterial3d(material.clone()),
        Transform::IDENTITY,
        Visibility::Hidden,
        NoFrustumCulling,
        AmbientWorldFx,
    ));

    commands.insert_resource(AmbientFxAssets { material });
}

fn sync_ambient_uniforms(
    time: Res<Time>,
    atmo: Res<AtmosphereState>,
    weather: Option<Res<WeatherState>>,
    weather_cfg: Option<Res<WeatherConfig>>,
    underwater: Option<Res<UnderwaterState>>,
    water_cfg: Option<Res<WaterConfig>>,
    cams: Query<&GlobalTransform, With<Camera3d>>,
    assets: Option<Res<AmbientFxAssets>>,
    mut materials: ResMut<Assets<AmbientFxMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::AmbientFx);
    let Some(assets) = assets else { return };
    let Some(mut mat) = materials.get_mut(&assets.material) else { return };
    let cam_pos = cams.iter().next().map_or(Vec3::ZERO, |t| t.translation());
    let t = time.elapsed_secs() % 100_000.0;
    let day = ((atmo.sun_elevation + 0.05) / 0.20).clamp(0.0, 1.0);
    let (wind_dir, wind_s, wetness, rain, sun_dim) = match weather.as_deref() {
        Some(w) => (w.wind_dir, w.wind_strength, w.wetness, w.rain_intensity, w.sun_dimming),
        None => (Vec2::new(1.0, 0.35).normalize(), 0.15, 0.0, 0.0, 1.0),
    };
    let q_frac = match weather_cfg.as_deref().map(|c| c.quality) {
        Some(WeatherQuality::Low) => 0.35,
        Some(WeatherQuality::High) => 1.0,
        _ => 0.72,
    };
    let sea_y = water_cfg.as_deref().map_or(0.0, |c| c.sea_level);
    let submerged = if underwater.as_deref().is_some_and(|u| u.eyes_submerged) {
        1.0
    } else {
        0.0
    };
    let track = if day >= 0.5 { atmo.sun_dir } else { atmo.moon_dir };

    mat.cam_time = Vec4::new(cam_pos.x, cam_pos.y, cam_pos.z, t);
    mat.sun_day = Vec4::new(
        atmo.sun_light_color.red,
        atmo.sun_light_color.green,
        atmo.sun_light_color.blue,
        day,
    );
    mat.wind_wet = Vec4::new(wind_dir.x, wind_dir.y, wind_s, wetness);
    mat.env = Vec4::new(sea_y, submerged, rain, q_frac);
    mat.sun_dir = Vec4::new(track.x, track.y, track.z, sun_dim);
}

/// Periodically refreshes the world-anchored tree-canopy drips/leaves and
/// nearby Lantern/Glowstone embers (runs at most twice per second and only
/// rebuilds when the anchor set actually changes).
fn refresh_world_fx(
    time: Res<Time>,
    center: Option<Res<StreamingCenter>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    veg: Option<Res<VegManager>>,
    world: Option<Res<SharedWorld>>,
    mut commands: Commands,
    mut fx_q: Query<(Entity, &mut Visibility), With<AmbientWorldFx>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut timer: Local<f32>,
    mut last_sig: Local<(IVec3, usize, usize)>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::AmbientFx);
    *timer -= time.delta_secs();
    if *timer > 0.0 {
        return;
    }
    *timer = 0.6;

    let Some(center) = center else { return };
    let Ok((fx_entity, mut fx_vis)) = fx_q.single_mut() else { return };

    let cam_pos = cameras.single().map(|c| c.translation()).unwrap_or(Vec3::ZERO);
    let trees = veg.as_deref().map_or_else(Vec::new, |v| v.nearby_trees(cam_pos, 48.0));

    // Scan nearby player-modified chunks (radius 1 around center) for Lantern/Glowstone
    // emitters. Unmodified procedural terrain never generates emitters, so skipping them
    // avoids scanning >1M cells on the main thread every 0.6s.
    let mut emitters: Vec<Vec3> = Vec::new();
    if let Some(world) = world {
        if let Ok(w) = world.0.try_read() {
            let cs = CHUNK_SIZE as i32;
            for coord in w.chunk_coords() {
                if (coord.x - center.0.x).abs() > 1 || (coord.z - center.0.z).abs() > 1 {
                    continue;
                }
                let Some(chunk) = w.chunk(coord).filter(|c| c.modified) else { continue };
                let ox = coord.x * cs;
                let oy = coord.y * cs;
                let oz = coord.z * cs;
                for lz in 0..CHUNK_SIZE {
                    for ly in 0..CHUNK_SIZE {
                        for lx in 0..CHUNK_SIZE {
                            let id = chunk.get(IVec3::new(lx as i32, ly as i32, lz as i32)).block_id;
                            if id == blocks::LANTERN || id == blocks::GLOWSTONE {
                                emitters.push(Vec3::new(
                                    (ox + lx as i32) as f32 + 0.5,
                                    (oy + ly as i32) as f32 + 1.02,
                                    (oz + lz as i32) as f32 + 0.5,
                                ));
                                if emitters.len() >= 48 {
                                    break;
                                }
                            }
                        }
                        if emitters.len() >= 48 {
                            break;
                        }
                    }
                    if emitters.len() >= 48 {
                        break;
                    }
                }
            }
        }
    }

    let sig = (center.0, trees.len(), emitters.len());
    if *last_sig == sig {
        return;
    }
    *last_sig = sig;

    let mut rng = SeedRng(0x51C3_9A77 ^ (center.0.x as u32).wrapping_mul(374761393));
    let mut positions = Vec::new();
    let mut corners = Vec::new();
    let mut infos = Vec::new();
    let mut indices = Vec::new();

    // Per nearby tree: 2 slow-tumbling fallen leaves (kind 1) + 4 canopy-edge rain drips (kind 2)
    for (ti, tree) in trees.iter().take(64).enumerate() {
        let canopy_y = tree.y_min + (tree.y_max - tree.y_min) * 0.72;
        let canopy_r = (tree.radius * 4.2).clamp(1.6, 3.8);
        let rank_base = (ti as f32) / (trees.len().min(64).max(1) as f32);

        for l in 0..2 {
            let ang = rng.next_f32() * std::f32::consts::TAU;
            let rad = canopy_r * (0.4 + rng.next_f32() * 0.65);
            let pos = [tree.x + ang.cos() * rad, canopy_y + rng.next_f32() * 1.5, tree.z + ang.sin() * rad];
            push_particle_quad(
                &mut positions,
                &mut corners,
                &mut infos,
                &mut indices,
                pos,
                1.0,
                rng.next_f32(),
                0.08 + rng.next_f32() * 0.05,
                (rank_base + l as f32 * 0.35).fract(),
            );
        }

        for d in 0..4 {
            let ang = rng.next_f32() * std::f32::consts::TAU;
            let rad = canopy_r * (0.75 + rng.next_f32() * 0.35);
            let pos = [tree.x + ang.cos() * rad, canopy_y - 0.3 + rng.next_f32() * 0.8, tree.z + ang.sin() * rad];
            push_particle_quad(
                &mut positions,
                &mut corners,
                &mut infos,
                &mut indices,
                pos,
                2.0,
                rng.next_f32(),
                0.045 + rng.next_f32() * 0.02,
                (rank_base + d as f32 * 0.25).fract(),
            );
        }
    }

    // Per nearby Lantern / Glowstone: 5 rising warm glowing embers (kind 6)
    for epos in &emitters {
        for k in 0..5 {
            let pos = [
                epos.x + (rng.next_f32() - 0.5) * 0.55,
                epos.y,
                epos.z + (rng.next_f32() - 0.5) * 0.55,
            ];
            push_particle_quad(
                &mut positions,
                &mut corners,
                &mut infos,
                &mut indices,
                pos,
                6.0,
                rng.next_f32(),
                0.032 + rng.next_f32() * 0.022,
                k as f32 / 5.0,
            );
        }
    }

    if positions.is_empty() {
        *fx_vis = Visibility::Hidden;
        commands.entity(fx_entity).remove::<Mesh3d>();
    } else {
        *fx_vis = Visibility::Inherited;
        commands
            .entity(fx_entity)
            .insert(Mesh3d(meshes.add(build_mesh(positions, corners, infos, indices))));
    }
}
