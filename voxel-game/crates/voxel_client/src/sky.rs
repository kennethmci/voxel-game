//! Procedural sky dome + raymarched cloud layer, driven by `AtmosphereState`.
//!
//! Two oversized meshes, one draw call each, zero per-frame CPU meshing:
//!
//! * **Sky dome** (`assets/shaders/sky_dome.wesl`): inverted sphere of radius
//!   [`SKY_RADIUS`] re-centered on the camera every frame (never rotated), so
//!   the player can never fly out of it. The vertex shader forces `clip.z = 0`
//!   (reverse-Z far) with `depth_write = false` and `GreaterEqual` compare, so
//!   it always draws strictly behind world geometry without clipping.
//! * **Cloud slab** (`assets/shaders/clouds.wesl`): a huge horizontal quad at
//!   [`CloudConfig::quad_y`] (camera-XZ-snapped to a 16-unit grid to avoid
//!   shimmer) whose fragments raymarch a uniform-driven (see [`CloudQuality`])
//!   volumetric-lite slab `[base_y, top_y]` through the shared tileable cloud
//!   noise texture, with cheap self-shadowing + Henyey-Greenstein forward
//!   scattering. The slab sits above the tallest terrain (`max_height = 220`)
//!   and above the LOD smoke camera, and fades into the material fog band so
//!   it dissolves seamlessly at the horizon.
//!
//! This module also owns `ClearColor` (kept equal to the horizon color) and
//! pushes the cloud-shadow projection uniforms into `VoxelLightMaterial`.

use bevy::prelude::*;
use bevy::reflect::TypePath;
use bevy::render::render_resource::{
    AsBindGroup, CompareFunction, Face, RenderPipelineDescriptor, SpecializedMeshPipelineError,
};
use bevy::shader::ShaderRef;

use crate::atmosphere::AtmosphereState;
use crate::material::VoxelLightMaterial;
use crate::world_sync::BlockAssets;

/// Sky dome radius: beyond the outer LOD ring (~1536) and inside the 4000-unit
/// far plane of every camera.
pub const SKY_RADIUS: f32 = 3000.0;

/// Sky dome / cloud slab tuning.
#[derive(Resource, Clone, Debug)]
pub struct CloudConfig {
    pub mode: CloudMode,
    /// Raymarch quality (the settings-screen seam: write these fields or swap
    /// a preset in, and the shader follows via uniforms — no recompile).
    pub quality: CloudQuality,
    /// Slab bottom / top altitude (world Y). Above `max_height = 220` AND
    /// above the elevated LOD-smoke camera (y = 260) so that gate never
    /// renders from inside the clouds.
    pub base_y: f32,
    pub top_y: f32,
    /// Carrier-quad altitude (mid-slab; the shader raymarches the slab itself).
    pub quad_y: f32,
    /// Carrier quad edge length (centered on the camera).
    pub extent: f32,
    /// Wind direction (unit XZ) — clouds drift this way.
    pub wind_dir: Vec2,
    /// Terrain cloud-shadow strength 0..1 (0 disables; 0 in the diorama).
    pub shadow_strength: f32,
}

impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            mode: CloudMode::VolumetricLite,
            quality: CloudQuality::Medium,
            base_y: 300.0,
            top_y: 340.0,
            quad_y: 320.0,
            extent: 4800.0,
            wind_dir: Vec2::new(1.0, 0.35).normalize(),
            shadow_strength: 0.55,
        }
    }
}

/// Cloud raymarch quality presets. Each march step costs 4 noise samples and
/// each self-shadow step 4 more, so the presets trade samples-per-pixel
/// against softness: HIGH is the original 10-step look (up to ~120 samples),
/// MEDIUM (default) halves the cost, LOW drops self-shadowing entirely for
/// weak GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudQuality {
    /// 4 march steps, no self-shadow.
    Low,
    /// 6 march steps, 1-step self-shadow.
    Medium,
    /// 10 march steps, 2-step self-shadow (original look).
    High,
}

impl CloudQuality {
    /// Pack into the `quality` uniform vec4 (x march, y shadow steps, z reach).
    fn uniform(self) -> Vec4 {
        Vec4::new(self.march_steps() as f32, self.shadow_steps() as f32, self.shadow_reach(), 0.0)
    }

    /// March samples along the view ray through the slab.
    pub fn march_steps(self) -> u32 {
        match self {
            Self::Low => 4,
            Self::Medium => 6,
            Self::High => 10,
        }
    }

    /// Density samples toward the sun per lit step (0 = no self-shadow).
    pub fn shadow_steps(self) -> u32 {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
        }
    }

    /// Self-shadow sample spacing, in march-step lengths.
    pub fn shadow_reach(self) -> f32 {
        2.0
    }

    /// Parse the `--cloud-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Cloud shading mode (plan §Step 3): the default raymarched slab, or a
/// single-sample flat slice for weak GPUs / debugging (selectable at runtime
/// via `CloudConfig::mode`, hence not constructed in the default path).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudMode {
    VolumetricLite,
    Flat,
}

#[derive(Component)]
struct SkyDome;
#[derive(Component)]
struct CloudLayer;

/// Uniforms for `sky_dome.wesl`. All fields share binding 0 and every field is
/// 16-byte aligned (vec4), so the WGSL struct mirrors them one-to-one.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct SkyMaterial {
    #[uniform(0)]
    pub zenith_color: LinearRgba,
    #[uniform(0)]
    pub horizon_color: LinearRgba,
    #[uniform(0)]
    pub sun_disc_color: LinearRgba,
    #[uniform(0)]
    pub fog_color: LinearRgba,
    /// xyz = unit sun direction, w = sun elevation (`sin`).
    #[uniform(0)]
    pub sun_dir: Vec4,
    /// xyz = unit moon direction, w = moon fullness 0..1 (phase shading).
    #[uniform(0)]
    pub moon: Vec4,
    /// x = star visibility, y = elapsed seconds (twinkle), z = moon amount.
    #[uniform(0)]
    pub params: Vec4,
}

/// Uniforms for `clouds.wesl` (same single-binding rule as [`SkyMaterial`]).
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct CloudMaterial {
    #[uniform(0)]
    pub cloud_lit_color: LinearRgba,
    #[uniform(0)]
    pub cloud_shadow_color: LinearRgba,
    #[uniform(0)]
    pub fog_color: LinearRgba,
    /// xyz = unit sun direction, w = sun presence 0..1.
    #[uniform(0)]
    pub sun_dir: Vec4,
    /// xyz = unit moon direction, w = moon presence 0..1.
    #[uniform(0)]
    pub moon_dir: Vec4,
    /// xy = world-space wind offset, z = coverage 0..1, w = ambient amount.
    #[uniform(0)]
    pub wind: Vec4,
    /// x = slab base y, y = slab top y, z = fog start, w = fog end.
    #[uniform(0)]
    pub slab: Vec4,
    /// x = elapsed seconds, y = mode (0 raymarch, 1 flat), z = horizon fade distance.
    #[uniform(0)]
    pub params: Vec4,
    /// x = march steps, y = self-shadow steps, z = shadow reach (step lengths).
    /// Mirrors [`CloudQuality`]; the settings screen writes that, this ships it.
    #[uniform(0)]
    pub quality: Vec4,
    /// Shared tileable cloud noise (same texture the block material samples
    /// for cloud shadows on the terrain).
    #[texture(1)]
    #[sampler(2)]
    pub noise: Handle<Image>,
}

impl Material for SkyMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/sky_dome.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/sky_dome.wesl".into()
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
    fn specialize(
        _pipeline: &bevy::pbr::MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Camera sits inside the sphere: render the back faces only.
        descriptor.primitive.cull_mode = Some(Face::Front);
        // Reverse-Z: the vertex shader emits clip.z = 0 (far plane); GreaterEqual
        // against the cleared depth buffer draws the dome strictly behind all
        // geometry, and no depth write keeps it from occluding anything.
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(CompareFunction::GreaterEqual);
        }
        Ok(())
    }
}

impl Material for CloudMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/clouds.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/clouds.wesl".into()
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
        _pipeline: &bevy::pbr::MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Visible from below the slab AND from mountain peaks above it.
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Installs the sky/cloud pipeline. Call after `world_sync::build` (needs
/// `BlockAssets` for the shared cloud noise texture).
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .add_plugins(MaterialPlugin::<CloudMaterial>::default())
        .init_resource::<CloudConfig>()
        .init_resource::<ClearColor>()
        .add_systems(Startup, spawn_sky.after(crate::world_sync::setup_block_assets))
        .add_systems(
            Update,
            (follow_camera, sync_sky_uniforms, sync_cloud_uniforms, sync_clear_color)
                .chain()
                .after(crate::atmosphere::evaluate_atmosphere),
        );
}

#[derive(Resource)]
struct SkyHandles {
    sky: Handle<SkyMaterial>,
    clouds: Handle<CloudMaterial>,
}

fn spawn_sky(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SkyMaterial>>,
    mut cloud_mats: ResMut<Assets<CloudMaterial>>,
    assets: Res<BlockAssets>,
    config: Res<CloudConfig>,
) {
    let sky = materials.add(SkyMaterial {
        zenith_color: LinearRgba::BLACK,
        horizon_color: LinearRgba::BLACK,
        sun_disc_color: LinearRgba::BLACK,
        fog_color: LinearRgba::BLACK,
        sun_dir: Vec4::Y,
        moon: Vec4::Y,
        params: Vec4::ZERO,
    });
    commands.spawn((
        Mesh3d(meshes.add(bevy::shape::Sphere::new(SKY_RADIUS).mesh().build())),
        MeshMaterial3d(sky.clone()),
        SkyDome,
        Transform::default(),
    ));

    let clouds = cloud_mats.add(CloudMaterial {
        cloud_lit_color: LinearRgba::WHITE,
        cloud_shadow_color: LinearRgba::BLACK,
        fog_color: LinearRgba::BLACK,
        sun_dir: Vec4::Y,
        moon_dir: Vec4::Y,
        wind: Vec4::ZERO,
        slab: Vec4::new(config.base_y, config.top_y, 1e9, 1e9 + 1.0),
        params: Vec4::ZERO,
        quality: config.quality.uniform(),
        noise: assets.cloud_noise.clone(),
    });
    commands.spawn((
        Mesh3d(meshes.add(Mesh::from(bevy::shape::Rectangle::new(config.extent, config.extent)))),
        MeshMaterial3d(clouds.clone()),
        CloudLayer,
        // Quad is authored in the XY plane; lay it flat with +Y as its normal.
        Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
    ));

    commands.insert_resource(SkyHandles { sky, clouds });
}

/// Keep the dome centered on the camera and the cloud quad under it (snapped to
/// a 16-unit grid so noise sampling never shimmers with sub-cell motion).
fn follow_camera(
    cams: Query<&GlobalTransform, With<Camera3d>>,
    config: Res<CloudConfig>,
    mut domes: Query<&mut Transform, (With<SkyDome>, Without<CloudLayer>)>,
    mut layers: Query<&mut Transform, (With<CloudLayer>, Without<SkyDome>)>,
) {
    let Ok(cam) = cams.single() else { return };
    let pos = cam.translation();
    for mut t in &mut domes {
        t.translation = pos;
    }
    let snap = |v: f32| (v / 16.0).round() * 16.0;
    for mut t in &mut layers {
        t.translation = Vec3::new(snap(pos.x), config.quad_y, snap(pos.z));
    }
}

/// Pack a direction + scalar payload into the vec4 uniform slots (keeps the
/// 16-byte alignment the WGSL structs require).
fn dir4(v: Vec3, w: f32) -> Vec4 {
    Vec4::new(v.x, v.y, v.z, w)
}

fn sync_sky_uniforms(
    state: Res<AtmosphereState>,
    lighting: Option<Res<crate::lighting::LightingConfig>>,
    time: Res<Time>,
    handles: Res<SkyHandles>,
    mut materials: ResMut<Assets<SkyMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Sky);
    let Some(mut mat) = materials.get_mut(&handles.sky) else { return };
    let moon_amount = state.star_visibility * (0.3 + 0.7 * state.moon_fullness);
    let god_ray_strength = lighting.as_deref().map_or(0.0, |l| l.quality.god_ray_strength());
    let want = SkyMaterial {
        zenith_color: state.zenith_color,
        horizon_color: state.horizon_color,
        sun_disc_color: state.sun_disc_color,
        fog_color: state.fog_color,
        sun_dir: dir4(state.sun_dir, state.sun_elevation),
        moon: dir4(state.moon_dir, state.moon_fullness),
        params: Vec4::new(
            state.star_visibility,
            time.elapsed_secs().min(100_000.0),
            moon_amount,
            god_ray_strength,
        ),
    };
    if *mat != want {
        *mat = want;
    }
}

fn sync_cloud_uniforms(
    state: Res<AtmosphereState>,
    config: Res<CloudConfig>,
    time: Res<Time>,
    handles: Res<SkyHandles>,
    assets: Res<BlockAssets>,
    mut cloud_mats: ResMut<Assets<CloudMaterial>>,
    mut block_mats: ResMut<Assets<VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Sky);
    let elapsed = time.elapsed_secs().min(100_000.0);
    let wind = config.wind_dir * state.cloud_speed * elapsed;
    let sun_amount = smoothstep(-0.05, 0.10, state.sun_elevation);
    let moon_amount = state.star_visibility * (0.3 + 0.7 * state.moon_fullness);
    let day_w = state.sun_elevation.clamp(0.0, 1.0);
    let ambient = 0.30 + 0.35 * day_w + 0.10 * state.star_visibility;

    // Fog band comes from the block material (lod_manager owns the distances);
    // weather's fog_density_mult pulls the cloud fade in proportionally.
    let (fog_start, fog_end) = block_mats
        .get(&assets.material)
        .map(|m| (m.fog_start, m.fog_end))
        .unwrap_or((600.0, 1200.0));
    let density = state.fog_density_mult.max(0.05);
    let mode = match config.mode {
        CloudMode::VolumetricLite => 0.0,
        CloudMode::Flat => 1.0,
    };

    if let Some(mut mat) = cloud_mats.get_mut(&handles.clouds) {
        let want = CloudMaterial {
            cloud_lit_color: state.cloud_lit_color,
            cloud_shadow_color: state.cloud_shadow_color,
            fog_color: state.fog_color,
            sun_dir: dir4(state.sun_dir, sun_amount),
            moon_dir: dir4(state.moon_dir, moon_amount),
            wind: Vec4::new(wind.x, wind.y, state.cloud_coverage, ambient),
            slab: Vec4::new(
                config.base_y,
                config.top_y,
                fog_start / density,
                fog_end / density,
            ),
            params: Vec4::new(elapsed, mode, fog_end / density * 2.2, 0.0),
            quality: config.quality.uniform(),
            noise: mat.noise.clone(),
        };
        if *mat != want {
            *mat = want;
        }
    }

    // Cloud shadows on the terrain (plan Step 3.2): same density field, offset
    // by the sun slant, modulating the skylight channel.
    if let Some(mut mat) = block_mats.get_mut(&assets.material) {
        let want_sun = dir4(state.sun_dir, config.shadow_strength * sun_amount);
        let want_wind = Vec4::new(wind.x, wind.y, state.cloud_coverage, 0.0);
        if mat.cloud_sun != want_sun || mat.cloud_wind != want_wind {
            mat.cloud_sun = want_sun;
            mat.cloud_wind = want_wind;
        }
    }
}

/// The atmosphere owns `ClearColor` (plan §Step 4): the clear color equals the
/// horizon color so any pixel the dome misses still matches the sky.
fn sync_clear_color(state: Res<AtmosphereState>, mut clear: ResMut<ClearColor>) {
    let want = Color::LinearRgba(state.horizon_color);
    if clear.0 != want {
        clear.0 = want;
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
