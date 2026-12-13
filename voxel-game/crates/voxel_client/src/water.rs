//! Animated water material + underwater camera state.
//!
//! [`WaterMaterial`] is the second custom voxel material (after
//! `material::VoxelLightMaterial`): it renders the mesher's *water pass*
//! meshes in Bevy's transparent pass (`AlphaMode::Blend`, double-sided) with
//! hand-written WESL (`assets/shaders/water.wesl`) — scrolling wave normals,
//! Schlick Fresnel sky/sun reflection, Beer-Lambert depth absorption
//! (shallow turquoise → deep navy, using the shadow prepass depth buffer for
//! water thickness), shoreline foam, and the same linear distance fog as the
//! block material so distant oceans merge into the horizon sky.
//!
//! Ownership follows the atmosphere split: colors come from `AtmosphereState`
//! (single source of truth), fog *distances* from `lod_manager` — the water
//! material just mirrors whatever the block material currently carries, so
//! the underwater override below can never fight a color owner.
//!
//! [`UnderwaterState`] is written each frame by `player.rs` (the only system
//! that knows where the camera is relative to fluid cells) and consumed here:
//! [`sync_underwater_fog`] overrides the block material's fog while the eyes
//! are submerged and restores it the instant the camera breaches the surface.

use bevy::{
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
};

use crate::atmosphere::AtmosphereState;
use crate::material::VoxelLightMaterial;
use crate::world_sync::BlockAssets;

/// Water shader asset path (relative to `crates/voxel_client/assets/`).
pub const WATER_SHADER: &str = "shaders/water.wesl";

/// Water rendering quality presets — the settings-screen seam. Every knob is
/// consumed as *data* (uniforms), so switching levels needs no recompile and
/// no pipeline rebuild. Medium is the shipped default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaterQuality {
    /// Flat-ish surface: 1 wave octave, no sun sparkle, no shoreline foam.
    Low,
    /// Two wave octaves, moderate sparkle and foam.
    Medium,
    /// Three wave octaves, full sparkle and foam.
    High,
}

impl WaterQuality {
    /// Wave octaves summed in the shader (`1..=3`).
    pub fn octaves(self) -> f32 {
        match self {
            Self::Low => 1.0,
            Self::Medium => 2.0,
            Self::High => 3.0,
        }
    }

    /// Wave normal-perturbation amplitude (0 = flat). Kept subtle for a calm
    /// lake surface so ripples stay gentle and SSR reflections remain readable.
    pub fn wave_amp(self) -> f32 {
        match self {
            Self::Low => 0.14,
            Self::Medium => 0.24,
            Self::High => 0.34,
        }
    }

    /// Screen-space reflection raymarch steps (`0` disables SSR).
    pub fn ssr_steps(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 24.0,
            Self::High => 48.0,
        }
    }

    /// Screen-space reflection blend strength (`0..1`).
    pub fn ssr_strength(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.85,
            Self::High => 1.0,
        }
    }

    /// Sun/moon glitter gain on the reflection vector (0 disables).
    pub fn sparkle(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.6,
            Self::High => 1.0,
        }
    }

    /// Shoreline foam gain (0 disables).
    pub fn foam(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.5,
            Self::High => 1.0,
        }
    }

    /// Parse the `--water-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Holds the water quality; inserted by [`build`], written by the CLI now and
/// the settings screen later.
#[derive(Resource, Clone, Debug)]
pub struct WaterConfig {
    pub quality: WaterQuality,
    /// Sea level in world Y (mirrors `TerrainConfig::sea_level`); the shader
    /// uses it for the underwater depth readout.
    pub sea_level: f32,
}

impl Default for WaterConfig {
    fn default() -> Self {
        Self { quality: WaterQuality::Medium, sea_level: 0.0 }
    }
}

/// Camera-relative fluid state, written by `player::apply_movement` every
/// frame and read by the water/atmosphere sync systems.
#[derive(Resource, Default, Debug)]
pub struct UnderwaterState {
    /// Any part of the player box sits in a fluid cell (swim physics).
    pub body_in_water: bool,
    /// The eye cell itself is fluid (underwater fog + tint).
    pub eyes_submerged: bool,
    /// Eye depth below `WaterConfig::sea_level` in world units (`0` above).
    pub depth: f32,
}

/// Marker for the single world-spanning flat water plane entity (replaces
/// per-chunk water meshes across Lod0–Lod3 for 1 draw call total).
#[derive(Component)]
pub struct WaterPlane;

/// Default half-extent (world units) of the flat water plane when no LOD
/// manager is present; otherwise synced to the outer LOD disk radius.
const DEFAULT_WATER_HALF_EXTENT: f32 = 2200.0;

/// Water material + texture handles created once at startup.
#[derive(Resource)]
pub struct WaterAssets {
    pub material: Handle<WaterMaterial>,
}

/// Animated water. All uniforms share binding 0 (the `AsBindGroup` derive
/// merges them into one buffer), so the WGSL struct's member names and order
/// must match these fields exactly.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct WaterMaterial {
    /// xyz = unit direction toward the lighting body (sun by day, moon at
    /// night — same body the block material tracks), w = its strength
    /// (`0` disables the sparkle term entirely).
    #[uniform(0)]
    pub sun_dir: Vec4,
    /// Direct-light tint (matches the block material's `sun_color`).
    #[uniform(0)]
    pub sun_color: LinearRgba,
    /// Reflection sky color for upward-facing reflection vectors.
    #[uniform(0)]
    pub sky_zenith: LinearRgba,
    /// Reflection sky color at the horizon (grazing reflection vectors).
    #[uniform(0)]
    pub sky_horizon: LinearRgba,
    /// Distant-water fog color — must match the block material / clear color.
    #[uniform(0)]
    pub fog_color: LinearRgba,
    /// rgb = shallow-water tint (sunlit turquoise), w unused.
    #[uniform(0)]
    pub shallow: Vec4,
    /// rgb = deep-water tint (light-starved navy), w unused.
    #[uniform(0)]
    pub deep: Vec4,
    /// x = time (s), y = wave amplitude, z = wave speed, w = rain intensity
    /// (weather hook, `0` today).
    #[uniform(0)]
    pub params0: Vec4,
    /// x = fog start, y = fog end (mirrors the block material), z = Beer-
    /// Lambert absorption coefficient (1/world unit), w = sea level (world Y).
    #[uniform(0)]
    pub params1: Vec4,
    /// x = underwater flag (`1` while the eyes are submerged), y = eye depth
    /// below the sea line, z = Fresnel bias, w = Fresnel scale.
    #[uniform(0)]
    pub params2: Vec4,
    /// x = sparkle gain, y = foam gain, zw = flow direction (unit XZ).
    #[uniform(0)]
    pub params3: Vec4,
    /// x = wave octaves, y = base wave scale (cycles/world unit), z = SSR step
    /// count (`0` disables), w = SSR blend strength.
    #[uniform(0)]
    pub params4: Vec4,
    /// Tileable flow noise (the shared cloud-noise texture) driving the wave
    /// normal gradients.
    #[texture(1)]
    #[sampler(2)]
    pub flow_noise: Handle<Image>,
}

impl Material for WaterMaterial {
    fn vertex_shader() -> bevy::shader::ShaderRef {
        WATER_SHADER.into()
    }

    fn fragment_shader() -> bevy::shader::ShaderRef {
        WATER_SHADER.into()
    }

    /// Transparent pass blending; Bevy's mesh pipeline also turns off depth
    /// writes for `Blend` materials, so water never occludes itself.
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    /// Water must NOT join the depth prepass: it is transparent (its depth
    /// would poison the Beer-Lambert thickness readback in `water.wesl`), and
    /// the default prepass vertex shader expects attribute locations the
    /// voxel vertex layout does not provide. Same for shadow casting.
    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    /// Copies the resolved opaque scene into `view_transmission_texture` before
    /// water renders so `water.wesl` can sample real screen-space reflections.
    fn reads_view_transmission_texture(&self) -> bool {
        true
    }

    /// Water meshes carry exactly the block material's five vertex attributes
    /// (the water pass reuses `to_bevy_mesh`), and the surface must be visible
    /// from below, so culling is disabled.
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
            crate::material::ATTRIBUTE_BLOCK.at_shader_location(3),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Installs the water material plugin, its assets, and the per-frame uniform
/// sync. Must run after `material::build` (the water fog mirrors the block
/// material) and before `player::build` writes [`UnderwaterState`].
pub fn build(app: &mut App, sea_level: f32) {
    app.add_plugins(MaterialPlugin::<WaterMaterial>::default())
        .insert_resource(WaterConfig {
            quality: WaterQuality::Medium,
            sea_level,
        })
        .init_resource::<UnderwaterState>()
        .add_systems(Startup, setup_water_assets.after(crate::world_sync::setup_block_assets))
        .add_systems(
            Update,
            (
                sync_underwater_fog,
                sync_water_material,
                sync_water_plane,
                underwater_overlay,
            )
                .chain()
                // Must run after `sync_voxel_material` so underwater fog
                // overrides stick and above-water colors/fog are final before
                // being mirrored onto the water material.
                .after(crate::atmosphere::sync_voxel_material),
        );
}

/// Creates the shared water material and spawns the single flat water plane.
/// The flow-noise texture is the same tileable cloud noise the block material
/// samples (no second texture).
fn setup_water_assets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    assets: Res<BlockAssets>,
    config: Res<WaterConfig>,
) {
    let material = materials.add(WaterMaterial {
        sun_dir: Vec4::Y,
        sun_color: LinearRgba::WHITE,
        sky_zenith: LinearRgba::new(0.2, 0.2, 0.25, 1.0),
        sky_horizon: LinearRgba::new(0.5, 0.55, 0.6, 1.0),
        fog_color: LinearRgba::WHITE,
        shallow: Vec4::new(0.16, 0.55, 0.55, 1.0),
        deep: Vec4::new(0.015, 0.09, 0.22, 1.0),
        params0: Vec4::new(0.0, 0.24, 0.032, 0.0),
        params1: Vec4::new(1e9, 1e9 + 1.0, 0.16, 0.0),
        params2: Vec4::new(0.0, 0.0, 0.02, 0.98),
        params3: Vec4::new(0.6, 0.5, 0.72, 0.31),
        params4: Vec4::new(2.0, 0.014, 24.0, 0.85),
        flow_noise: assets.cloud_noise.clone(),
    });
    let plane_mesh = meshes.add(build_flat_water_plane());
    let sea_y = config.sea_level + 1.0 - voxel_core::mesher::WATER_TOP_RECESS;
    commands.spawn((
        WaterPlane,
        Mesh3d(plane_mesh),
        MeshMaterial3d(material.clone()),
        Transform::from_xyz(0.0, sea_y, 0.0)
            .with_scale(Vec3::new(DEFAULT_WATER_HALF_EXTENT, 1.0, DEFAULT_WATER_HALF_EXTENT)),
        bevy::camera::visibility::NoFrustumCulling,
        bevy::light::NotShadowCaster,
    ));
    commands.insert_resource(WaterAssets { material });
}

/// Builds a single 2-triangle horizontal quad `[-1, 1]` on XZ carrying the
/// five vertex attributes expected by [`WaterMaterial::specialize`].
fn build_flat_water_plane() -> Mesh {
    let mut mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
        ],
    );
    // Full skylight (1.0), zero blocklight, neutral face shade & AO.
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![[1.0, 0.0, 1.0, 1.0]; 4],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    );
    mesh.insert_attribute(crate::material::ATTRIBUTE_BLOCK, vec![0.0f32; 4]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; 4]);
    mesh.insert_indices(bevy::mesh::Indices::U32(vec![0, 2, 1, 0, 3, 2]));
    mesh
}

/// Keeps the flat water plane centered on the active 3D camera's XZ and sized
/// to cover the outer LOD horizon disk.
fn sync_water_plane(
    config: Res<WaterConfig>,
    lod: Option<Res<crate::lod_manager::LodWorldManager>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut planes: Query<&mut Transform, With<WaterPlane>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Water);
    let Ok(mut plane) = planes.single_mut() else { return };
    let Ok(cam) = cameras.single() else { return };
    let pos = cam.translation();
    let sea_y = config.sea_level + 1.0 - voxel_core::mesher::WATER_TOP_RECESS;
    let half_extent = lod
        .as_deref()
        .map(|m| (m.config.lod3_radius as f32 + 2.0) * voxel_core::types::CHUNK_SIZE as f32)
        .unwrap_or(DEFAULT_WATER_HALF_EXTENT);
    plane.translation = Vec3::new(pos.x, sea_y, pos.z);
    plane.scale = Vec3::new(half_extent, 1.0, half_extent);
}

/// Base shallow/deep water body tints at full daylight; modulated by the
/// atmosphere's sun + sky illumination so oceans darken naturally at night.
const BASE_SHALLOW: [f32; 3] = [0.12, 0.44, 0.48];
const BASE_DEEP: [f32; 3] = [0.015, 0.08, 0.18];

/// Underwater fog override: while the eyes are in fluid, the block material's
/// fog collapses to a short blue-green murk (scaled by day/night light so
/// underwater at midnight stays dark); the frame the camera breaches the
/// surface, the LOD ring distances and the atmosphere's fog color are restored.
fn sync_underwater_fog(
    underwater: Res<UnderwaterState>,
    lod: Option<Res<crate::lod_manager::LodWorldManager>>,
    state: Res<AtmosphereState>,
    assets: Option<Res<BlockAssets>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
    mut was: Local<bool>,
) {
    let Some(assets) = assets else { return };
    let submerged = underwater.eyes_submerged;
    if !submerged && !*was {
        return;
    }
    *was = submerged;
    if submerged {
        let day_scale = (state.sun_light_color.red * 0.35
            + state.sun_light_color.green * 0.45
            + state.sun_light_color.blue * 0.20)
            .clamp(0.05, 1.0);
        let want_start = 2.0;
        let want_end = 36.0;
        let want_color = LinearRgba::new(
            0.012 * day_scale,
            0.10 * day_scale,
            0.15 * day_scale,
            1.0,
        );
        let needs_write = materials.get(&assets.material).is_some_and(|m| {
            m.fog_start != want_start || m.fog_end != want_end || m.fog_color != want_color
        });
        if needs_write {
            if let Some(mut mat) = materials.get_mut(&assets.material) {
                mat.fog_start = want_start;
                mat.fog_end = want_end;
                mat.fog_color = want_color;
            }
        }
    } else {
        // Restore exactly what the owners would have written this frame.
        if let Some(mut mat) = materials.get_mut(&assets.material) {
            if let Some(mgr) = lod {
                let (start, end) = crate::lod_manager::fog_band(&mgr.config);
                mat.fog_start = start;
                mat.fog_end = end;
            }
            mat.fog_color = state.fog_color;
        }
    }
}

/// Mirrors the atmosphere + quality + camera state into the water material
/// every frame (only writing fields that actually changed).
fn sync_water_material(
    time: Res<Time>,
    state: Res<AtmosphereState>,
    config: Res<WaterConfig>,
    underwater: Res<UnderwaterState>,
    assets: Option<Res<WaterAssets>>,
    block: Option<Res<BlockAssets>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Water);
    let (Some(assets), Some(block)) = (assets, block) else { return };
    let Some(mut mat) = materials.get_mut(&assets.material) else { return };
    let quality = config.quality;

    // Same lighting body the block material / shadow map track. At night,
    // boost the moon's specular reflection so a silver moonlight path shimmers
    // across lakes as the moon transits the sky.
    let day_w = smoothstep(-0.05, 0.10, state.sun_elevation);
    let track = if day_w >= 0.5 { state.sun_dir } else { state.moon_dir };
    let moon_vis = smoothstep(-0.02, 0.08, state.moon_dir.y);
    let strength = if day_w >= 0.5 {
        day_w
    } else {
        0.78 * state.star_visibility * moon_vis * (0.45 + 0.55 * state.moon_fullness)
    };
    let want_sun_dir = Vec4::new(track.x, track.y, track.z, strength);
    let want_sun_color = if day_w >= 0.5 {
        state.sun_light_color
    } else {
        LinearRgba::new(0.58, 0.70, 0.95, 1.0)
    };

    // Mirror the block material's current fog band (its owners are
    // `lod_manager` + `sync_underwater_fog`, never this system).
    let (fog_start, fog_end, fog_color) = block_mats
        .get(&block.material)
        .map(|b| (b.fog_start, b.fog_end, b.fog_color))
        .unwrap_or((1e9, 1e9 + 1.0, state.fog_color));

    let depth = if underwater.eyes_submerged { underwater.depth.max(0.0) } else { 0.0 };
    let want_params1 =
        Vec4::new(fog_start, fog_end, mat.params1.z, config.sea_level);
    let want_params2 = Vec4::new(
        if underwater.eyes_submerged { 1.0 } else { 0.0 },
        depth,
        mat.params2.z,
        mat.params2.w,
    );
    let want_params0 = Vec4::new(
        time.elapsed_secs() % 1000.0,
        quality.wave_amp(),
        mat.params0.z,
        mat.params0.w,
    );
    let want_params3 = Vec4::new(quality.sparkle(), quality.foam(), mat.params3.z, mat.params3.w);
    let want_params4 = Vec4::new(
        quality.octaves(),
        mat.params4.y,
        quality.ssr_steps(),
        quality.ssr_strength(),
    );
    // Scale water body colors by current sun + sky illumination so midnight
    // oceans drop into deep dark navy instead of glowing daytime turquoise.
    let illum_r = (state.sun_light_color.red * 0.85 + state.sky_ambient_color.red * 0.45).clamp(0.02, 1.1);
    let illum_g = (state.sun_light_color.green * 0.85 + state.sky_ambient_color.green * 0.45).clamp(0.02, 1.1);
    let illum_b = (state.sun_light_color.blue * 0.85 + state.sky_ambient_color.blue * 0.45).clamp(0.03, 1.1);
    let want_shallow = Vec4::new(
        BASE_SHALLOW[0] * illum_r,
        BASE_SHALLOW[1] * illum_g,
        BASE_SHALLOW[2] * illum_b,
        1.0,
    );
    let want_deep = Vec4::new(
        BASE_DEEP[0] * illum_r,
        BASE_DEEP[1] * illum_g,
        BASE_DEEP[2] * illum_b,
        1.0,
    );
    // Sky reflections track the actual zenith/horizon colors without a bright
    // floor so nighttime reflections stay dark and starry.
    let zen = state.zenith_color;
    let want_zenith = LinearRgba::new(zen.red * 1.15, zen.green * 1.15, zen.blue * 1.25, 1.0);
    let hor = state.horizon_color;
    let want_horizon = LinearRgba::new(hor.red * 1.1, hor.green * 1.1, hor.blue * 1.15, 1.0);

    if mat.sun_dir != want_sun_dir {
        mat.sun_dir = want_sun_dir;
    }
    if mat.sun_color != want_sun_color {
        mat.sun_color = want_sun_color;
    }
    if mat.sky_zenith != want_zenith {
        mat.sky_zenith = want_zenith;
    }
    if mat.sky_horizon != want_horizon {
        mat.sky_horizon = want_horizon;
    }
    if mat.fog_color != fog_color {
        mat.fog_color = fog_color;
    }
    if mat.shallow != want_shallow {
        mat.shallow = want_shallow;
    }
    if mat.deep != want_deep {
        mat.deep = want_deep;
    }
    if mat.params0 != want_params0 {
        mat.params0 = want_params0;
    }
    if mat.params1 != want_params1 {
        mat.params1 = want_params1;
    }
    if mat.params2 != want_params2 {
        mat.params2 = want_params2;
    }
    if mat.params3 != want_params3 {
        mat.params3 = want_params3;
    }
    if mat.params4 != want_params4 {
        mat.params4 = want_params4;
    }
}

/// Full-screen cyan tint that fades in with eye depth while submerged (the
/// UI camera draws it over the world; alpha `0` while above water).
fn underwater_overlay(
    underwater: Res<UnderwaterState>,
    mut tints: Query<&mut BackgroundColor, With<crate::player::UnderwaterTint>>,
) {
    let Ok(mut bg) = tints.single_mut() else { return };
    let want = if underwater.eyes_submerged {
        let a = (0.10 + underwater.depth * 0.02).min(0.30);
        Color::LinearRgba(LinearRgba::new(0.0, 0.35, 0.45, a))
    } else {
        Color::LinearRgba(LinearRgba::new(0.0, 0.35, 0.45, 0.0))
    };
    if bg.0 != want {
        *bg = BackgroundColor(want);
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
