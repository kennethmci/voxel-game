//! Smooth triplanar + height-blended + POM terrain material.
//!
//! Renders the 3D Surface Nets terrain meshes (`voxel_core::surface_nets`)
//! with zero UV stretching on steep slopes/overhangs, height-blended material
//! transitions across the 6 natural terrain materials (`GRASS`, `DIRT`,
//! `STONE`, `CLIFF_ROCK`, `SAND`, `SNOW`), and Parallax Occlusion Mapping
//! (POM) up close for 3D micro-relief.
//!
//! Mirrors atmosphere, fog, shadow, cloud, and weather uniforms from
//! [`VoxelLightMaterial`] each frame so smooth terrain and crisp buildings
//! share one exact lighting & fog calibration.

use bevy::{
    mesh::{MeshVertexAttribute, MeshVertexBufferLayoutRef},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError, VertexFormat,
    },
    shader::ShaderRef,
};

use crate::material::{VoxelLightMaterial, VOXEL_PREPASS_SHADER};
use crate::world_sync::BlockAssets;

/// Smooth terrain shader asset path (relative to `crates/voxel_client/assets/`).
pub const TERRAIN_SMOOTH_SHADER: &str = "shaders/terrain_smooth.wesl";

/// Per-vertex splat weights for `[grass, dirt, stone, cliff_rock]`.
pub const ATTRIBUTE_SPLAT_A: MeshVertexAttribute =
    MeshVertexAttribute::new("TerrainSplatA", 945_312_401, VertexFormat::Float32x4);

/// Per-vertex splat weights for `[sand, snow, 0, 0]`.
pub const ATTRIBUTE_SPLAT_B: MeshVertexAttribute =
    MeshVertexAttribute::new("TerrainSplatB", 945_312_402, VertexFormat::Float32x4);

/// Smooth terrain detail presets — the settings-screen seam (`--terrain-quality`).
/// Every knob is consumed as data (uniforms, near-field subdivision radius,
/// scatter multiplier), requiring zero recompiles when switched at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainDetailQuality {
    /// 1 m Surface Nets, triplanar blending without POM, lighter 3D surface scatter.
    Low,
    /// 1 m Surface Nets, triplanar + 8-step POM, medium 3D surface scatter (default).
    Medium,
    /// 0.5 m near-field subdivision (radius 2 chunks) + micro-crags, 16-step POM, rich scatter.
    High,
}

impl TerrainDetailQuality {
    /// Parallax Occlusion Mapping raymarch steps (`0` disables POM).
    pub const fn pom_steps(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 8.0,
            Self::High => 16.0,
        }
    }

    /// Parallax depth in UV units for POM relief.
    pub const fn pom_depth(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.045,
            Self::High => 0.065,
        }
    }

    /// Radius (in chunks around `StreamingCenter`) that subdivides to 0.5 m
    /// Surface Nets (`0` disables 0.5 m subdivision).
    pub const fn near_subdiv_radius(self) -> i32 {
        match self {
            Self::Low => 0,
            Self::Medium => 0,
            Self::High => 2,
        }
    }

    /// Deterministic 3D micro-crag displacement amplitude (world units) in the
    /// 0.5 m near ring.
    pub const fn micro_detail(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.0,
            Self::High => 0.14,
        }
    }

    /// Parse `--terrain-quality low|medium|high`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Runtime settings resource for smooth terrain detail (settings-screen seam).
#[derive(Resource, Clone, Debug)]
pub struct TerrainDetailConfig {
    pub quality: TerrainDetailQuality,
}

impl Default for TerrainDetailConfig {
    fn default() -> Self {
        Self { quality: TerrainDetailQuality::Medium }
    }
}

/// Shared handle to the smooth terrain material.
#[derive(Resource)]
pub struct SmoothTerrainAssets {
    pub material: Handle<SmoothTerrainMaterial>,
}

/// Smooth terrain material. All uniforms share binding 0 (merged by `AsBindGroup`),
/// so the WGSL struct order must match these fields identically.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct SmoothTerrainMaterial {
    #[uniform(0)]
    pub sun_color: LinearRgba,
    #[uniform(0)]
    pub torch_color: LinearRgba,
    #[uniform(0)]
    pub min_ambient: f32,
    #[uniform(0)]
    pub fog_start: f32,
    #[uniform(0)]
    pub fog_end: f32,
    #[uniform(0)]
    pub fog_color: LinearRgba,
    #[uniform(0)]
    pub detail_fade_start: f32,
    #[uniform(0)]
    pub detail_fade_end: f32,
    #[uniform(0)]
    pub cloud_sun: Vec4,
    #[uniform(0)]
    pub cloud_wind: Vec4,
    #[uniform(0)]
    pub sun_dir: Vec4,
    #[uniform(0)]
    pub sky_zenith: Vec4,
    #[uniform(0)]
    pub ground_bounce: Vec4,
    #[uniform(0)]
    pub params0: Vec4,
    #[uniform(0)]
    pub params1: Vec4,
    #[uniform(0)]
    pub params2: Vec4,
    /// x = POM steps (0 disables), y = POM depth, z = triplanar UV scale
    /// (tiles/world unit), w = height-blend sharpness.
    #[uniform(0)]
    pub terrain_params: Vec4,
    #[texture(3, dimension = "2d_array")]
    #[sampler(4)]
    pub block_atlas: Handle<Image>,
    #[texture(5)]
    #[sampler(6)]
    pub cloud_noise: Handle<Image>,
    #[texture(7, dimension = "2d_array")]
    #[sampler(8)]
    pub block_pbr_atlas: Handle<Image>,
}

impl Material for SmoothTerrainMaterial {
    fn vertex_shader() -> ShaderRef {
        TERRAIN_SMOOTH_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        TERRAIN_SMOOTH_SHADER.into()
    }

    fn enable_prepass() -> bool {
        true
    }

    fn enable_shadows() -> bool {
        true
    }

    fn prepass_vertex_shader() -> ShaderRef {
        VOXEL_PREPASS_SHADER.into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(1),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(2),
            ATTRIBUTE_SPLAT_A.at_shader_location(3),
            ATTRIBUTE_SPLAT_B.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        Ok(())
    }
}

/// Installs [`SmoothTerrainMaterial`] and its per-frame uniform sync.
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<SmoothTerrainMaterial>::default())
        .init_resource::<TerrainDetailConfig>()
        .add_systems(
            Startup,
            setup_smooth_terrain_assets.after(crate::world_sync::setup_block_assets),
        )
        .add_systems(
            Update,
            sync_smooth_terrain_material.after(crate::atmosphere::sync_voxel_material),
        );
}

fn setup_smooth_terrain_assets(
    mut commands: Commands,
    assets: Res<BlockAssets>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut smooth_mats: ResMut<Assets<SmoothTerrainMaterial>>,
    config: Res<TerrainDetailConfig>,
) {
    let b = block_mats.get(&assets.material).expect("block material exists");
    let mat = smooth_mats.add(SmoothTerrainMaterial {
        sun_color: b.sun_color,
        torch_color: b.torch_color,
        min_ambient: b.min_ambient,
        fog_start: b.fog_start,
        fog_end: b.fog_end,
        fog_color: b.fog_color,
        detail_fade_start: b.detail_fade_start,
        detail_fade_end: b.detail_fade_end,
        cloud_sun: b.cloud_sun,
        cloud_wind: b.cloud_wind,
        sun_dir: b.sun_dir,
        sky_zenith: b.sky_zenith,
        ground_bounce: b.ground_bounce,
        params0: b.params0,
        params1: b.params1,
        params2: b.params2,
        terrain_params: Vec4::new(
            config.quality.pom_steps(),
            config.quality.pom_depth(),
            0.55,
            0.22,
        ),
        block_atlas: b.block_atlas.clone(),
        cloud_noise: b.cloud_noise.clone(),
        block_pbr_atlas: b.block_pbr_atlas.clone(),
    });
    commands.insert_resource(SmoothTerrainAssets { material: mat });
}

/// Mirrors all atmosphere/fog/lighting/weather uniforms from `VoxelLightMaterial`
/// plus `TerrainDetailConfig` into `SmoothTerrainMaterial` (only mutating when
/// values actually changed so steady frames don't re-upload).
fn sync_smooth_terrain_material(
    config: Res<TerrainDetailConfig>,
    block_assets: Option<Res<BlockAssets>>,
    smooth_assets: Option<Res<SmoothTerrainAssets>>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut smooth_mats: ResMut<Assets<SmoothTerrainMaterial>>,
) {
    let (Some(ba), Some(sa)) = (block_assets, smooth_assets) else { return };
    let Some(b) = block_mats.get(&ba.material) else { return };
    let want_tp = Vec4::new(
        config.quality.pom_steps(),
        config.quality.pom_depth(),
        0.55,
        0.22,
    );
    let unchanged = smooth_mats.get(&sa.material).is_some_and(|s| {
        s.sun_color == b.sun_color
            && s.torch_color == b.torch_color
            && s.min_ambient == b.min_ambient
            && s.fog_start == b.fog_start
            && s.fog_end == b.fog_end
            && s.fog_color == b.fog_color
            && s.detail_fade_start == b.detail_fade_start
            && s.detail_fade_end == b.detail_fade_end
            && s.cloud_sun == b.cloud_sun
            && s.cloud_wind == b.cloud_wind
            && s.sun_dir == b.sun_dir
            && s.sky_zenith == b.sky_zenith
            && s.ground_bounce == b.ground_bounce
            && s.params0 == b.params0
            && s.params1 == b.params1
            && s.params2 == b.params2
            && s.terrain_params == want_tp
    });
    if unchanged {
        return;
    }
    if let Some(mut s) = smooth_mats.get_mut(&sa.material) {
        s.sun_color = b.sun_color;
        s.torch_color = b.torch_color;
        s.min_ambient = b.min_ambient;
        s.fog_start = b.fog_start;
        s.fog_end = b.fog_end;
        s.fog_color = b.fog_color;
        s.detail_fade_start = b.detail_fade_start;
        s.detail_fade_end = b.detail_fade_end;
        s.cloud_sun = b.cloud_sun;
        s.cloud_wind = b.cloud_wind;
        s.sun_dir = b.sun_dir;
        s.sky_zenith = b.sky_zenith;
        s.ground_bounce = b.ground_bounce;
        s.params0 = b.params0;
        s.params1 = b.params1;
        s.params2 = b.params2;
        s.terrain_params = want_tp;
    }
}
