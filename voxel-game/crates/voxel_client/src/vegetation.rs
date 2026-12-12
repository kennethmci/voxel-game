//! Custom vegetation material: the pixel half of the micro-voxel plan.
//!
//! [`VegetationMaterial`] is a hand-written WESL material (like
//! [`crate::material::VoxelLightMaterial`], no PBR stack) that renders the
//! chunk-batched micro-voxel meshes built by `voxel_core::vegetation`. It
//! reads the baked vertex channels (skylight/blocklight × AO, sway weight,
//! grass fade flag, tinted albedo + height-above-base) and adds wind sway,
//! the grass distance shrink, backlit leaf translucency, and the same linear
//! distance fog the block material uses.
//!
//! Bindings (material group 3): a single merged `@uniform(0)` buffer —
//!   `sun_color`, `torch_color`, `fog_color`, `sun_dir`,
//!   `params0 = (min_ambient, fog_start, fog_end, time)`,
//!   `wind = (wind_dir.x, wind_dir.y, wind_strength, grass_fade_end)`.
//!
//! Vertex attributes (see `vegetation_manager::to_bevy_veg_mesh`):
//!   0 position, 1 normal, 2 light (`[sky*ao, block*ao, sway, grass_flag]`),
//!   3 [`ATTRIBUTE_VEG_TINT`] (`[r, g, b, height_above_base]`).
//!
//! The sync system pushes `atmosphere.rs` colors, `weather.rs` wind, the LOD
//! fog band, and the VegLod0 grass-fade radius in as *data* every frame —
//! the same single-source-of-truth split the block material uses.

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

use crate::atmosphere::AtmosphereState;
use crate::material::VoxelLightMaterial;
use crate::vegetation_manager::{VegAssets, VegLodManager};
use crate::world_sync::BlockAssets;

/// Shader asset path, relative to `crates/voxel_client/assets/`.
pub const VEGETATION_SHADER: &str = "shaders/vegetation.wesl";

/// Depth/shadow prepass shader matching [`VEGETATION_SHADER`]'s wind sway and
/// grass distance shrink so `DepthPrepass` agrees with the main pass.
pub const VEGETATION_PREPASS_SHADER: &str = "shaders/vegetation_prepass.wesl";

/// Micro-voxel albedo + height-above-base attribute. A "high" random id keeps
/// the attribute's sort order stable and collision-free (Bevy requirement).
pub const ATTRIBUTE_VEG_TINT: MeshVertexAttribute =
    MeshVertexAttribute::new("VegTint", 731_284_916, VertexFormat::Float32x4);

/// Chunk-batched vegetation material. All uniforms share binding 0 so the
/// `AsBindGroup` derive merges them into one buffer; the WGSL struct member
/// names/order must match these fields exactly.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct VegetationMaterial {
    /// Day-night sun tint (same value the block material gets).
    #[uniform(0)]
    pub sun_color: LinearRgba,
    /// Warm emitter tint for the baked blocklight channel.
    #[uniform(0)]
    pub torch_color: LinearRgba,
    /// Color distant fragments blend into (matches the sky/fog).
    #[uniform(0)]
    pub fog_color: LinearRgba,
    /// xyz = unit direction toward the lighting body, w = shadow strength.
    #[uniform(0)]
    pub sun_dir: Vec4,
    /// x = min_ambient, y = fog_start, z = fog_end, w = time (seconds).
    #[uniform(0)]
    pub params0: Vec4,
    /// xy = wind direction (unit XZ), z = wind strength 0..1,
    /// w = grass fade end (world distance; 0 disables the shrink).
    #[uniform(0)]
    pub wind: Vec4,
    /// Upward hemisphere sky bounce (mirrored from `VoxelLightMaterial`).
    #[uniform(0)]
    pub sky_zenith: Vec4,
    /// Downward ground bounce (mirrored from `VoxelLightMaterial`).
    #[uniform(0)]
    pub ground_bounce: Vec4,
    /// x = ground fog density, y = ground fog base Y, z = wetness,
    /// w = mist height falloff (mirrored from `VoxelLightMaterial` so trees
    /// fade smoothly into the exact fog layer they sit in).
    #[uniform(0)]
    pub fog_params: Vec4,
    /// 9-layer 16x16 alpha-cutout sprite array for Minecraft-style crossed
    /// grass, wildflower, reed, and lily pad cards.
    #[texture(1, dimension = "2d_array")]
    #[sampler(2)]
    pub sprites: Handle<Image>,
}

impl Material for VegetationMaterial {
    fn vertex_shader() -> ShaderRef {
        VEGETATION_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        VEGETATION_SHADER.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Mask(0.5)
    }

    /// Close-range vegetation casts directional shadows and participates in the
    /// camera `DepthPrepass` using a matching prepass vertex + cutout fragment
    /// shader so swayed leaves and crossed sprite blades agree bit-for-bit
    /// with the main opaque pass.
    fn enable_prepass() -> bool {
        true
    }

    fn enable_shadows() -> bool {
        true
    }

    fn prepass_vertex_shader() -> ShaderRef {
        VEGETATION_PREPASS_SHADER.into()
    }

    fn prepass_fragment_shader() -> ShaderRef {
        VEGETATION_PREPASS_SHADER.into()
    }

    /// Rebuild the vertex buffer layout from the five attributes the shader
    /// reads (position, normal, color, VegTint, UV0) and disable back-face
    /// culling so crossed 2D grass/flower quads render from both sides.
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
            ATTRIBUTE_VEG_TINT.at_shader_location(3),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Installs the material plugin. The uniform sync lives in
/// [`sync_vegetation_material`], wired by `vegetation_manager::build`.
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<VegetationMaterial>::default());
}

/// Pushes atmosphere colors, weather wind, the LOD fog band, and the VegLod0
/// grass-fade radius into the vegetation material. The time component changes
/// every frame (the wind wave needs it); everything else is written only when
/// it actually differs, mirroring `sync_lod_fog`'s discipline. `min_ambient`
/// and shadow strength are copied from the block material (whose syncs run
/// earlier) so night and `--lighting-quality low` affect vegetation exactly
/// like terrain — `atmosphere.rs` / `lighting.rs` never learn vegetation
/// exists.
pub fn sync_vegetation_material(
    atmos: Res<AtmosphereState>,
    weather: Option<Res<crate::weather::WeatherState>>,
    time: Res<Time>,
    lod: Option<Res<crate::lod_manager::LodWorldManager>>,
    veg: Res<VegLodManager>,
    veg_assets: Res<VegAssets>,
    blocks: Res<BlockAssets>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut materials: ResMut<Assets<VegetationMaterial>>,
) {
    let Some(mut mat) = materials.get_mut(&veg_assets.material) else { return };
    let block = block_mats.get(&blocks.material);
    let (wind_strength, wind_dir) = match weather.as_ref() {
        Some(w) => (w.wind_strength.clamp(0.0, 1.0), w.wind_dir),
        None => (0.15, Vec2::new(1.0, 0.35).normalize()),
    };
    // Same fog band the block material gets (weather density included), so
    // trees dissolve into the horizon exactly like the terrain behind them.
    let (fog_start, fog_end) = match lod.as_ref() {
        Some(lod) => {
            let density = weather.as_ref().map(|w| w.fog_density_mult.max(0.05)).unwrap_or(1.0);
            let (s, e) = crate::lod_manager::fog_band(&lod.config);
            (s / density, e / density)
        }
        None => (1e9, 1e9 + 1.0),
    };
    let want = VegetationMaterial {
        sun_color: block.map_or(atmos.sun_light_color, |b| b.sun_color),
        torch_color: atmos.torch_light_color,
        fog_color: atmos.fog_color,
        sun_dir: block.map_or(Vec4::new(atmos.sun_dir.x, atmos.sun_dir.y, atmos.sun_dir.z, 0.0), |b| b.sun_dir),
        params0: Vec4::new(
            block.map_or(0.1, |b| b.min_ambient),
            fog_start,
            fog_end,
            time.elapsed_secs(),
        ),
        wind: Vec4::new(wind_dir.x, wind_dir.y, wind_strength, veg.grass_fade_end()),
        sky_zenith: block.map_or(Vec4::new(0.2, 0.2, 0.25, 1.0), |b| b.sky_zenith),
        ground_bounce: block.map_or(Vec4::new(0.05, 0.045, 0.04, 1.0), |b| b.ground_bounce),
        fog_params: block.map_or(Vec4::ZERO, |b| {
            Vec4::new(b.params2.y, b.params2.z, b.params0.z, b.params0.x)
        }),
        sprites: mat.sprites.clone(),
    };
    if *mat != want {
        *mat = want;
    }
}
