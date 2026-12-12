//! Custom voxel light material.
//!
//! `voxel_core` computes two light channels per cell (skylight and blocklight)
//! and bakes ambient occlusion and a directional face shade into the mesh's
//! per-vertex color. This module owns the only thing that turns those numbers
//! into pixels: a fully custom [`Material`] with hand-written WESL — no Bevy
//! PBR lighting stack, but it DOES sample Bevy's cascaded directional shadow
//! map directly and renders depth in the shadow prepass (see
//! `assets/shaders/voxel_light.wesl` and `lighting.rs`). The colors themselves
//! come from `atmosphere.rs` (day-night cycle), which is the sole writer of
//! `sun_color` / `torch_color` / `min_ambient` / `fog_color` / `sun_dir`.
//!
//! Bindings (material group 3):
//!   0 uniform  `sun_color` / `torch_color` / `min_ambient` / `fog_start` /
//!              `fog_end` / `fog_color` / `detail_fade_start` / `detail_fade_end`
//!              / `cloud_sun` / `cloud_wind` / `sun_dir` / `sky_zenith` /
//!              `ground_bounce` / `params0` / `params1`
//!   3 texture  16x16 mipmapped block texture array, one layer per `block_id`
//!   4 sampler  nearest mag + trilinear min/mip + repeat, so `uv > 1.0` tiles without bleeding
//!   5 texture  256x256 tileable cloud noise (shared with `clouds.wesl`)
//!   6 sampler  linear + repeat
//!   7 texture  companion PBR array (RG normal perturbation, B roughness, A emissive)
//!   8 sampler  fully linear + repeat (micro-relief softens with distance)
//!
//! Vertex attributes (see [`ATTRIBUTE_BLOCK`] and `world_sync::to_bevy_mesh`):
//!   0 position, 1 light (`r` sky*ao, `g` blocklight*ao, `b` face shade, `a` ao),
//!   2 uv, 3 block id as a float layer index, 4 geometric face normal.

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

/// Shader asset path, relative to `crates/voxel_client/assets/` (Bevy resolves
/// the project root to the crate directory, not the workspace root).
pub const VOXEL_LIGHT_SHADER: &str = "shaders/voxel_light.wesl";

/// Depth-only shadow prepass: reads POSITION at location 0 and nothing else,
/// so it stays valid under the vertex layout `specialize` installs.
pub const VOXEL_PREPASS_SHADER: &str = "shaders/voxel_prepass.wesl";

/// A "high" random id keeps the custom attribute's sort order stable and its
/// name collision-free, as Bevy's `MeshVertexAttribute` docs require.
pub const ATTRIBUTE_BLOCK: MeshVertexAttribute =
    MeshVertexAttribute::new("BlockId", 945_312_347, VertexFormat::Float32);

/// Skylight + blocklight material. All uniforms share binding 0, which makes
/// the `AsBindGroup` derive merge them into a single buffer, so the WGSL
/// struct's member names and order must match these fields exactly.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct VoxelLightMaterial {
    /// Tint multiplied by the mesh's skylight channel (day-night color).
    #[uniform(0)]
    pub sun_color: LinearRgba,
    /// Tint multiplied by the mesh's blocklight channel (warm emitter color).
    #[uniform(0)]
    pub torch_color: LinearRgba,
    /// Flat floor added under both channels so caves never read as pure black.
    #[uniform(0)]
    pub min_ambient: f32,
    /// Linear distance fog start (world units from the camera). Defaults far
    /// enough out to be a no-op; the LOD manager pushes the ring-edge values.
    #[uniform(0)]
    pub fog_start: f32,
    /// Linear distance fog end; fragments at or beyond are pure `fog_color`.
    #[uniform(0)]
    pub fog_end: f32,
    /// Color distant fragments blend into — must match the sky/clear color so
    /// coarse-LOD ring loading at the horizon is invisible.
    #[uniform(0)]
    pub fog_color: LinearRgba,
    /// Camera distance where baked voxel AO and full side-face contrast begin
    /// fading toward the flatter coarse-LOD shading curve. Defaults to `1e9`
    /// (disabled) for close-up diorama scenes.
    #[uniform(0)]
    pub detail_fade_start: f32,
    /// Camera distance where voxel AO reaches `1.0` and side-face contrast
    /// matches the coarse LOD baseline — placed strictly inside the Lod0 ring
    /// so the Lod0 -> Lod1 seam has zero shading discontinuity.
    #[uniform(0)]
    pub detail_fade_end: f32,
    /// xyz = unit sun direction, w = cloud shadow strength (`0` disables the
    /// cloud-shadow modulation entirely, as in the diorama smoke test).
    #[uniform(0)]
    pub cloud_sun: Vec4,
    /// xy = cloud wind offset (world XZ), z = cloud coverage, w unused.
    #[uniform(0)]
    pub cloud_wind: Vec4,
    /// xyz = unit direction toward the lighting body (sun by day, moon at
    /// night — same body the `DirectionalLight` tracks), w = shadow strength
    /// `0..1` (`0` skips the shadow-map sample entirely).
    #[uniform(0)]
    pub sun_dir: Vec4,
    /// Upward hemisphere sky bounce color (pre-scaled by the atmosphere).
    #[uniform(0)]
    pub sky_zenith: Vec4,
    /// rgb = downward ground-bounce color (pre-scaled by the atmosphere),
    /// w = active shadow cascade maximum distance (0 disables shadow sampling).
    #[uniform(0)]
    pub ground_bounce: Vec4,
    /// x = fog height falloff (`1/world unit` above `fog_base_y`),
    /// y = Mie sun-in-scatter strength, z = wetness `0..1` (weather hook),
    /// w = HDR emissive boost (lantern glow feeding bloom).
    #[uniform(0)]
    pub params0: Vec4,
    /// x = mist base altitude (world Y), y = specular gain (quality knob),
    /// z = micro-detail (normal-perturbation) gain (quality knob),
    /// w = direct sun gain (calibration against the baked skylight channel).
    #[uniform(0)]
    pub params1: Vec4,
    /// x = rain puddle level `0..1` (written by `weather.rs`, shrinks over 20s
    /// when rain stops), y = ground fog density `0..1`, z = ground fog ceiling
    /// altitude (world Y), w = volumetric god-ray strength `0..1`.
    #[uniform(0)]
    pub params2: Vec4,
    /// 16x16 texture array, layer index == `block_id`.
    #[texture(3, dimension = "2d_array")]
    #[sampler(4)]
    pub block_atlas: Handle<Image>,
    /// 256x256 tileable cloud noise, same texture `clouds.wesl` marches.
    #[texture(5)]
    #[sampler(6)]
    pub cloud_noise: Handle<Image>,
    /// Companion PBR array: RG = tangent normal perturbation, B = roughness,
    /// A = emissive mask, layer index == `block_id` (linear `Rgba8Unorm`).
    #[texture(7, dimension = "2d_array")]
    #[sampler(8)]
    pub block_pbr_atlas: Handle<Image>,
}

impl Material for VoxelLightMaterial {
    fn vertex_shader() -> ShaderRef {
        VOXEL_LIGHT_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        VOXEL_LIGHT_SHADER.into()
    }

    /// Chunks render depth into the shadow map via a minimal custom prepass
    /// (position-only). Bevy's *default* prepass shader cannot be used: it
    /// expects its own attribute locations (UV at 1, normal at 3), and this
    /// material's `specialize` rewrites the vertex layout for every pipeline
    /// the material joins — so the prepass needs a shader that only reads
    /// POSITION at location 0.
    fn enable_prepass() -> bool {
        true
    }

    /// The fragment shader samples Bevy's directional shadow map directly
    /// (`fetch_directional_shadow`), so chunk geometry must be rendered into
    /// it. `enable_shadows` gates shadow-caster collection in Bevy 0.20.1.
    fn enable_shadows() -> bool {
        true
    }

    fn prepass_vertex_shader() -> ShaderRef {
        VOXEL_PREPASS_SHADER.into()
    }

    /// The mesh carries a custom attribute, so the vertex buffer layout has to
    /// be rebuilt from exactly the five attributes the shader reads. This runs
    /// for the main pass AND the shadow prepass pipeline (Bevy calls the
    /// material's `specialize` on both), which is why the prepass shader above
    /// reads only location 0.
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
            ATTRIBUTE_BLOCK.at_shader_location(3),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        Ok(())
    }
}

/// Installs the material plugin. The day-night cycle and its material sync now
/// live in `atmosphere.rs` (single source of truth for every sky color).
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<VoxelLightMaterial>::default());
}
