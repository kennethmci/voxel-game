//! Custom voxel light material.
//!
//! `voxel_core` computes two light channels per cell (skylight and blocklight)
//! and bakes ambient occlusion and a directional face shade into the mesh's
//! per-vertex color. This module owns the only thing that turns those numbers
//! into pixels: a fully custom [`Material`] with hand-written WESL, so no Bevy
//! PBR lighting, shadows, or prepass are involved. The colors themselves come
//! from `atmosphere.rs` (day-night cycle), which is the sole writer of
//! `sun_color` / `torch_color` / `min_ambient` / `fog_color`.
//!
//! Bindings (material group 3):
//!   0 uniform  `sun_color` / `torch_color` / `min_ambient` / `fog_start` /
//!              `fog_end` / `fog_color` / `detail_fade_start` / `detail_fade_end`
//!              / `cloud_sun` / `cloud_wind`
//!   3 texture  16x16 mipmapped block texture array, one layer per `block_id`
//!   4 sampler  nearest mag + trilinear min/mip + repeat, so `uv > 1.0` tiles without bleeding
//!   5 texture  256x256 tileable cloud noise (shared with `clouds.wesl`)
//!   6 sampler  linear + repeat
//!
//! Vertex attributes (see [`ATTRIBUTE_BLOCK`] and `world_sync::to_bevy_mesh`):
//!   0 position, 1 light (`r` sky*ao, `g` blocklight*ao, `b` face shade, `a` ao),
//!   2 uv, 3 block id as a float layer index.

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
    /// 16x16 texture array, layer index == `block_id`.
    #[texture(3, dimension = "2d_array")]
    #[sampler(4)]
    pub block_atlas: Handle<Image>,
    /// 256x256 tileable cloud noise, same texture `clouds.wesl` marches.
    #[texture(5)]
    #[sampler(6)]
    pub cloud_noise: Handle<Image>,
}

impl Material for VoxelLightMaterial {
    fn vertex_shader() -> ShaderRef {
        VOXEL_LIGHT_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        VOXEL_LIGHT_SHADER.into()
    }

    /// Lighting is baked into the vertices, so there is nothing for a prepass
    /// (depth/normals/shadow maps) to contribute.
    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    /// The mesh carries a custom attribute, so the vertex buffer layout has to
    /// be rebuilt from the four attributes the shader actually reads. Anything
    /// else on the mesh (e.g. normals) is dropped from the layout.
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
