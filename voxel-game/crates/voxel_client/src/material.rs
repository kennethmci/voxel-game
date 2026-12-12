//! Custom voxel light material + day-night cycle.
//!
//! `voxel_core` computes two light channels per cell (skylight and blocklight)
//! and bakes ambient occlusion and a directional face shade into the mesh's
//! per-vertex color. This module owns the only thing that turns those numbers
//! into pixels: a fully custom [`Material`] with hand-written WESL, so no Bevy
//! PBR lighting, shadows, or prepass are involved.
//!
//! Bindings (material group 3):
//!   0 uniform  `sun_color` / `torch_color` / `min_ambient` / `fog_start` /
//!              `fog_end` / `fog_color` / `detail_fade_start` / `detail_fade_end`
//!   3 texture  16x16 mipmapped block texture array, one layer per `block_id`
//!   4 sampler  nearest mag + trilinear min/mip + repeat, so `uv > 1.0` tiles without bleeding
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

use crate::world_sync;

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
    /// 16x16 texture array, layer index == `block_id`.
    #[texture(3, dimension = "2d_array")]
    #[sampler(4)]
    pub block_atlas: Handle<Image>,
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

/// Installs the material plugin, the day-night resource, and the system that
/// pushes the cycle into the material uniforms.
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<VoxelLightMaterial>::default())
        .init_resource::<DayNight>()
        .add_systems(Update, (advance_day_night, sync_day_night).chain());
}

// -- Day-night cycle ---------------------------------------------------------

/// Drives `sun_color` / `torch_color` / `min_ambient` from a normalized clock.
/// `time` is `0.0` at midnight, `0.25` sunrise, `0.5` noon, `0.75` sunset.
#[derive(Resource, Clone, Debug)]
pub struct DayNight {
    /// Seconds for a full cycle; `0.0` freezes the clock at `time`.
    pub day_length_secs: f32,
    pub time: f32,
}

impl Default for DayNight {
    fn default() -> Self {
        Self { day_length_secs: 240.0, time: 0.32 }
    }
}

impl DayNight {
    /// Fixed-time cycle (used by the smoke test so screenshots are stable).
    pub fn frozen(time: f32) -> Self {
        Self { day_length_secs: 0.0, time }
    }

    /// Sun elevation for the current clock: `-1` midnight, `0` horizon, `1` zenith.
    pub fn sun_altitude(&self) -> f32 {
        sun_altitude_at(self.time)
    }
}

/// Sun elevation for a normalized time of day.
pub fn sun_altitude_at(time: f32) -> f32 {
    (time * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2).sin()
}

/// Sun tint scaled by how high the sun is. Below the horizon this becomes a
/// dim cool moonlight, which keeps the skylight channel alive at night.
/// At the zenith a fully sky-lit, unoccluded top face lands at about 1.0, so
/// the AO and falloff gradients stay inside the tonemapper's linear range.
pub fn sun_color_at(time: f32) -> LinearRgba {
    let alt = sun_altitude_at(time);
    if alt <= 0.0 {
        // Midnight is the darkest; dusk/dawn fade toward it smoothly.
        let k = 0.06 + 0.10 * (1.0 + alt);
        return LinearRgba::new(0.30 * k, 0.40 * k, 0.75 * k, 1.0);
    }
    // Warm at the horizon, neutral overhead; `s` is the overall dimming.
    let (warm, noon) = ([1.0, 0.62, 0.38], [0.90, 0.88, 0.85]);
    let s = 0.18 + 0.72 * alt;
    LinearRgba::new(
        (warm[0] + (noon[0] - warm[0]) * alt) * s,
        (warm[1] + (noon[1] - warm[1]) * alt) * s,
        (warm[2] + (noon[2] - warm[2]) * alt) * s,
        1.0,
    )
}

/// Emissive tint. Torches read much stronger once the sun is down.
pub fn torch_color_at(time: f32) -> LinearRgba {
    let boost = 1.10 - 0.45 * sun_altitude_at(time).clamp(0.0, 1.0);
    LinearRgba::new(1.0 * boost, 0.62 * boost, 0.28 * boost, 1.0)
}

/// Ambient floor: brighter by day so flat ground stays readable, low at night.
pub fn min_ambient_at(time: f32) -> f32 {
    0.06 + 0.07 * sun_altitude_at(time).max(0.0)
}

fn advance_day_night(time: Res<Time>, mut cycle: ResMut<DayNight>) {
    if cycle.day_length_secs > 0.0 {
        cycle.time = (cycle.time + time.delta_secs() / cycle.day_length_secs) % 1.0;
    }
}

/// Writes the cycle into the block material, and mirrors it onto the scene's
/// directional light so the StandardMaterial props (debris, crack overlay)
/// fade with the sky too.
fn sync_day_night(
    cycle: Res<DayNight>,
    assets: Option<Res<world_sync::BlockAssets>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
    mut lights: Query<&mut DirectionalLight>,
) {
    let (sun, torch, ambient) = (
        sun_color_at(cycle.time),
        torch_color_at(cycle.time),
        min_ambient_at(cycle.time),
    );

    let Some(assets) = assets else { return };
    if let Some(mut mat) = materials.get_mut(&assets.material) {
        if (mat.sun_color, mat.torch_color, mat.min_ambient) != (sun, torch, ambient) {
            mat.sun_color = sun;
            mat.torch_color = torch;
            mat.min_ambient = ambient;
        }
    }

    let alt = cycle.sun_altitude().max(0.0);
    let sun_color = Color::LinearRgba(sun);
    for mut light in &mut lights {
        let illuminance = 1_000.0 + 12_000.0 * alt * alt;
        if (light.illuminance - illuminance).abs() > 1.0 || light.color != sun_color {
            light.color = sun_color;
            light.illuminance = illuminance;
        }
    }
}
