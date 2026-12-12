// Dual-channel voxel light material.
//
// Per-vertex light arrives in ATTRIBUTE_COLOR: r = skylight * ao,
// g = blocklight * ao, b = the face's raw directional shade, a = ao
// (`0.45..=1.0`, `1.0` on unoccluded and coarse-LOD vertices). Block identity
// is a custom float attribute that indexes a 2D texture array, one 16x16 layer
// per block id, so UVs above 1.0 keep tiling with Repeat addressing instead of
// being packed into an atlas.
//
// The material is fully unlit in Bevy's sense: no PBR lighting, no shadows, no
// prepass. The sun/torch colors come from the day-night cycle resource.

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct VoxelLightMaterial {
    sun_color: vec4<f32>,
    torch_color: vec4<f32>,
    min_ambient: f32,
    fog_start: f32,
    fog_end: f32,
    fog_color: vec4<f32>,
    detail_fade_start: f32,
    detail_fade_end: f32,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: VoxelLightMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var block_atlas: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var block_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) light: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) block: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) block: f32,
    @location(3) world_position: vec3<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = get_world_from_local(vertex.instance_index);
    out.clip_position = mesh_position_local_to_clip(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.world_position = (world_from_local * vec4<f32>(vertex.position, 1.0)).xyz;
    out.light = vertex.light;
    out.uv = vertex.uv;
    // Every vertex of a quad carries the same block id, so interpolation is a
    // no-op and the layer index is exact in the fragment.
    out.block = vertex.block;
    return out;
}

struct FragmentInput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) block: f32,
    @location(3) world_position: vec3<f32>,
};

@fragment
fn fragment(input: FragmentInput) -> @location(0) vec4<f32> {
    let layer = i32(input.block + 0.5);
    let albedo = textureSample(block_atlas, block_sampler, input.uv, layer);
    let dist = distance(input.world_position, view_bindings::view.world_position.xyz);

    // Distance-fade micro-scale shading before the Lod0 -> Lod1 seam so coarse
    // and fine geometry meet with identical brightness and riser contrast at
    // every altitude:
    //  * `ao` (stored in `light.a`) smoothly un-bakes to 1.0 over
    //    `[detail_fade_start, detail_fade_end]`.
    //  * `face_shade` (`light.b`) smoothly pulls toward 1.0 across the same
    //    band and continues softening gently across the outer rings so 4x4 and
    //    8x8 height steps do not read as dark contour stripes.
    let detail_t = smoothstep(material.detail_fade_start, material.detail_fade_end, dist);
    let far_t = smoothstep(material.detail_fade_end, material.fog_end, dist);
    let ao = clamp(input.light.a, 0.45, 1.0);
    let ao_gain = mix(ao, 1.0, detail_t) / ao;
    let shade_pull = 0.70 * detail_t + 0.16 * far_t;
    let shade = mix(input.light.b, 1.0, shade_pull);

    let direct = (material.sun_color.rgb * input.light.r
        + material.torch_color.rgb * input.light.g) * ao_gain;
    var color = vec4<f32>(
        albedo.rgb * (direct * shade + vec3<f32>(material.min_ambient)),
        albedo.a,
    );

    // Material-owned linear distance fog: blends distant fragments into the
    // sky color so coarse-LOD ring loading at the horizon is invisible.
    // `fog_start >= fog_end` (or absurdly large values) disables the blend.
    let fog_span = max(material.fog_end - material.fog_start, 0.0001);
    let fog_t = clamp((dist - material.fog_start) / fog_span, 0.0, 1.0);
    color = mix(color, material.fog_color, fog_t);

    @if(DISTANCE_FOG)
    color = apply_fog(
        view_bindings::fog,
        color,
        input.world_position,
        view_bindings::view.world_position.xyz,
        input.frag_coord.xy,
    );

    @if(TONEMAP_IN_SHADER)
    color = tone_mapping(color, view_bindings::view.color_grading);

    return color;
}
