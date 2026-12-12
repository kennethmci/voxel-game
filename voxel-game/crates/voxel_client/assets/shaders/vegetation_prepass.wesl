// Depth/shadow prepass for the micro-voxel vegetation material.
//
// Because the main camera runs `DepthPrepass`, the main opaque pass tests
// against the depth written here. Any vertex displacement (grass distance
// shrink + wind sway) MUST match `vegetation.wesl` bit-for-bit, otherwise
// swayed leaves and blades fail the depth test against their own un-swayed
// prepass silhouette and expose sky-colored holes.

import bevy_pbr::render::mesh_functions::get_world_from_local;
import bevy_pbr::render::mesh_view_bindings as view_bindings;

struct VegetationMaterial {
    sun_color: vec4<f32>,
    torch_color: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,
    // x = min_ambient, y = fog_start, z = fog_end, w = time (seconds)
    params0: vec4<f32>,
    // xy = wind direction (unit XZ), z = wind strength 0..1,
    // w = grass fade end (world distance; 0 disables the shrink)
    wind: vec4<f32>,
    sky_zenith: vec4<f32>,
    ground_bounce: vec4<f32>,
    fog_params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: VegetationMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var veg_sprites: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var veg_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(2) light: vec4<f32>,
    @location(3) tint: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

struct PrepassOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) light_a: f32,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> PrepassOutput {
    let world_from_local = get_world_from_local(vertex.instance_index);
    var wp = (world_from_local * vec4<f32>(vertex.position, 1.0)).xyz;
    let cam = view_bindings::view.world_position.xyz;
    let dist = distance(wp, cam);

    if (vertex.light.a > 0.5 && material.wind.w > 0.0) {
        let shrink = smoothstep(material.wind.w * 0.72, material.wind.w, dist);
        wp.y -= vertex.tint.a * shrink;
    }

    let phase = dot(wp.xz, vec2<f32>(0.18, 0.13))
        + material.params0.w * (1.8 + material.wind.z * 2.5);
    let amp = (0.06 + 0.14 * material.wind.z) * sin(phase);
    wp.x += material.wind.x * amp * vertex.light.b;
    wp.z += material.wind.y * amp * vertex.light.b;

    var pos = view_bindings::view.clip_from_world * vec4<f32>(wp, 1.0);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    pos.z = min(pos.z, 1.0);
    var out: PrepassOutput;
    out.clip_position = pos;
    out.light_a = vertex.light.a;
    out.uv = vertex.uv;
    return out;
}

@fragment
fn fragment(input: PrepassOutput) {
    if (input.light_a > 0.5) {
        let layer = max(i32(input.light_a + 0.5) - 1, 0);
        let tex = textureSampleLevel(veg_sprites, veg_sampler, input.uv, layer, 0.0);
        if (tex.a < 0.5) {
            discard;
        }
    }
}
