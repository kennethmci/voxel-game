// Micro-voxel vegetation material — wind, translucency, and the same baked-GI
// + fog language as `voxel_light.wesl` so grass and trees sit in the terrain's
// light instead of floating on top of it.
//
// Vertex attributes (see `vegetation_manager::to_bevy_veg_mesh`):
//   0 position, 1 normal,
//   2 light: r = skylight * ao, g = blocklight * ao, b = sway_weight,
//            a = grass fade flag (1 for grass/flowers, 0 otherwise)
//   3 tint:  rgb = baked albedo (palette x face shade x canopy x tint jitter),
//            a   = height above the instance base in world units
//
// The vertex shader does two CPU-free animations:
//   * wind sway: a world-space sinusoid displaces xz by `sway_weight`, so
//     trunks stay planted while leaf tips and blade tops whip in the gusts;
//   * grass distance shrink: past 72% of the VegLod0 radius, grass vertices
//     slide down toward their roots (`tint.a * shrink`) so the VegLod0 ->
//     VegLod1 boundary (where grass vanishes) never pops.
//
// The fragment shader reuses the block material's sun + torch + ambient +
// linear-fog equation (minus texture arrays — vegetation is flat-tinted micro
// voxels), samples Bevy's cascaded shadow map at close range, and adds a
// backlit translucency term so sun through a canopy glows warm.

import bevy_pbr::render::mesh_functions::{get_world_from_local};
import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::render::shadows::fetch_directional_shadow;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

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
    @location(1) normal: vec3<f32>,
    @location(2) light: vec4<f32>,
    @location(3) tint: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) world_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tint: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = get_world_from_local(vertex.instance_index);
    var wp = (world_from_local * vec4<f32>(vertex.position, 1.0)).xyz;
    let cam = view_bindings::view.world_position.xyz;
    let dist = distance(wp, cam);

    // Grass distance shrink: sink small ground sprites (`sprite_id 1..=9`)
    // into the turf across the outer 28% of the VegLod0 disk. Distant 2D tree
    // billboard cards (`sprite_id >= 10`) stay full height all the way to the
    // mountain horizon fog.
    if (vertex.light.a > 0.5 && vertex.light.a < 9.5 && material.wind.w > 0.0) {
        let shrink = smoothstep(material.wind.w * 0.72, material.wind.w, dist);
        wp.y -= vertex.tint.a * shrink;
    }

    // Wind sway: a slow world-space wave; amplitude scales with weather wind
    // and per-vertex sway weight (0 at roots, 1 at tips). (WGSL forbids
    // swizzle assignment, so x and z are displaced individually.)
    let phase = dot(wp.xz, vec2<f32>(0.18, 0.13))
        + material.params0.w * (1.8 + material.wind.z * 2.5);
    let amp = (0.06 + 0.14 * material.wind.z) * sin(phase);
    wp.x += material.wind.x * amp * vertex.light.b;
    wp.z += material.wind.y * amp * vertex.light.b;

    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(wp, 1.0);
    out.world_position = wp;
    out.normal = normalize((world_from_local * vec4<f32>(vertex.normal, 0.0)).xyz);
    out.light = vertex.light;
    out.tint = vertex.tint;
    out.uv = vertex.uv;
    return out;
}

struct FragmentInput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) world_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tint: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

@fragment
fn fragment(input: FragmentInput) -> @location(0) vec4<f32> {
    // Minecraft-style crossed 2D sprite cards (grass & wildflowers): sample
    // the 16x16 pixel-art sprite array and alpha-cutout transparent pixels.
    // Trees & shrubs carry `light.a == 0` and use flat baked micro-voxel tint.
    var albedo_rgb = input.tint.rgb;
    if (input.light.a > 0.5) {
        let layer = max(i32(input.light.a + 0.5) - 1, 0);
        let tex = textureSampleLevel(veg_sprites, veg_sampler, input.uv, layer, 0.0);
        if (tex.a < 0.5) {
            discard;
        }
        albedo_rgb = tex.rgb * input.tint.rgb;
    }

    let n = normalize(input.normal);
    let cam = view_bindings::view.world_position.xyz;
    let dist = distance(input.world_position, cam);
    let v = (cam - input.world_position) / max(dist, 1e-4);
    let l = material.sun_dir.xyz;

    // Baked channels (AO already multiplied in by the chunk mesher).
    let sky = input.light.r;
    let sky_gate = smoothstep(0.0, 0.25, sky);

    // Cascaded sun/moon shadow (same machinery as voxel_light.wesl, gated to
    // sky-exposed fragments; vegetation only exists near the camera so no
    // cascade-range fade is needed).
    var shadow = 1.0;
    let ndotl = max(dot(n, l), 0.0);
    if (material.sun_dir.w > 0.0 && ndotl > 0.0 && sky_gate > 0.001) {
        let view_z = dot(vec4<f32>(
            view_bindings::view.view_from_world[0].z,
            view_bindings::view.view_from_world[1].z,
            view_bindings::view.view_from_world[2].z,
            view_bindings::view.view_from_world[3].z,
        ), vec4<f32>(input.world_position, 1.0));
        let s = fetch_directional_shadow(
            0u,
            vec4<f32>(input.world_position, 1.0),
            n,
            view_z,
            input.frag_coord.xy,
        );
        shadow = mix(1.0, s, material.sun_dir.w);
    }

    // Direct sun/moon + backlit translucency: light leaking through leaves toward
    // the camera gets a soft warm glow (the plan's `pow(saturate(dot(-v,l)),4)`).
    var lit = vec3<f32>(material.params0.x);
    let sun = material.sun_color.rgb * 0.78;
    lit += sun * ndotl * shadow * sky_gate;
    let trans = pow(max(dot(-v, l), 0.0), 4.0) * 0.25 * shadow * sky_gate;
    lit += sun * trans;

    // Hemisphere sky bounce mirrored directly from the block material's
    // atmosphere-scaled `sky_zenith` / `ground_bounce` so vegetation darkens
    // identically to terrain at night (no hardcoded bright floor).
    let hemi = mix(material.ground_bounce.rgb, material.sky_zenith.rgb, n.y * 0.5 + 0.5);
    let indirect = hemi * sky;
    let block_term = material.torch_color.rgb * pow(input.light.g, 1.15);

    var color = vec4<f32>(albedo_rgb * (lit + indirect + block_term), 1.0);

    // Distance fog + height mist + low-altitude ground fog matching
    // `voxel_light.wesl` so trees standing in misty valleys or light fog fade
    // softly into the exact fog color they sit in instead of staying dark.
    let fog_span = max(material.params0.z - material.params0.y, 0.0001);
    let fog_t0 = clamp((dist - material.params0.y) / fog_span, 0.0, 1.0);
    let mist = exp(-max(input.world_position.y - material.fog_params.y, 0.0) * material.fog_params.w);
    let fog_t = fog_t0 * mix(0.65, 1.0, mist);
    color = mix(color, material.fog_color, fog_t);

    // Low-altitude ground fog (same near/far ramp as terrain).
    if (material.fog_params.x > 0.001 && material.params0.y < 1e8) {
        let damp = clamp(material.fog_params.z * 1.4, 0.0, 1.0);
        let near_start = mix(75.0, 20.0, damp);
        let near_end = mix(220.0, 120.0, damp);
        let gf_d = smoothstep(near_start, near_end, dist);
        if (gf_d > 0.001) {
            let gf_h = exp(-max(input.world_position.y - material.fog_params.y, 0.0) * 0.10);
            let gf = clamp(gf_h * gf_d * material.fog_params.x * 0.90, 0.0, 0.48);
            color = mix(color, material.fog_color, gf);
        }
    }
    // Subtle atmospheric aerial haze so mid-distance trees soften gently
    // without washing out paler than the hillsides they sit on.
    if (material.params0.y < 1e8) {
        let aerial = smoothstep(80.0, material.params0.y, dist) * 0.08;
        color = mix(color, material.fog_color, aerial);
    }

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
