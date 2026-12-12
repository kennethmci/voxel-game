// GPU rain / snow precipitation — one static mesh, one draw call, zero CPU
// particle simulation.
//
// Each quad's POSITION carries its deterministic seed `(rx, ry, rz) in [0,1)^3`
// and UV_0 its corner `(-0.5..0.5)^2`. The vertex shader:
//  * hides particles whose seed hash exceeds `rain_intensity` (smooth density
//    scaling from drizzle to downpour),
//  * wraps the particle modulo the camera box (`fract(seed - vel * t / box)`)
//    so the volume always surrounds the camera,
//  * `textureLoad`s the 64x64 roof-height map and collapses any particle below
//    the topmost opaque surface (rain never falls through roofs or into caves),
//  * billboards the quad horizontally along the camera right axis, stretched
//    along the velocity vector (long thin streaks; short tumbling flakes above
//    the snow line, with a slow fall and a lateral wobble).
//
// `R32Float` is non-filterable, so the occlusion map is read with `textureLoad`
// (integer texel coords) instead of a sampled `textureSample` — legal in the
// vertex stage, unlike `textureSample`.

import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct RainMaterial {
    cam_wind: vec4<f32>,
    wind_fall: vec4<f32>,
    box_min: vec4<f32>,
    box_size: vec4<f32>,
    occ_origin: vec4<f32>,
    cam_right: vec4<f32>,
    tint: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: RainMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var occlusion_tex: texture_2d<f32>;

fn hash13(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yzx + vec3<f32>(33.33, 33.34, 33.35));
    return fract((q.x + q.y) * q.z);
}

struct Vertex {
    @location(0) seed: vec3<f32>,
    @location(1) corner: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) fade: f32,
};

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let t = material.cam_wind.w;
    let cam = material.cam_wind.xyz;
    let bs = material.box_size.xyz;
    let snow = material.box_size.w;
    let h = hash13(v.seed);

    // Density cull: collapse quads whose hash exceeds the rain intensity by
    // zeroing their extent (degenerate triangles rasterize nothing).
    var scale = select(0.0, 1.0, h <= material.wind_fall.w);

    // Per-particle fall-speed jitter; snow drifts at a quarter speed and a
    // fraction of the wind.
    let fall = material.wind_fall.z * mix(1.0, 0.25, snow) * (0.75 + 0.5 * hash13(v.seed * 3.7 + 0.13));
    let wind = material.wind_fall.xy * mix(1.0, 0.45, snow);
    let vel = vec3<f32>(wind.x, -fall, wind.y);

    // Wrap modulo the camera box.
    let wrapped = fract(v.seed - vel * t / bs) * bs;
    // Snow wobble: gentle lateral drift while falling (WGSL has no swizzle
    // assignment, so fold the wobble into a fresh vector).
    let wobble = vec2<f32>(sin(t * 1.6 + h * 6.28), cos(t * 1.2 + h * 4.7)) * (1.2 * snow);
    let local = vec3<f32>(wrapped.x + wobble.x, wrapped.y, wrapped.z + wobble.y);
    let world_p = local + material.box_min.xyz;

    // Voxel-column roof occlusion: hide anything below the topmost opaque
    // surface of this column (exact, zero raycasts).
    let texel = vec2<i32>(floor(world_p.xz - material.occ_origin.xy));
    let roof = textureLoad(occlusion_tex, clamp(texel, vec2<i32>(0, 0), vec2<i32>(63, 63)), 0).r;
    if (world_p.y < roof) {
        scale = 0.0;
    }

    // Streak extent: long thin for rain, short and square-ish for snow.
    let len = material.box_min.w * mix(1.0, 0.12, snow) * (0.6 + 0.8 * hash13(v.seed * 1.9 + 0.7));
    let wid = mix(0.05, 0.10, snow);
    let dir = normalize(vel);
    let world = world_p
        + material.cam_right.xyz * (v.corner.x * wid * scale)
        + dir * (v.corner.y * len * scale);
    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(world, 1.0);
    out.uv = v.corner + vec2<f32>(0.5);

    // Fades: never pop in front of the lens, and dissolve at the box walls so
    // the volume edge is invisible.
    var fade = smoothstep(0.6, 2.0, distance(world, cam));
    let ex = 1.0 - smoothstep(0.66, 1.0, abs(local.x / bs.x - 0.5) * 2.0);
    let ez = 1.0 - smoothstep(0.66, 1.0, abs(local.z / bs.z - 0.5) * 2.0);
    let et = 1.0 - smoothstep(0.80, 1.0, local.y / bs.y);
    out.fade = fade * ex * ez * et * scale;
    return out;
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    // Soft streak profile: sharp core across the width, tapered along the
    // length so streak ends never show a hard cut.
    let ax = 1.0 - abs(input.uv.x * 2.0 - 1.0);
    let ay = 1.0 - abs(input.uv.y * 2.0 - 1.0);
    let a = ax * ax * sqrt(ay) * input.fade;
    if (a < 0.004) {
        discard;
    }
    var color = vec4<f32>(material.tint.rgb, a);

    @if(TONEMAP_IN_SHADER)
    color = tone_mapping(color, view_bindings::view.color_grading);

    return color;
}
