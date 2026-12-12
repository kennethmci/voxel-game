// Ground splash rings — the second precipitation draw call.
//
// Pooled horizontal quads wrapped in a 24x24 XZ box around the camera (snapped
// to whole cells so rings never shimmer with sub-cell camera motion). Each
// quad's POSITION carries its seed `(rx, rz, extra) in [0,1)^3`, UV_0 its
// corner. The vertex shader snaps `y` to `surf + 0.05` from the shared 64x64
// roof-height map (so splashes land on the actual exposed surface — roofs
// included), lifts that surface to the sea plane where the terrain sits below
// it (water is not opaque, so the heightmap stops at the seabed), skips
// surfaces far above the camera, and animates a staggered 0.35 s expanding-ring
// phase (`fract(time * rate + hash)`). The fragment draws the ring band and
// fades it out as it expands. Zero CPU cost.

import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct SplashMaterial {
    cam_wind: vec4<f32>,
    params: vec4<f32>,
    box_min: vec4<f32>,
    occ_origin: vec4<f32>,
    tint: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: SplashMaterial;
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
    @location(1) ring: vec2<f32>, // x = ring radius (phase), y = combined fade
};

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let t = material.cam_wind.w;
    let intensity = material.params.y;
    let h = hash13(v.seed);

    // No rain -> no splashes; also thin the pool with intensity so light rain
    // sprinkles fewer rings.
    var scale = select(0.0, 1.0, intensity > 0.0 && h <= intensity);

    // Wrap the pool around the camera inside the cell-snapped box.
    let box_size = material.params.x * 2.0;
    let p = fract(v.seed.xy + vec2<f32>(h, hash13(v.seed * 1.7))) * box_size + material.box_min.xy;

    // Snap to the exposed surface from the shared roof-height map.
    let texel = vec2<i32>(floor(p - material.occ_origin.xy));
    let roof = textureLoad(occlusion_tex, clamp(texel, vec2<i32>(0, 0), vec2<i32>(63, 63)), 0).r;
    // Water is not opaque, so the heightmap stops at the seabed: lift the
    // surface to the sea plane (box_min.z) wherever the terrain sits below it,
    // so splash rings ride oceans and lakes instead of hiding under them.
    let surf = max(roof, material.box_min.z);
    // Surfaces far above the camera are out of the useful view; skip them.
    if (surf > material.cam_wind.y + material.params.w) {
        scale = 0.0;
    }

    // Staggered expanding-ring phase.
    let phase = fract(t * material.params.z + h);
    let size = mix(0.15, 0.9, phase) * scale;
    let world = vec3<f32>(p.x, surf + 0.05, p.y)
        + vec3<f32>(v.corner.x * size, 0.0, v.corner.y * size);
    out.clip_position = view_bindings::view.view_from_world * vec4<f32>(world, 1.0);
    out.uv = v.corner + vec2<f32>(0.5);

    var fade = smoothstep(0.3, 1.0, distance(world, material.cam_wind.xyz));
    out.ring = vec2<f32>(phase, (1.0 - phase) * fade * scale);
    return out;
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    // Expanding ring: a thin soft annulus at radius == phase within the quad,
    // fading as it grows (the droplet crown collapsing back into the surface).
    let r = length(input.uv * 2.0 - 1.0);
    let d = abs(r - input.ring.x);
    let band = 1.0 - smoothstep(0.05, 0.16, d);
    let a = band * input.ring.y * 1.0;
    if (a < 0.004) {
        discard;
    }
    var color = vec4<f32>(material.tint.rgb, a);

    @if(TONEMAP_IN_SHADER)
    color = tone_mapping(color, view_bindings::view.color_grading);

    return color;
}
