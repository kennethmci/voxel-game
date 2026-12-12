// Ground splashes — the second precipitation draw call.
//
// Pooled quads wrapped in a 48x48 XZ box around the camera (snapped to whole
// cells so rings never shimmer with sub-cell camera motion). Each quad's
// POSITION carries its seed `(rx, rz, extra) in [0,1)^3`, UV_0 its corner.
// The vertex shader snaps to `surf` from the shared 64x64 roof-height map (so
// splashes land on the actual exposed surface — roofs and water meniscuses
// included), skips surfaces far above the camera, and animates a staggered
// 0.35 s phase (`fract(time * rate + hash)`).
//
// The pool splits in two by seed hash: half draw flat expanding ground rings
// (reads great from any elevated or steep view), half draw camera-facing
// droplet crowns that pop up and fall back (the only thing that reads from a
// standing eye level, where flat rings are edge-on and vanish). Zero CPU cost.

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
    @location(2) kind: f32,       // 0 = flat ground ring, 1 = camera-facing crown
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

    // Per-splash speed jitter and intermittent duty cycle: each splash runs at
    // its own cadence, pauses between hits, and respawns at a fresh random XZ
    // spot on every cycle so splashes never feel stamped or rhythmic.
    let h_rate = hash13(v.seed * 2.31 + vec3<f32>(0.17, 0.43, 0.71));
    let rate = material.params.z * mix(0.65, 1.35, h_rate);
    let raw = t * rate + h * 17.0;
    let cycle = floor(raw);
    let u = fract(raw);
    let cseed = v.seed + vec3<f32>(cycle * 0.137, cycle * 0.293, cycle * 0.419);
    let h_pos_x = hash13(cseed * 1.7 + vec3<f32>(0.31, 0.11, 0.59));
    let h_pos_z = hash13(cseed * 2.9 + vec3<f32>(0.73, 0.23, 0.13));
    let h_var = hash13(cseed * 3.7 + vec3<f32>(0.19, 0.67, 0.83));
    let h_alpha = hash13(cseed * 4.3 + vec3<f32>(0.53, 0.41, 0.29));

    let duty = mix(0.55, 0.85, h_var);
    if (u >= duty) {
        scale = 0.0;
    }
    let phase = min(u / duty, 1.0);

    // Wrap the pool around the camera inside the cell-snapped box.
    let box_size = material.params.x * 2.0;
    let p = vec2<f32>(h_pos_x, h_pos_z) * box_size + material.box_min.xy;

    // Snap to the exposed surface from the shared roof-height map (which
    // includes both opaque tops and fluid meniscuses).
    let texel = vec2<i32>(floor(p - material.occ_origin.xy));
    let surf = textureLoad(occlusion_tex, clamp(texel, vec2<i32>(0, 0), vec2<i32>(63, 63)), 0).r;
    // Surfaces far above the camera are out of the useful view; skip them.
    if (surf > material.cam_wind.y + material.params.w) {
        scale = 0.0;
    }

    // Staggered phase: rings expand, crowns pop up and fall back, each with
    // per-hit size, height, and brightness variation.
    let crown = select(0.0, 1.0, fract(h_var * 7.31) < 0.5);
    out.kind = crown;

    var world: vec3<f32>;
    if (crown > 0.5) {
        // Camera-facing droplet crown: billboard axes are the view matrix's
        // world-space right/up rows (view_from_world is orthonormal, so the
        // camera axes are its rotation rows, read off the matrix columns).
        let vm = view_bindings::view.view_from_world;
        let right = vec3<f32>(vm[0][0], vm[1][0], vm[2][0]);
        let up = vec3<f32>(vm[0][1], vm[1][1], vm[2][1]);
        let rise = sin(phase * 3.14159265) * mix(0.18, 0.42, h_alpha);
        let csz = mix(0.15, 0.04, phase) * mix(0.65, 1.25, h_var) * scale;
        world = vec3<f32>(p.x, surf + 0.04 + rise, p.y)
            + right * (v.corner.x * csz) + up * (v.corner.y * csz);
    } else {
        let size = mix(0.12, 0.90, phase) * mix(0.55, 1.15, h_var) * scale;
        world = vec3<f32>(p.x, surf + 0.05, p.y)
            + vec3<f32>(v.corner.x * size, 0.0, v.corner.y * size);
    }
    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(world, 1.0);
    out.uv = v.corner + vec2<f32>(0.5);

    let near_fade = smoothstep(0.3, 1.0, distance(world, material.cam_wind.xyz));
    let far_fade = 1.0 - smoothstep(
        material.params.x * 0.25,
        material.params.x,
        length(p - material.cam_wind.xz),
    );
    let fade = near_fade * far_fade * 0.5 * mix(0.65, 1.15, h_alpha);
    out.ring = vec2<f32>(phase, (1.0 - phase) * fade * scale);
    return out;
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let r = length(input.uv * 2.0 - 1.0);
    var a: f32;
    if (input.kind > 0.5) {
        // Droplet crown: a soft bright blob shrinking as it falls back.
        a = max(0.0, 1.0 - r * r) * input.ring.y * 1.3;
    } else {
        // Expanding ring: a thin soft annulus at radius == phase within the
        // quad, fading as it grows (the droplet crown collapsing back).
        let d = abs(r - input.ring.x);
        a = (1.0 - smoothstep(0.05, 0.16, d)) * input.ring.y;
    }
    if (a < 0.004) {
        discard;
    }
    var color = vec4<f32>(material.tint.rgb, a);

    @if(TONEMAP_IN_SHADER)
    color = tone_mapping(color, view_bindings::view.color_grading);

    return color;
}
