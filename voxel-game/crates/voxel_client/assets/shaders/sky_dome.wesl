// Procedural sky dome: gradient, Mie horizon glow, sun disc + corona, phased
// moon, twinkling stars, and a clean blend into `fog_color` below the horizon.
//
// The dome is an inverted sphere re-centered on the camera each frame; the
// vertex shader forces clip.z = 0 (reverse-Z far plane) and the pipeline uses
// GreaterEqual depth compare with no depth write, so it always draws behind
// world geometry (see sky.rs specialize()).

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::render::shadows::fetch_directional_shadow;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct SkyMaterial {
    zenith_color: vec4<f32>,
    horizon_color: vec4<f32>,
    sun_disc_color: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,   // xyz unit, w = sun elevation (sin)
    moon: vec4<f32>,      // xyz unit, w = moon fullness 0..1
    params: vec4<f32>,    // x star visibility, y elapsed secs, z moon amount, w sun flag
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: SkyMaterial;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_pos: vec3<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = get_world_from_local(vertex.instance_index);
    var clip = mesh_position_local_to_clip(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    // Reverse-Z: 0.0 is the far plane, so the dome sits behind everything.
    clip.z = 0.0;
    out.clip_position = clip;
    out.local_pos = vertex.position;
    return out;
}

/// Hash of a 3D lattice cell -> [0, 1).
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(input.local_pos);
    let elev = material.sun_dir.w;
    let sd = dot(dir, material.sun_dir.xyz);

    // Vertical gradient, horizon -> zenith.
    var sky = mix(
        material.horizon_color.rgb,
        material.zenith_color.rgb,
        pow(clamp(dir.y, 0.0, 1.0), 0.55),
    );
    // Below the horizon: blend cleanly into fog so terrain meets sky with no seam.
    sky = mix(sky, material.fog_color.rgb, smoothstep(0.0, -0.12, dir.y));

    // Mie scatter band: warm horizon glow while the sun is low.
    let mie = smoothstep(0.35, 0.0, abs(elev)) * pow(max(sd, 0.0), 6.0);
    sky = sky + material.sun_disc_color.rgb * mie * 0.35;

    // Sun disc + soft corona, fading out just below the horizon.
    let sun_vis = smoothstep(-0.04, 0.02, elev);
    let disc = smoothstep(0.99965, 0.99985, sd);
    let corona = pow(max(sd, 0.0), 200.0) * 0.5 + pow(max(sd, 0.0), 20.0) * 0.10;
    sky = sky + material.sun_disc_color.rgb * (disc * 2.0 + corona) * sun_vis;

    // Volumetric shadow-map god rays streaming past hills and tree edges into
    // the sky around a low sun (`params.w` = LightingQuality god-ray strength).
    let ray_strength = material.params.w;
    let low_sun = smoothstep(-0.01, 0.07, elev) * (0.35 + 0.65 * (1.0 - smoothstep(0.16, 0.65, elev)));
    if (ray_strength > 0.001 && low_sun > 0.01 && sd > 0.25 && dir.y > -0.05) {
        let steps = select(10, 14, ray_strength > 0.26);
        let jitter = fract(52.9829189 * fract(dot(input.clip_position.xy, vec2<f32>(0.06711056, 0.00583715))));
        let cam_pos = view_bindings::view.world_position.xyz;
        let march_dist = 180.0;
        var lit_air = 0.0;
        for (var i: i32 = 0; i < steps; i = i + 1) {
            let frac = (f32(i) + jitter) / f32(steps);
            let sample_pos = cam_pos + dir * (march_dist * frac * frac);
            let sample_vz = dot(vec4<f32>(
                view_bindings::view.view_from_world[0].z,
                view_bindings::view.view_from_world[1].z,
                view_bindings::view.view_from_world[2].z,
                view_bindings::view.view_from_world[3].z,
            ), vec4<f32>(sample_pos, 1.0));
            let s = fetch_directional_shadow(
                0u,
                vec4<f32>(sample_pos, 1.0),
                vec3<f32>(0.0, 1.0, 0.0),
                sample_vz,
                input.clip_position.xy,
            );
            lit_air += s;
        }
        let shaft = lit_air / f32(steps);
        let phase = pow(max(sd, 0.0), 4.0) * 0.55 + pow(max(sd, 0.0), 14.0) * 0.65;
        let beam = shaft * phase * low_sun * ray_strength * 1.15;
        sky = sky + material.sun_disc_color.rgb * beam;
    }

    // Moon: crisp transiting disc + soft silver-blue halo on moon_dir with an
    // analytic terminator cap for the phase (fullness 1 lights the whole disc).
    let md = dot(dir, material.moon.xyz);
    let cos_r = 0.9988;
    let term = mix(1.0, cos_r - 0.0018, material.moon.w);
    let moon_disc = smoothstep(cos_r - 0.0007, cos_r + 0.0002, md);
    let moon_lit = smoothstep(term, term + 0.0014, md);
    let moon_halo = (pow(max(md, 0.0), 90.0) * 0.26 + pow(max(md, 0.0), 16.0) * 0.06)
        * smoothstep(-0.04, 0.06, material.moon.y);
    sky = sky + vec3<f32>(0.86, 0.91, 1.05) * (moon_disc * moon_lit * 1.65 + moon_halo) * material.params.z;

    // Stars: hash cells of the unit sphere so they never stretch; twinkle over
    // time; only above the horizon and only when star visibility > 0.
    if (material.params.x > 0.0 && dir.y > 0.0) {
        let cell = floor(dir * 180.0);
        let h = hash31(cell);
        if (h > 0.982) {
            let center = normalize(cell + vec3<f32>(0.5));
            let ang = distance(dir, center);
            let tw = 0.65 + 0.35 * sin(material.params.y * (1.5 + h * 24.0) + h * 97.0);
            let s = smoothstep(0.0055, 0.0, ang) * tw * min((h - 0.982) / 0.018, 1.0);
            sky = sky + vec3<f32>(0.9, 0.93, 1.0) * s * material.params.x
                * smoothstep(0.0, 0.15, dir.y);
        }
    }

    var out = vec4<f32>(sky, 1.0);
    @if(TONEMAP_IN_SHADER)
    out = tone_mapping(out, view_bindings::view.color_grading);
    return out;
}
