// Volumetric-lite cloud slab: the carrier quad is a horizontal plane at
// mid-slab height; each fragment intersects the camera ray with the slab
// [base_y, top_y] and marches `quality.x` steps through the shared tileable
// cloud noise, with `quality.y`-step self-shadowing toward the sun,
// Henyey-Greenstein forward scattering (silver lining), and Beer-Lambert
// transmittance. Step counts are uniform-driven (`CloudQuality` presets).
// Distant clouds tint toward `fog_color` and dissolve before the quad edge, so
// the horizon seam is impossible. `params.y = 1` switches to a single-sample
// flat slice.
//
// NOTE: `cloud_density` constants must stay in sync with the cloud-shadow
// sampler in voxel_light.wesl so terrain shadows match the clouds above.

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct CloudMaterial {
    cloud_lit_color: vec4<f32>,
    cloud_shadow_color: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,   // xyz unit, w = sun presence 0..1
    moon_dir: vec4<f32>,  // xyz unit, w = moon presence 0..1
    wind: vec4<f32>,      // xy wind offset, z coverage, w ambient amount
    slab: vec4<f32>,      // x base y, y top y, z fog start, w fog end
    params: vec4<f32>,    // x elapsed, y mode (0 march, 1 flat), z fade distance
    quality: vec4<f32>,   // x march steps, y self-shadow steps, z shadow reach
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: CloudMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var cloud_noise: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var cloud_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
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
    return out;
}

// Tileable 4-channel noise: R puffs, B billows, G wisps, A erosion.
// NOTE: keep the base constants in sync with the cloud-shadow sampler in
// voxel_light.wesl so terrain shadows match the clouds above.
fn cloud_density(p: vec2<f32>, coverage: f32) -> f32 {
    let drift = material.wind.xy;
    let puff = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift) * 0.0007, 0.0).r;
    let billow = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 1.7) * 0.0016, 0.0).b;
    let wisp = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 2.6) * 0.0030, 0.0).g;
    let erosion = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 1.2) * 0.0011, 0.0).a;
    var d = puff * 0.50 + billow * 0.30 + wisp * 0.20;
    d = d * mix(0.55, 1.0, erosion);
    return d - (1.0 - coverage);
}

// Slab density with a vertical profile (fade in at the bottom, out at the top).
fn slab_density(p: vec3<f32>) -> f32 {
    let slab_h = max(material.slab.y - material.slab.x, 0.001);
    let h = (p.y - material.slab.x) / slab_h;
    let profile = smoothstep(0.0, 0.22, h) * (1.0 - smoothstep(0.60, 1.0, h));
    let d = cloud_density(p.xz, material.wind.z) * profile;
    return smoothstep(0.0, 0.28, d);
}

// Cheap screen-space hash, used to jitter the march offset per pixel: at
// grazing angles a fixed sample grid prints regular comb rows through the
// slab's vertical profile; decorrelating the grid turns that into fine grain.
fn hash12(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q = q + dot(q, q + 45.32);
    return fract(q.x * q.y);
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let cam = view_bindings::view.world_position.xyz;
    let to_plane = input.world_position - cam;
    let dir = normalize(to_plane);
    if (abs(dir.y) < 0.0005) {
        return vec4<f32>(0.0);
    }
    // Ray/slab intersection (camera may be below, inside, or above the slab).
    var t0 = (material.slab.x - cam.y) / dir.y;
    var t1 = (material.slab.y - cam.y) / dir.y;
    if (t0 > t1) {
        let tmp = t0;
        t0 = t1;
        t1 = tmp;
    }
    t0 = max(t0, 0.0);
    if (t1 <= t0 || t0 > material.params.z) {
        return vec4<f32>(0.0);
    }
    t1 = min(t1, t0 + 900.0); // cap the grazing-angle march distance

    let sun_amt = material.sun_dir.w;
    let moon_amt = material.moon_dir.w;
    let ambient = material.wind.w;
    let g = 0.55; // Henyey-Greenstein asymmetry (forward scattering)
    let hg_norm = 7.66; // HG(g, cos=1) for normalization

    let flat = material.params.y > 0.5;
    // Step counts come from `CloudQuality` (uniform), so a settings screen can
    // trade samples-per-pixel for quality at runtime.
    let steps: i32 = select(i32(max(material.quality.x, 2.0)), 1, flat);
    let shadow_steps: i32 = i32(material.quality.y);
    let shadow_reach: f32 = material.quality.z;
    let span = t1 - t0;
    let step_len = span / f32(steps);
    let slab_h = max(material.slab.y - material.slab.x, 0.001);
    let jitter = hash12(input.clip_position.xy);

    var transmittance = 1.0;
    var scattered = vec3<f32>(0.0);
    for (var i: i32 = 0; i < steps; i = i + 1) {
        let t = t0 + (f32(i) + jitter) * step_len;
        let p = cam + dir * t;
        var d: f32;
        var h: f32;
        if (flat) {
            let mid = (material.slab.x + material.slab.y) * 0.5;
            let tf = (mid - cam.y) / dir.y;
            if (tf < 0.0) {
                return vec4<f32>(0.0);
            }
            d = max(cloud_density((cam + dir * tf).xz, material.wind.z), 0.0);
            h = 0.5;
        } else {
            d = slab_density(p);
            h = clamp((p.y - material.slab.x) / slab_h, 0.0, 1.0);
        }
        if (d <= 0.002) {
            continue;
        }
        // Self-shadow: march toward the sun (Beer), sample count from quality.
        var shadow_len = 0.0;
        if (sun_amt > 0.01) {
            for (var j: i32 = 1; j <= shadow_steps; j = j + 1) {
                shadow_len = shadow_len + slab_density(p + material.sun_dir.xyz * (f32(j) * step_len * shadow_reach));
            }
        }
        let light_t = exp(-shadow_len * step_len * 0.11);
        let cos_t = dot(material.sun_dir.xyz, dir);
        let hg = (1.0 - g * g)
            / pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.05), 1.5) / hg_norm;
        var lum = mix(
            material.cloud_shadow_color.rgb,
            material.cloud_lit_color.rgb,
            0.25 + 0.75 * h,
        );
        let L = lum * ambient
            + material.cloud_lit_color.rgb * sun_amt * light_t * (0.30 + 1.05 * hg)
            + material.cloud_lit_color.rgb * moon_amt * 0.22;
        let sigma = d * step_len * 0.055;
        scattered = scattered + transmittance * sigma * L;
        transmittance = transmittance * exp(-sigma);
        if (transmittance < 0.02) {
            break;
        }
    }
    let alpha = 1.0 - transmittance;
    if (alpha <= 0.003) {
        return vec4<f32>(0.0);
    }
    var color = scattered / max(alpha, 0.0001);
    // Aerial perspective: tint into the fog band, then dissolve before the
    // quad edge so no hard boundary is ever visible.
    let dist = t0 + span * 0.5;
    let fog_t = smoothstep(material.slab.z, material.slab.w, dist);
    color = mix(color, material.fog_color.rgb, fog_t);
    let fade = 1.0 - smoothstep(material.slab.w, material.params.z, dist);
    var out = vec4<f32>(color, alpha * fade);
    @if(TONEMAP_IN_SHADER)
    out = tone_mapping(out, view_bindings::view.color_grading);
    return out;
}
