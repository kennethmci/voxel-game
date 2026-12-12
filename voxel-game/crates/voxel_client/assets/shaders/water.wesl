// Animated water — scrolling wave normals, Schlick Fresnel sky/sun reflection,
// Beer-Lambert depth absorption, shoreline foam, and the same linear distance
// fog as `voxel_light.wesl` so distant oceans merge invisibly into the sky.
//
// Vertex attributes match the block material (the mesher's water pass reuses
// `to_bevy_mesh`): 0 position, 1 light (`r` skylight*ao — the baked depth
// attenuation doubles as a depth cue for buried faces), 2 uv, 3 block layer,
// 4 geometric face normal. The material uniform struct order MUST match
// `water::WaterMaterial`'s `#[uniform(0)]` fields exactly (Bevy merges them
// into one buffer).
//
// Water thickness comes from the shadow prepass depth buffer (`DEPTH_PREPASS`
// shader def, present because the block material renders a prepass): the
// opaque scene behind the surface is already resolved when the transparent
// water pass runs, so `scene_depth - surface_depth` is the light's path
// through the water column.

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(DEPTH_PREPASS)
import bevy_pbr::prepass::utils::prepass_depth;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct WaterMaterial {
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    fog_color: vec4<f32>,
    shallow: vec4<f32>,
    deep: vec4<f32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
    params2: vec4<f32>,
    params3: vec4<f32>,
    params4: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: WaterMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var flow_noise: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var flow_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) light: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) block: f32,
    @location(4) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) world_position: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = get_world_from_local(vertex.instance_index);
    let world = world_from_local * vec4<f32>(vertex.position, 1.0);
    out.frag_coord = mesh_position_local_to_clip(world_from_local, vec4<f32>(vertex.position, 1.0));
    out.world_position = world.xyz;
    out.normal = normalize((world_from_local * vec4<f32>(vertex.normal, 0.0)).xyz);
    out.light = vertex.light;
    return out;
}

/// Reconstruct a positive linear view distance from a raw NDC depth value.
fn linear_depth(raw_depth: f32) -> f32 {
    let view_pos = view_bindings::view.view_from_clip * vec4<f32>(0.0, 0.0, raw_depth, 1.0);
    return abs(view_pos.z / view_pos.w);
}

/// Scrolling wave-normal perturbation: finite differences of the tileable flow
/// noise at `octaves` scales, each octave scrolled along the flow direction at
/// its own speed. Returns a tangent-space slope `(dx, dz)`; `amp` (uniform)
/// scales the visible tilt, and rain adds a high-frequency chop.
fn wave_slope(world_xz: vec2<f32>) -> vec2<f32> {
    let t = material.params0.x * material.params0.z;
    let flow = material.params3.zw;
    let octaves = i32(material.params4.x + 0.5);
    let rain = material.params0.w;
    var slope = vec2<f32>(0.0);
    var amp = 1.0;
    var scale = material.params4.y;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        // Alternate the flow bearing per octave so crests cross each other.
        let dir = select(flow, flow.yx * vec2<f32>(-1.0, 1.0), i % 2 == 1);
        let p = world_xz * scale + dir * (t * (1.0 + f32(i) * 0.45));
        // ~4 texels on the 256x256 tile: coherent rolling crests instead of static.
        let e = 0.015;
        let h0 = textureSampleLevel(flow_noise, flow_sampler, p, 0.0).r;
        let hx = textureSampleLevel(flow_noise, flow_sampler, p + vec2<f32>(e, 0.0), 0.0).r;
        let hy = textureSampleLevel(flow_noise, flow_sampler, p + vec2<f32>(0.0, e), 0.0).r;
        slope += vec2<f32>(hx - h0, hy - h0) * amp;
        amp = amp * 0.5 + rain * 0.25;
        scale = scale * 2.1;
    }
    return slope;
}

/// Screen-space reflection raymarch against the opaque depth prepass buffer,
/// sampling the resolved opaque scene from `view_transmission_texture`.
/// Returns `vec4(rgb, confidence)` where `confidence == 0` means miss/fallback.
@if(VIEW_TRANSMISSION_TEXTURE && DEPTH_PREPASS)
fn trace_ssr(world_pos: vec3<f32>, reflect_dir: vec3<f32>, view_dir: vec3<f32>, dist: f32) -> vec4<f32> {
    let steps = i32(material.params4.z + 0.5);
    if (steps <= 0 || material.params4.w <= 0.001 || dist > 480.0) {
        return vec4<f32>(0.0);
    }
    // Fade out rays pointing back toward the camera (occluded in screen space).
    let cam_facing = 1.0 - smoothstep(0.30, 0.78, dot(reflect_dir, view_dir));
    if (cam_facing <= 0.001) {
        return vec4<f32>(0.0);
    }

    let tex_size = vec2<f32>(textureDimensions(view_bindings::view_transmission_texture));
    let origin = world_pos + vec3<f32>(0.0, 0.10, 0.0);
    let jitter = fract(sin(dot(world_pos.xz, vec2<f32>(12.9898, 78.233))) * 43758.5453);

    // Geometric step growth reaches 650+ blocks so distant mountains across wide
    // lakes are caught cleanly while nearby shores keep fine precision.
    var t_prev = 0.0;
    var t_curr = 0.35 + jitter * 0.35;
    var step_len = 0.65;
    var hit = false;
    var hit_uv = vec2<f32>(0.0);

    for (var i: i32 = 0; i < steps; i = i + 1) {
        let p = origin + reflect_dir * t_curr;
        let clip = view_bindings::view.clip_from_world * vec4<f32>(p, 1.0);
        if (clip.w <= 0.05) {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            break;
        }

        let raw_scene = prepass_depth(vec4<f32>(uv * tex_size, 0.0, 1.0), 0u);
        if (raw_scene > 1e-6) {
            let scene_d = linear_depth(raw_scene);
            let ray_d = linear_depth(ndc.z);
            let diff = ray_d - scene_d;
            let thickness = max(step_len * 2.8, 2.5);
            if (diff > 0.02 && diff < thickness) {
                var lo = t_prev;
                var hi = t_curr;
                var best_uv = uv;
                for (var b: i32 = 0; b < 4; b = b + 1) {
                    let mid = 0.5 * (lo + hi);
                    let mp = origin + reflect_dir * mid;
                    let mclip = view_bindings::view.clip_from_world * vec4<f32>(mp, 1.0);
                    let mndc = mclip.xyz / max(mclip.w, 1e-4);
                    let muv = vec2<f32>(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                    let mraw = prepass_depth(vec4<f32>(muv * tex_size, 0.0, 1.0), 0u);
                    if (mraw > 1e-6 && linear_depth(mndc.z) > linear_depth(mraw)) {
                        hi = mid;
                        best_uv = muv;
                    } else {
                        lo = mid;
                    }
                }
                hit = true;
                hit_uv = best_uv;
                break;
            }
        }

        t_prev = t_curr;
        t_curr = t_curr + step_len;
        step_len = step_len * 1.18 + 0.22;
        if (t_curr > 700.0) {
            break;
        }
    }

    if (!hit) {
        return vec4<f32>(0.0);
    }

    let edge_x = smoothstep(0.0, 0.06, hit_uv.x) * smoothstep(1.0, 0.94, hit_uv.x);
    let edge_y = smoothstep(0.0, 0.06, hit_uv.y) * smoothstep(1.0, 0.94, hit_uv.y);
    let dist_fade = 1.0 - smoothstep(320.0, 480.0, dist);
    let conf = edge_x * edge_y * cam_facing * dist_fade * material.params4.w;
    if (conf <= 0.001) {
        return vec4<f32>(0.0);
    }

    let sample_col = textureSampleLevel(
        view_bindings::view_transmission_texture,
        view_bindings::view_transmission_sampler,
        hit_uv,
        0.0,
    ).rgb;
    return vec4<f32>(sample_col, conf);
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let cam_to_world = view_bindings::view.world_position.xyz - input.world_position;
    let dist = length(cam_to_world);
    let fog_span = max(material.params1.y - material.params1.x, 0.0001);
    let fog_t = clamp((dist - material.params1.x) / fog_span, 0.0, 1.0);
    // Early-out for distant horizon water 100% hidden by fog (skips wave
    // noise, SSR raymarch, Beer-Lambert depth readback, and shoreline foam).
    if (fog_t >= 0.999) {
        var fog_out = vec4<f32>(material.fog_color.rgb, 1.0);
        @if(TONEMAP_IN_SHADER)
        fog_out = tone_mapping(fog_out, view_bindings::view.color_grading);
        return fog_out;
    }
    let v = cam_to_world / max(dist, 1e-4);
    let n0 = normalize(input.normal);
    let under = material.params2.x;

    // Waves tilt only horizontal faces and fade out smoothly over distance so
    // distant ocean rings skip the multi-octave noise taps and never shimmer.
    let wave_fade = 1.0 - smoothstep(60.0, 240.0, dist);
    var n_eff = n0;
    if (n0.y > 0.5 && wave_fade > 0.005) {
        let slope = wave_slope(input.world_position.xz);
        let tilt = material.params0.y * n0.y * n0.y * wave_fade;
        n_eff = normalize(vec3<f32>(-slope.x * 8.0 * tilt, 1.0, -slope.y * 8.0 * tilt));
    }

    // Schlick Fresnel with a gentle calm-lake grazing boost so reflected
    // mountains across lakes stay clearly legible even at mid viewing angles.
    let nv = max(dot(n_eff, v), 0.0);
    let fresnel = clamp(0.08 + 0.90 * pow(1.0 - nv, 4.0), 0.0, 0.96);

    // Sky reflection: gradient along the reflected ray's height, plus a tight
    // sun/moon glitter lobe (sparkle gain is a quality knob).
    let r = reflect(-v, n_eff);
    var reflection = mix(
        material.sky_horizon.rgb,
        material.sky_zenith.rgb,
        clamp(r.y, 0.0, 1.0),
    );
    // Screen-space reflections of terrain, hills, and trees on calm water.
    @if(VIEW_TRANSMISSION_TEXTURE && DEPTH_PREPASS)
    {
        if (n0.y > 0.5 && under < 0.5) {
            let n_ssr = normalize(mix(n0, n_eff, 0.55));
            let r_ssr = reflect(-v, n_ssr);
            let ssr = trace_ssr(input.world_position, r_ssr, v, dist);
            reflection = mix(reflection, ssr.rgb, ssr.a);
        }
    }
    let sun_dot = max(dot(r, material.sun_dir.xyz), 0.0);
    reflection += material.sun_color.rgb * pow(sun_dot, 140.0) * material.params3.x * material.sun_dir.w * 14.0;
    reflection += material.sun_color.rgb * pow(sun_dot, 18.0) * material.params3.x * material.sun_dir.w * 0.35;

    // Beer-Lambert body color: thickness of the water column between this
    // surface and whatever opaque geometry sits behind it (prepass depth works
    // for both MSAA and single-sampled cameras via `prepass_depth`).
    var thickness = 3.0;
    @if(DEPTH_PREPASS)
    {
        let raw_scene = prepass_depth(input.frag_coord, 0u);
        if (raw_scene > 1e-6) {
            thickness = max(linear_depth(raw_scene) - linear_depth(input.frag_coord.z), 0.0);
        } else {
            thickness = 24.0;
        }
    }
    let depth_t = 1.0 - exp(-material.params1.z * thickness);
    // The baked skylight channel dims buried faces (water attenuates -2/cell),
    // so deep side walls darken even where the depth buffer says "far".
    let sky_gate = mix(0.35, 1.0, clamp(input.light.r, 0.0, 1.0));
    var body = mix(material.shallow.rgb, material.deep.rgb, depth_t) * sky_gate;
    // Sunlit translucency: thin water over a bright bed glows turquoise.
    body += material.shallow.rgb * exp(-thickness * 0.9) * 0.25 * material.sun_dir.w;

    // Shoreline foam: only sampled in the shallow near-shore band (skipped for
    // open ocean and distant rings), lit by the sky/sun so it dims at night.
    var foam = 0.0;
    if (material.params3.y > 0.0 && thickness < 1.2 && dist < 240.0) {
        let edge = smoothstep(1.1, 0.05, thickness);
        let chop = textureSampleLevel(flow_noise, flow_sampler, input.world_position.xz * 0.35 + material.params3.zw * material.params0.x * 0.035, 0.0).g;
        foam = edge * (0.35 + 0.65 * chop) * material.params3.y;
    }

    // Compose: refracted body under a Fresnel-weighted sky reflection.
    let foam_color = vec3<f32>(0.92, 0.97, 0.98)
        * clamp(material.sun_color.rgb + material.sky_horizon.rgb * 0.35, vec3<f32>(0.015), vec3<f32>(1.05));
    var color = mix(body, reflection, fresnel);
    color = mix(color, foam_color, clamp(foam, 0.0, 1.0));
    var alpha = mix(0.58, 0.92, depth_t);
    alpha = clamp(alpha + foam * 0.5, 0.0, 1.0);

    // From below, the surface reads as a dark, glassy ceiling: heavier tint,
    // stronger reflection (total internal reflection), nearly opaque.
    color = mix(color, material.deep.rgb * 1.6 + reflection * 0.35, under * 0.65);
    alpha = mix(alpha, 0.88, under);

    // Linear distance fog — identical blend to `voxel_light.wesl` (no height
    // mist: the ocean is the mist floor). `fog_start >= fog_end` disables it.
    color = mix(color, material.fog_color.rgb, fog_t);
    alpha = mix(alpha, 1.0, fog_t);

    var out = vec4<f32>(color, alpha);

    @if(DISTANCE_FOG)
    out = apply_fog(
        view_bindings::fog,
        out,
        input.world_position,
        view_bindings::view.world_position.xyz,
        input.frag_coord.xy,
    );

    @if(TONEMAP_IN_SHADER)
    out = tone_mapping(out, view_bindings::view.color_grading);

    return out;
}
