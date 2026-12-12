// Unified GPU ambient environmental FX:
//   kind 0: floating dust motes / subtle sunlit insects / dusk-night fireflies
//   kind 1: slow-tumbling fallen leaves detaching from nearby tree canopies
//   kind 2: occasional random rain drips falling from wet tree canopy edges
//   kind 3: rising translucent bubbles when the camera is underwater
//   kind 4: slanted volumetric underwater light beams when submerged
//   kind 5: distant soaring bird silhouettes circling high over valleys/lakes
//   kind 6: warm rising embers drifting above placed Lantern / Glowstone blocks

import bevy_pbr::render::mesh_view_bindings as view_bindings;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct AmbientFxMaterial {
    // xyz = camera world pos, w = elapsed time (seconds)
    cam_time: vec4<f32>,
    // xyz = sun/moon light color, w = day_factor (0 = night, 1 = day)
    sun_day: vec4<f32>,
    // xy = wind_dir XZ, z = wind_strength (0..1), w = wetness (0..1)
    wind_wet: vec4<f32>,
    // x = sea_level, y = eyes_submerged (0/1), z = rain_intensity (0..1), w = quality_frac (0.35..1.0)
    env: vec4<f32>,
    // xyz = sun_dir, w = storm_dimming (1 = clear, <1 = storm)
    sun_dir: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: AmbientFxMaterial;

struct Vertex {
    @location(0) seed_pos: vec3<f32>,
    @location(1) corner: vec2<f32>,
    @location(2) info: vec4<f32>, // x = kind, y = phase, z = size, w = rank (0..1 quality gate)
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) kind: f32,
};

fn hide_vertex() -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.kind = -1.0;
    return out;
}

fn hash1(n: f32) -> f32 {
    return fract(sin(n * 127.1 + 311.7) * 43758.5453);
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    let kind = i32(v.info.x + 0.5);
    let phase = v.info.y;
    let size = v.info.z;
    let rank = v.info.w;

    if (rank > material.env.w) {
        return hide_vertex();
    }

    let cam = material.cam_time.xyz;
    let t = material.cam_time.w;
    let day = material.sun_day.w;
    let wind = material.wind_wet.xy;
    let wind_s = material.wind_wet.z;
    let wetness = material.wind_wet.w;
    let sea_y = material.env.x;
    let submerged = material.env.y;
    let rain = material.env.z;

    // Camera basis vectors for screen-aligned billboards
    let cam_right = vec3<f32>(
        view_bindings::view.world_from_view[0].x,
        view_bindings::view.world_from_view[0].y,
        view_bindings::view.world_from_view[0].z,
    );
    let cam_up = vec3<f32>(
        view_bindings::view.world_from_view[1].x,
        view_bindings::view.world_from_view[1].y,
        view_bindings::view.world_from_view[1].z,
    );

    var wp = vec3<f32>(0.0);
    var col = vec4<f32>(1.0);
    var quad_r = cam_right * size;
    var quad_u = cam_up * size;

    if (kind == 0) {
        // 0: Floating dust motes / subtle sunlit specks by day, soft fireflies at night
        if (submerged > 0.5 || rain > 0.45) {
            return hide_vertex();
        }
        let span = vec3<f32>(26.0, 12.0, 26.0);
        let drift = vec3<f32>(
            sin(t * 0.45 + phase * 6.28) * 1.4 + wind.x * t * (0.35 + wind_s * 0.8),
            sin(t * 0.65 + phase * 11.3) * 0.75 + t * 0.08,
            cos(t * 0.38 + phase * 9.1) * 1.4 + wind.y * t * (0.35 + wind_s * 0.8),
        );
        let rel = fract((v.seed_pos * span + drift - cam) / span) - vec3<f32>(0.5);
        wp = cam + rel * span;
        if (wp.y < sea_y + 0.3) {
            return hide_vertex();
        }
        let dist = distance(wp, cam);
        let edge_fade = (1.0 - smoothstep(9.0, 13.0, dist)) * smoothstep(1.2, 2.8, dist);
        let pulse = 0.55 + 0.45 * sin(t * (1.8 + hash1(phase) * 2.0) + phase * 19.0);
        // Day: subtle warm dust/pollen specks; Night: occasional soft warm-green fireflies
        let day_col = mix(vec3<f32>(0.95, 0.90, 0.72), material.sun_day.rgb * 1.3, 0.5);
        let firefly_col = vec3<f32>(0.85, 1.35, 0.42);
        let is_firefly = step(0.68, hash1(phase * 3.7));
        let rgb = mix(firefly_col * is_firefly, day_col, day);
        let alpha = mix(0.62 * is_firefly * pulse, 0.32 * pulse, day) * edge_fade * (1.0 - rain * 1.8);
        if (alpha < 0.01) {
            return hide_vertex();
        }
        col = vec4<f32>(rgb, alpha);
    } else if (kind == 1) {
        // 1: Drifting fallen leaves from real nearby tree canopies
        if (submerged > 0.5) {
            return hide_vertex();
        }
        let cycle = 7.0 + hash1(phase) * 6.0;
        let age = fract(t / cycle + phase);
        let fall_h = 8.5;
        let sway_x = sin(age * 9.0 + phase * 13.0) * 0.85 + wind.x * age * (1.5 + wind_s * 4.5);
        let sway_z = cos(age * 7.5 + phase * 17.0) * 0.85 + wind.y * age * (1.5 + wind_s * 4.5);
        wp = v.seed_pos + vec3<f32>(sway_x, -age * fall_h, sway_z);
        if (wp.y < sea_y) {
            return hide_vertex();
        }
        let dist = distance(wp, cam);
        let fade = smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.82, 1.0, age))
            * (1.0 - smoothstep(28.0, 44.0, dist));
        if (fade < 0.01) {
            return hide_vertex();
        }
        // Tumbling leaf orientation
        let spin = t * 2.8 + phase * 10.0;
        let c = cos(spin);
        let s = sin(spin);
        quad_r = (cam_right * c + cam_up * s) * size;
        quad_u = (-cam_right * s + cam_up * c) * (size * 0.65);
        let leaf_tint = mix(vec3<f32>(0.24, 0.44, 0.16), vec3<f32>(0.58, 0.46, 0.18), hash1(phase * 5.1));
        let lit = max(material.sun_day.rgb * 0.85, vec3<f32>(0.025, 0.032, 0.045));
        col = vec4<f32>(leaf_tint * lit, fade * 0.88);
    } else if (kind == 2) {
        // 2: Occasional random rain drips from wet tree canopy edges
        if (submerged > 0.5 || (rain < 0.05 && wetness < 0.18)) {
            return hide_vertex();
        }
        // Only active sporadically so drips feel random and natural
        let period = 3.2 + hash1(phase) * 4.8;
        let cyc = floor((t + phase * 17.0) / period);
        let local_t = fract((t + phase * 17.0) / period);
        let is_dripping = step(0.45 - rain * 0.30, hash1(cyc + phase * 31.0));
        if (is_dripping < 0.5 || local_t > 0.35) {
            return hide_vertex();
        }
        let drop_t = local_t / 0.35;
        let fall = 0.5 * 14.0 * drop_t * drop_t;
        wp = v.seed_pos + vec3<f32>(wind.x * drop_t * 0.3, -fall, wind.y * drop_t * 0.3);
        let dist = distance(wp, cam);
        let fade = (1.0 - smoothstep(0.85, 1.0, drop_t)) * (1.0 - smoothstep(22.0, 36.0, dist));
        let wet_gain = clamp(max(rain, wetness), 0.0, 1.0);
        quad_r = cam_right * (size * 0.35);
        quad_u = vec3<f32>(0.0, 1.0, 0.0) * (size * 2.2);
        let drop_col = mix(vec3<f32>(0.25, 0.32, 0.42), vec3<f32>(0.78, 0.88, 0.96), day);
        col = vec4<f32>(drop_col, fade * wet_gain * 0.65);
    } else if (kind == 3) {
        // 3: Rising translucent underwater bubbles
        if (submerged < 0.5) {
            return hide_vertex();
        }
        let span = vec3<f32>(16.0, 10.0, 16.0);
        let rise = vec3<f32>(
            sin(t * 2.2 + phase * 14.0) * 0.25,
            t * (1.2 + hash1(phase) * 0.9),
            cos(t * 1.9 + phase * 11.0) * 0.25,
        );
        let rel = fract((v.seed_pos * span + rise - cam) / span) - vec3<f32>(0.5);
        wp = cam + rel * span;
        if (wp.y > sea_y - 0.15) {
            return hide_vertex();
        }
        let dist = distance(wp, cam);
        let fade = (1.0 - smoothstep(5.5, 8.5, dist)) * smoothstep(0.6, 1.6, dist);
        let bcol = mix(vec3<f32>(0.15, 0.30, 0.40), vec3<f32>(0.65, 0.94, 1.0), day);
        col = vec4<f32>(bcol, fade * 0.55);
    } else if (kind == 4) {
        // 4: Underwater volumetric light beams streaming down from sea_level
        if (submerged < 0.5) {
            return hide_vertex();
        }
        let span_xz = 28.0;
        let rel_xz = fract((v.seed_pos.xz * span_xz - cam.xz) / span_xz) - vec2<f32>(0.5);
        let bx = cam.x + rel_xz.x * span_xz;
        let bz = cam.z + rel_xz.y * span_xz;
        let beam_h = 16.0;
        let top_y = sea_y - 0.05;
        let center_y = top_y - beam_h * 0.5;
        wp = vec3<f32>(bx, center_y, bz);
        // Slant along the refracted sun/moon direction
        let slant = normalize(vec3<f32>(material.sun_dir.x * 0.35, -1.0, material.sun_dir.z * 0.35));
        let to_cam = normalize(vec3<f32>(cam.x - bx, 0.0, cam.z - bz) + vec3<f32>(1e-4, 0.0, 0.0));
        let side = normalize(cross(slant, to_cam));
        quad_r = side * (size * (0.85 + 0.3 * sin(t * 0.8 + phase * 7.0)));
        quad_u = -slant * (beam_h * 0.5);
        let dist = length(wp.xz - cam.xz);
        let shimmer = 0.55 + 0.45 * sin(t * 1.1 + phase * 19.0);
        let fade = (1.0 - smoothstep(8.0, 14.0, dist)) * smoothstep(1.5, 4.0, dist);
        let beam_rgb = mix(vec3<f32>(0.12, 0.25, 0.42), vec3<f32>(0.38, 0.88, 0.95), day)
            * max(material.sun_day.rgb * 1.2, vec3<f32>(0.12));
        col = vec4<f32>(beam_rgb, fade * shimmer * 0.24 * material.sun_dir.w);
    } else if (kind == 5) {
        // 5: Distant soaring bird silhouettes circling high over valleys/lakes
        if (submerged > 0.5 || day < 0.20 || rain > 0.35) {
            return hide_vertex();
        }
        let orbit_r = 75.0 + hash1(phase) * 95.0;
        let ang = t * (0.075 + hash1(phase * 2.1) * 0.045) + phase * 6.28318;
        let alt = sea_y + 52.0 + hash1(phase * 4.3) * 38.0 + sin(t * 0.4 + phase * 9.0) * 4.0;
        let center_xz = floor(cam.xz / 128.0) * 128.0 + vec2<f32>(64.0, 64.0);
        wp = vec3<f32>(center_xz.x + cos(ang) * orbit_r, alt, center_xz.y + sin(ang) * orbit_r);
        // Tangent heading + flapping V-wings
        let fwd = normalize(vec3<f32>(-sin(ang), 0.0, cos(ang)));
        let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), fwd));
        let flap = sin(t * (7.5 + hash1(phase) * 3.0) + phase * 23.0) * 0.45;
        quad_r = right * (size * 1.8);
        quad_u = fwd * (size * 0.7) + vec3<f32>(0.0, abs(v.corner.x) * flap * size, 0.0);
        let alpha = smoothstep(0.20, 0.45, day) * (1.0 - rain * 2.5) * 0.72;
        col = vec4<f32>(0.07, 0.08, 0.11, alpha);
    } else if (kind == 6) {
        // 6: Warm glowing embers drifting upward from Lantern / Glowstone blocks
        if (submerged > 0.5) {
            return hide_vertex();
        }
        let cycle = 2.4 + hash1(phase) * 1.8;
        let age = fract(t / cycle + phase);
        let wobble_x = sin(age * 8.0 + phase * 13.0) * 0.22;
        let wobble_z = cos(age * 7.0 + phase * 19.0) * 0.22;
        wp = v.seed_pos + vec3<f32>(wobble_x, age * 1.85, wobble_z);
        let dist = distance(wp, cam);
        let fade = smoothstep(0.0, 0.15, age) * (1.0 - smoothstep(0.65, 1.0, age))
            * (1.0 - smoothstep(22.0, 36.0, dist));
        let ember_rgb = mix(vec3<f32>(2.4, 1.15, 0.28), vec3<f32>(2.8, 1.95, 0.65), 1.0 - age);
        col = vec4<f32>(ember_rgb, fade * mix(0.95, 0.55, day));
    } else {
        return hide_vertex();
    }

    let final_wp = wp + quad_r * v.corner.x + quad_u * v.corner.y;
    var out: VertexOutput;
    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(final_wp, 1.0);
    out.uv = v.corner;
    out.color = col;
    out.kind = v.info.x;
    return out;
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    let kind = i32(input.kind + 0.5);
    var a = input.color.a;
    if (kind == 0 || kind == 6) {
        // Soft radial glow dot (dust mote / firefly / ember)
        let r2 = dot(input.uv, input.uv);
        if (r2 > 1.0) { discard; }
        a = a * pow(1.0 - r2, 1.6);
    } else if (kind == 1) {
        // Oval leaf silhouette
        let r2 = input.uv.x * input.uv.x + input.uv.y * input.uv.y * 1.5;
        if (r2 > 1.0) { discard; }
    } else if (kind == 2) {
        // Slender falling water droplet
        let r2 = input.uv.x * input.uv.x * 1.4 + input.uv.y * input.uv.y;
        if (r2 > 1.0) { discard; }
        a = a * (1.0 - r2);
    } else if (kind == 3) {
        // Hollow rim-lit underwater bubble
        let r = length(input.uv);
        if (r > 1.0) { discard; }
        let rim = smoothstep(0.45, 0.92, r) * (1.0 - smoothstep(0.92, 1.0, r));
        let glint = smoothstep(0.32, 0.0, length(input.uv - vec2<f32>(-0.32, 0.32)));
        a = a * clamp(rim * 0.85 + glint * 0.95 + 0.12, 0.0, 1.0);
    } else if (kind == 4) {
        // Soft vertical light shaft fading at side edges & bottom
        let edge_x = 1.0 - abs(input.uv.x);
        let edge_y = smoothstep(-1.0, 0.3, input.uv.y) * smoothstep(1.0, 0.65, input.uv.y);
        a = a * edge_x * edge_x * edge_y;
    } else if (kind == 5) {
        // Crisp V-wing soaring bird silhouette
        let ax = abs(input.uv.x);
        let wing_y = ax * 0.45 - 0.15;
        let thick = mix(0.24, 0.08, ax);
        if (abs(input.uv.y - wing_y) > thick) { discard; }
    } else {
        discard;
    }

    if (a < 0.005) {
        discard;
    }
    var out = vec4<f32>(input.color.rgb, a);
    @if(TONEMAP_IN_SHADER)
    out = tone_mapping(out, view_bindings::view.color_grading);
    return out;
}
