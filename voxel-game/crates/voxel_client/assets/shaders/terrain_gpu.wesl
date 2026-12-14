// GPU-driven CDLOD 1km x 1km island terrain shader:
//   - Displaces a 32x32 patch grid in the vertex shader from a 1025x1025 R32Float heightmap
//   - Smooth CDLOD vertex morphing toward the next coarser level (zero T-junctions)
//   - Triplanar texture projection + height-blended 6-material splatting
//   - Distance-faded Parallax Occlusion Mapping (POM) for 3D micro-relief up close
//   - Identical CSM shadows, GGX specular, cloud shadows, caustics, puddles,
//     height-mist fog, ground fog, Mie in-scatter & AgX tonemapping as `voxel_light.wesl`.

import bevy_pbr::render::mesh_functions::get_world_from_local;
import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::render::shadows::fetch_directional_shadow;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct TerrainGpuMaterial {
    sun_color: vec4<f32>,
    torch_color: vec4<f32>,
    min_ambient: f32,
    fog_start: f32,
    fog_end: f32,
    fog_color: vec4<f32>,
    detail_fade_start: f32,
    detail_fade_end: f32,
    cloud_sun: vec4<f32>,
    cloud_wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sky_zenith: vec4<f32>,
    ground_bounce: vec4<f32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
    params2: vec4<f32>,
    terrain_params: vec4<f32>,
    cam_pos: vec4<f32>,
    map_params: vec4<f32>,
    cdlod_params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: TerrainGpuMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var height_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var normal_ao_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var normal_ao_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var block_atlas: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var block_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var cloud_noise: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var cloud_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(8) var block_pbr_atlas: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(9) var pbr_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
};

fn sample_height_bilinear(xz: vec2<f32>) -> f32 {
    let half_ext = material.map_params.x;
    let max_coord = half_ext * 2.0;
    let max_idx = i32(material.map_params.y) - 2;
    let fx = clamp(xz.x + half_ext, 0.0, max_coord);
    let fz = clamp(xz.y + half_ext, 0.0, max_coord);
    let ix0 = min(i32(floor(fx)), max_idx);
    let iz0 = min(i32(floor(fz)), max_idx);
    let tx = fx - f32(ix0);
    let tz = fz - f32(iz0);
    let h00 = textureLoad(height_tex, vec2<i32>(ix0, iz0), 0).r;
    let h10 = textureLoad(height_tex, vec2<i32>(ix0 + 1, iz0), 0).r;
    let h01 = textureLoad(height_tex, vec2<i32>(ix0, iz0 + 1), 0).r;
    let h11 = textureLoad(height_tex, vec2<i32>(ix0 + 1, iz0 + 1), 0).r;
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    let wfl = get_world_from_local(vertex.instance_index);
    let origin_xz = vec2<f32>(wfl[3].x, wfl[3].z);
    let lod_f = round(wfl[3].y);
    let patch_size = wfl[0].x;
    let grid_dim = material.cdlod_params.x;
    let max_lod = material.cdlod_params.y;

    var xz = origin_xz + vertex.position.xz * patch_size;
    if (lod_f < max_lod - 0.5) {
        let range_l = material.cam_pos.w * exp2(lod_f);
        let morph_start = range_l * 0.65;
        let morph_end = range_l * 0.98;
        let dist_xz = length(xz - material.cam_pos.xz);
        let morph = clamp((dist_xz - morph_start) / max(morph_end - morph_start, 0.001), 0.0, 1.0);
        let ix = i32(round(vertex.position.x * grid_dim));
        let iz = i32(round(vertex.position.z * grid_dim));
        let odd = vec2<f32>(f32(ix & 1), f32(iz & 1));
        xz -= odd * (patch_size / grid_dim) * morph;
    }

    let h = sample_height_bilinear(xz);
    let wp = vec3<f32>(xz.x, h, xz.y);

    var out: VertexOutput;
    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(wp, 1.0);
    out.world_position = wp;
    return out;
}

struct FragmentInput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) world_position: vec3<f32>,
};

fn cloud_shadow(world_xz: vec2<f32>, sun_elev: f32) -> f32 {
    let drift = material.cloud_wind.xy;
    let coverage = material.cloud_wind.z;
    let h_proj = min(320.0 / max(sun_elev, 0.15), 900.0);
    let p = world_xz + drift + material.cloud_sun.xz * h_proj;
    let puff = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift) * 0.0007, 0.0).r;
    let billow = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 1.7) * 0.0016, 0.0).b;
    let wisp = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 2.6) * 0.0030, 0.0).g;
    let erosion = textureSampleLevel(cloud_noise, cloud_sampler, (p + drift * 1.2) * 0.0011, 0.0).a;
    var d = puff * 0.50 + billow * 0.30 + wisp * 0.20;
    d = d * mix(0.55, 1.0, erosion) - (1.0 - coverage);
    let cover = smoothstep(0.0, 0.28, d);
    return mix(1.0, 0.72, cover * material.cloud_sun.w);
}

fn sample_layer_height(uv: vec2<f32>, layer: i32) -> f32 {
    let col = textureSampleLevel(block_atlas, pbr_sampler, uv, layer, 0.0).rgb;
    let pbr = textureSampleLevel(block_pbr_atlas, pbr_sampler, uv, layer, 0.0);
    let lum = dot(col, vec3<f32>(0.299, 0.587, 0.114));
    return clamp(lum * 0.65 + (1.0 - pbr.b) * 0.35, 0.0, 1.0);
}

fn pom_uv(uv: vec2<f32>, layer: i32, view_plane: vec2<f32>, view_n: f32, steps_f: f32, depth: f32) -> vec2<f32> {
    let steps = i32(steps_f + 0.5);
    if (steps <= 0 || depth <= 0.0001) {
        return uv;
    }
    let p_dir = (view_plane / max(abs(view_n), 0.35)) * depth;
    let step_uv = p_dir / f32(steps);
    let layer_step = 1.0 / f32(steps);
    var cur_uv = uv;
    var cur_depth = 0.0;
    var cur_h = 1.0 - sample_layer_height(cur_uv, layer);
    var prev_uv = cur_uv;
    var prev_diff = cur_h - cur_depth;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if (cur_depth >= cur_h) {
            break;
        }
        prev_uv = cur_uv;
        prev_diff = cur_h - cur_depth;
        cur_uv = cur_uv - step_uv;
        cur_depth = cur_depth + layer_step;
        cur_h = 1.0 - sample_layer_height(cur_uv, layer);
    }
    let after_diff = cur_h - cur_depth;
    let denom = after_diff - prev_diff;
    let w = select(0.0, clamp(after_diff / denom, 0.0, 1.0), abs(denom) > 1e-5);
    return mix(cur_uv, prev_uv, w);
}

struct TriSample {
    albedo: vec3<f32>,
    normal_ts: vec2<f32>,
    roughness: f32,
    height: f32,
};

fn sample_triplanar(
    world_pos: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    tri_w: vec3<f32>,
    layer: i32,
    scale: f32,
    v: vec3<f32>,
    pom_steps: f32,
    pom_depth: f32,
) -> TriSample {
    var uv_x = world_pos.zy * scale;
    var uv_y = world_pos.xz * scale;
    var uv_z = world_pos.xy * scale;

    if (pom_steps > 0.5 && pom_depth > 0.0001) {
        if (tri_w.y >= tri_w.x && tri_w.y >= tri_w.z) {
            uv_y = pom_uv(uv_y, layer, v.xz, v.y, pom_steps, pom_depth);
        } else if (tri_w.x >= tri_w.z) {
            uv_x = pom_uv(uv_x, layer, v.zy, v.x, pom_steps, pom_depth);
        } else {
            uv_z = pom_uv(uv_z, layer, v.xy, v.z, pom_steps, pom_depth);
        }
    }

    var col = vec3<f32>(0.0);
    var pbr = vec4<f32>(0.0);
    if (tri_w.x > 0.01) {
        let gx_dx = dpx.zy * scale;
        let gx_dy = dpy.zy * scale;
        col += textureSampleGrad(block_atlas, pbr_sampler, uv_x, layer, gx_dx, gx_dy).rgb * tri_w.x;
        pbr += textureSampleGrad(block_pbr_atlas, pbr_sampler, uv_x, layer, gx_dx, gx_dy) * tri_w.x;
    }
    if (tri_w.y > 0.01) {
        let gy_dx = dpx.xz * scale;
        let gy_dy = dpy.xz * scale;
        col += textureSampleGrad(block_atlas, pbr_sampler, uv_y, layer, gy_dx, gy_dy).rgb * tri_w.y;
        pbr += textureSampleGrad(block_pbr_atlas, pbr_sampler, uv_y, layer, gy_dx, gy_dy) * tri_w.y;
    }
    if (tri_w.z > 0.01) {
        let gz_dx = dpx.xy * scale;
        let gz_dy = dpy.xy * scale;
        col += textureSampleGrad(block_atlas, pbr_sampler, uv_z, layer, gz_dx, gz_dy).rgb * tri_w.z;
        pbr += textureSampleGrad(block_pbr_atlas, pbr_sampler, uv_z, layer, gz_dx, gz_dy) * tri_w.z;
    }
    let lum = dot(col, vec3<f32>(0.299, 0.587, 0.114));
    let h = clamp(lum * 0.65 + (1.0 - pbr.b) * 0.35, 0.0, 1.0);
    return TriSample(col, pbr.rg * 2.0 - 1.0, pbr.b, h);
}

@fragment
fn fragment(input: FragmentInput) -> @location(0) vec4<f32> {
    // Compute screen-space derivatives in uniform control flow before early-outs.
    let dpx = dpdx(input.world_position);
    let dpy = dpdy(input.world_position);
    let to_cam = view_bindings::view.world_position.xyz - input.world_position;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-4);

    // Distance fog early-out for far horizon terrain.
    let fog_span = max(material.fog_end - material.fog_start, 0.0001);
    let fog_t0 = clamp((dist - material.fog_start) / fog_span, 0.0, 1.0);
    if (fog_t0 >= 0.999) {
        var fog_out = material.fog_color;
        @if(TONEMAP_IN_SHADER)
        fog_out = tone_mapping(fog_out, view_bindings::view.color_grading);
        return fog_out;
    }

    let half_ext = material.map_params.x;
    let tex_dim = material.map_params.y;
    let na_uv = (input.world_position.xz + half_ext + 0.5) / tex_dim;
    let na = textureSampleLevel(normal_ao_tex, normal_ao_sampler, na_uv, 0.0);
    let n0 = normalize(na.xyz * 2.0 - 1.0);
    let cav_ao = na.a;

    // Slope + elevation -> smooth 6-material weights:
    //   [grass(3), dirt(2), stone(1), cliff_rock(8), sand(9), snow(7)]
    let slope = sqrt(max(1.0 - n0.y * n0.y, 0.0)) / max(n0.y, 0.05);
    let macro_n = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.011, 0.0).r;
    let n_off = (macro_n - 0.5) * 6.0;
    let sea_lvl = material.map_params.z;
    let snow_lvl = material.map_params.w;

    let w_beach = 1.0 - smoothstep(sea_lvl + 1.0, sea_lvl + 3.8 + n_off * 0.35, input.world_position.y);
    let w_scree = smoothstep(0.75, 1.05, slope) * (1.0 - smoothstep(1.15, 1.45, slope)) * (1.0 - w_beach);
    let w_sand = clamp(w_beach + w_scree * 0.55, 0.0, 1.0);

    let w_cliff = smoothstep(0.92, 1.40, slope);
    let w_stone = smoothstep(0.58, 0.96, slope) * (1.0 - w_cliff * 0.75)
        + smoothstep(snow_lvl - 26.0, snow_lvl - 4.0, input.world_position.y) * 0.35;
    let w_snow = smoothstep(snow_lvl - 14.0 + n_off, snow_lvl + 4.0 + n_off, input.world_position.y)
        * (1.0 - smoothstep(0.85, 1.30, slope));
    let w_dirt = smoothstep(0.42, 0.72, slope) * (1.0 - smoothstep(0.80, 1.10, slope))
        * (1.0 - w_beach) * (1.0 - w_snow) * 0.45;
    let w_grass = max(1.0 - clamp(w_sand + w_cliff + w_stone + w_snow + w_dirt, 0.0, 1.0), 0.0);

    let weights = array<f32, 6>(w_grass, w_dirt, w_stone, w_cliff, w_sand, w_snow);
    let layers = array<i32, 6>(3, 2, 1, 8, 9, 7);

    // Triplanar axis blend weights (`pow(|n|, 4)` keeps transitions crisp on slopes).
    let an = abs(n0);
    let tw_raw = pow(an, vec3<f32>(4.0));
    let tri_w = tw_raw / max(tw_raw.x + tw_raw.y + tw_raw.z, 1e-5);

    // POM fades smoothly out over 18..30 m so distant hillsides stay fast & crisp.
    let pom_fade = 1.0 - smoothstep(18.0, 30.0, dist);
    let pom_steps = material.terrain_params.x * step(0.05, pom_fade);
    let pom_depth = material.terrain_params.y * pom_fade;
    let scale = material.terrain_params.z;

    var samples: array<TriSample, 6>;
    var scores = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var max_score = -1.0;
    for (var i: i32 = 0; i < 6; i = i + 1) {
        let w = weights[i];
        if (w > 0.01) {
            let s = sample_triplanar(input.world_position, dpx, dpy, tri_w, layers[i], scale, v, pom_steps, pom_depth);
            samples[i] = s;
            let sc = w + s.height * 0.35;
            scores[i] = sc;
            max_score = max(max_score, sc);
        }
    }

    let blend_depth = max(material.terrain_params.w, 0.05);
    var albedo_rgb = vec3<f32>(0.0);
    var n_ts = vec2<f32>(0.0);
    var rough_sum = 0.0;
    var w_sum = 0.0;
    for (var i: i32 = 0; i < 6; i = i + 1) {
        if (weights[i] > 0.01) {
            let bw = max(scores[i] - (max_score - blend_depth), 0.0);
            if (bw > 0.0) {
                albedo_rgb += samples[i].albedo * bw;
                n_ts += samples[i].normal_ts * bw;
                rough_sum += samples[i].roughness * bw;
                w_sum += bw;
            }
        }
    }
    if (w_sum > 1e-5) {
        albedo_rgb /= w_sum;
        n_ts /= w_sum;
        rough_sum /= w_sum;
    } else {
        albedo_rgb = vec3<f32>(0.35, 0.50, 0.25);
        rough_sum = 0.85;
    }

    // Distance fade for micro-detail normal perturbation.
    let detail_span = max(material.detail_fade_end - material.detail_fade_start, 0.0001);
    let detail_t = clamp((dist - material.detail_fade_start) / detail_span, 0.0, 1.0);
    let bump_gain = material.params1.z * (1.0 - detail_t * 0.85);
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n0.y) > 0.92);
    let t_vec = normalize(cross(up_ref, n0));
    let b_vec = cross(n0, t_vec);
    var n = normalize(n0 + (t_vec * n_ts.x + b_vec * n_ts.y) * 0.42 * bump_gain);

    // Wetness + shoreline dampness + macro tonal variation.
    let sky_exposed = smoothstep(0.35, 0.75, n0.y);
    let sea_y = sea_lvl + 0.85;
    let shore_wet = select(
        0.0,
        (1.0 - smoothstep(sea_y + 0.1, sea_y + 2.6, input.world_position.y))
            * smoothstep(sea_y - 0.5, sea_y + 0.1, input.world_position.y),
        material.fog_start < 1e8,
    );
    let wet = max(material.params0.z * sky_exposed, shore_wet * 0.72);
    var roughness = clamp(mix(rough_sum, 0.14, wet), 0.05, 1.0);
    let tn = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.014, 0.0).r;
    let tone_var = mix(0.92, 1.07, tn);
    albedo_rgb = albedo_rgb * tone_var * mix(1.0, 0.79, wet);

    // Rain puddles on flat sky-exposed ground.
    var puddle = 0.0;
    let puddle_level = material.params2.x;
    if (puddle_level > 0.005 && sky_exposed > 0.01 && dist < 140.0) {
        let p_n1 = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.055, 0.0).r;
        let p_n2 = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.14 + vec2<f32>(0.37, 0.71), 0.0).g;
        let p_val = p_n1 * 0.70 + p_n2 * 0.30;
        let thresh = mix(0.95, 0.56, puddle_level);
        let p_dist = 1.0 - smoothstep(85.0, 140.0, dist);
        puddle = smoothstep(thresh, thresh + 0.08, p_val)
            * smoothstep(0.0, 0.15, puddle_level)
            * p_dist
            * sky_exposed;
        if (puddle > 0.005) {
            n = normalize(mix(n, n0, puddle * 0.92));
            roughness = mix(roughness, 0.03, puddle);
            albedo_rgb = albedo_rgb * mix(1.0, 0.76, puddle);
        }
    }

    // Cloud shadows.
    var cloud_shade = 1.0;
    if (material.cloud_sun.w > 0.0 && material.cloud_sun.y > 0.05) {
        cloud_shade = cloud_shadow(input.world_position.xz, material.cloud_sun.y);
    }

    let ao_eff = mix(cav_ao, 1.0, detail_t * 0.35);
    let l = material.sun_dir.xyz;
    let ndotl = dot(n0, l);

    // Cascaded directional shadow map.
    var shadow = 1.0;
    let shadow_max = material.ground_bounce.w;
    let shadow_fade = select(
        0.0,
        1.0 - smoothstep(shadow_max * 0.80, shadow_max, dist),
        shadow_max > 0.0,
    );
    if (material.sun_dir.w > 0.0 && ndotl > 0.0 && shadow_fade > 0.001) {
        let view_z = dot(vec4<f32>(
            view_bindings::view.view_from_world[0].z,
            view_bindings::view.view_from_world[1].z,
            view_bindings::view.view_from_world[2].z,
            view_bindings::view.view_from_world[3].z,
        ), vec4<f32>(input.world_position, 1.0));
        let s = fetch_directional_shadow(
            0u,
            vec4<f32>(input.world_position, 1.0),
            n0,
            view_z,
            input.frag_coord.xy,
        );
        shadow = mix(1.0, s, material.sun_dir.w * shadow_fade);
    }

    // Direct sun/moon diffuse + GGX specular.
    var lit = vec3<f32>(material.min_ambient);
    var spec_light = vec3<f32>(0.0);
    if (ndotl > 0.0) {
        let sun = material.sun_color.rgb * material.params1.w;
        let ndotl_n = max(dot(n, l), 0.0);
        lit += sun * mix(ndotl, ndotl_n, 0.55) * shadow * cloud_shade * ao_eff;
        let spec_gain = material.params1.y * shadow * cloud_shade * (1.0 - detail_t * 0.85);
        if (spec_gain > 0.001) {
            let hv = normalize(l + v);
            let ndoth = max(dot(n, hv), 0.0);
            let ndotv = max(dot(n, v), 0.05);
            let a = roughness * roughness;
            let a2 = a * a;
            let dh = ndoth * ndoth * (a2 - 1.0) + 1.0;
            let d = a2 / max(3.14159265 * dh * dh, 1e-6);
            let f = 0.04 + 0.96 * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
            let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
            let g_v = ndotv / (ndotv * (1.0 - k) + k);
            let g_l = ndotl / (ndotl * (1.0 - k) + k);
            let spec = (d * f * g_v * g_l) / max(4.0 * ndotv, 0.1);
            spec_light = sun * min(spec, 1.5) * spec_gain * ao_eff;
        }
    }

    let hemi = mix(material.ground_bounce.rgb, material.sky_zenith.rgb, n0.y * 0.5 + 0.5);
    let indirect = hemi * cloud_shade * ao_eff;
    var surface_rgb = albedo_rgb * (lit + indirect) + spec_light;

    // Shallow underwater caustics.
    if (material.fog_start < 1e8 && input.world_position.y < sea_y && n0.y > 0.2 && dist < 110.0) {
        let sub_d = sea_y - input.world_position.y;
        if (sub_d < 12.0) {
            let drift = material.cloud_wind.xy * 0.004;
            let c1 = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.11 + drift, 0.0).g;
            let c2 = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.16 - drift * 1.3 + vec2<f32>(0.41, 0.23), 0.0).b;
            let caust = pow(clamp(c1 * c2 * 2.2, 0.0, 1.0), 2.4);
            let depth_w = exp(-sub_d * 0.18) * smoothstep(0.0, 0.35, sub_d);
            let dist_w = 1.0 - smoothstep(65.0, 110.0, dist);
            surface_rgb = surface_rgb + material.sun_color.rgb * vec3<f32>(0.65, 0.95, 1.0)
                * caust * depth_w * dist_w * 0.55;
        }
    }
    if (puddle > 0.005) {
        let nv_p = max(dot(n, v), 0.0);
        let f_puddle = clamp(0.03 + 0.97 * pow(1.0 - nv_p, 5.0), 0.0, 1.0);
        let puddle_sky = mix(material.fog_color.rgb, material.sky_zenith.rgb * 2.2, 0.40);
        surface_rgb = mix(surface_rgb, puddle_sky, puddle * f_puddle * 0.62);
    }

    var color = vec4<f32>(surface_rgb, 1.0);

    // Height-mist distance fog + ground fog + Mie in-scatter.
    let mist = exp(-max(input.world_position.y - material.params1.x, 0.0) * material.params0.x);
    let fog_t = fog_t0 * mix(0.55, 1.0, mist);
    color = mix(color, material.fog_color, fog_t);

    if (material.params2.y > 0.001 && material.fog_start < 1e8) {
        let damp = clamp(material.params0.z * 1.4, 0.0, 1.0);
        let near_start = mix(75.0, 20.0, damp);
        let near_end = mix(220.0, 120.0, damp);
        let gf_d = smoothstep(near_start, near_end, dist);
        if (gf_d > 0.001) {
            let gf_h = exp(-max(input.world_position.y - material.params2.z, 0.0) * 0.11);
            let gf_wisp = textureSampleLevel(
                cloud_noise,
                cloud_sampler,
                input.world_position.xz * 0.008 + material.cloud_wind.xy * 0.00035,
                0.0,
            ).r;
            let gf = clamp(gf_h * gf_d * material.params2.y * (0.72 + 0.28 * gf_wisp), 0.0, 0.38);
            color = mix(color, material.fog_color, gf);
        }
    }

    let sun_align = max(dot(-v, l), 0.0);
    let mie = pow(sun_align, 9.0) * material.params0.y * fog_t;
    color = vec4<f32>(color.rgb + material.sun_color.rgb * mie, color.a);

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
