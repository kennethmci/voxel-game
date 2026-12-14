// GPU-driven camera-following grass tufts for the 1km x 1km island.
//
// One static mesh, one draw call, zero CPU per-frame work. Each crossed-quad
// tuft snaps to a world-space grid around the camera, reads exact height and
// normal/AO from the terrain textures, culls beaches/cliffs/snow/water, fades
// smoothly at the radius edge, sways in the wind, and samples the 16x16
// alpha-cutout grass sprites (`veg_sprites` layers 0..=3).

import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::render::shadows::fetch_directional_shadow;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct GpuGrassMaterial {
    sun_color: vec4<f32>,
    fog_color: vec4<f32>,
    sun_dir: vec4<f32>,
    sky_zenith: vec4<f32>,
    ground_bounce: vec4<f32>,
    // xyz = camera world pos, w = elapsed seconds
    cam_pos: vec4<f32>,
    // xy = wind dir XZ, z = wind strength, w = min_ambient
    wind: vec4<f32>,
    // x = fog_start, y = fog_end, z = ground_fog_density, w = ground_fog_base_y
    fog_params: vec4<f32>,
    // x = spacing, y = radius, z = density, w = wetness
    grass_params: vec4<f32>,
    // x = TERRAIN_HALF (512), y = HEIGHTMAP_DIM (1025), z = sea_level, w = snow_line_y
    map_params: vec4<f32>,
    cloud_sun: vec4<f32>,
    cloud_wind: vec4<f32>,
    // x = mist_falloff, y = mist_base_y, z = mie_strength, w = sun_direct_gain
    params0: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: GpuGrassMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var height_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var normal_ao_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var normal_ao_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var veg_sprites: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var veg_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var cloud_noise: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var cloud_sampler: sampler;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    // x = local grid ix, y = local grid iz, z = is_top (0 or 1), w = unused
    @location(2) cell_info: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tint_layer: vec4<f32>,
};

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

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
    var out: VertexOutput;
    let spacing = material.grass_params.x;
    let radius = material.grass_params.y;
    let density = material.grass_params.z;

    let cam_cell = floor(material.cam_pos.xz / spacing);
    let world_cell = cam_cell + vertex.cell_info.xy;

    let r0 = hash21(world_cell);
    let r1 = hash21(world_cell + vec2<f32>(17.3, 41.7));
    let r2 = hash21(world_cell + vec2<f32>(73.1, 19.9));
    let r3 = hash21(world_cell + vec2<f32>(37.7, 91.3));
    let r4 = hash21(world_cell + vec2<f32>(113.5, 53.1));

    let xz = (world_cell + vec2<f32>(0.12 + r0 * 0.76, 0.12 + r1 * 0.76)) * spacing;
    let dist_xz = length(xz - material.cam_pos.xz);

    let half_ext = material.map_params.x;
    let in_map = abs(xz.x) <= half_ext - 2.0 && abs(xz.y) <= half_ext - 2.0;

    if (!in_map || dist_xz > radius || r2 >= density) {
        out.clip_position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_position = vec3<f32>(0.0);
        out.normal = vec3<f32>(0.0, 1.0, 0.0);
        out.uv = vertex.uv;
        out.tint_layer = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        return out;
    }

    let na_uv = (xz + half_ext + 0.5) / material.map_params.y;
    let na = textureSampleLevel(normal_ao_tex, normal_ao_sampler, na_uv, 0.0);
    let n0 = normalize(na.xyz * 2.0 - 1.0);
    let cav_ao = na.a;

    let h = sample_height_bilinear(xz);
    let sea_lvl = material.map_params.z;
    let snow_lvl = material.map_params.w;

    // Meadow clump mask from cloud noise so grass forms natural patches.
    let clump = textureSampleLevel(cloud_noise, cloud_sampler, xz * 0.018, 0.0).r;
    let shrink = 1.0 - smoothstep(radius * 0.68, radius, dist_xz);

    if (h <= sea_lvl + 2.6 || h >= snow_lvl - 14.0 || n0.y < 0.85 || clump < 0.24 || shrink <= 0.01) {
        out.clip_position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_position = vec3<f32>(0.0);
        out.normal = n0;
        out.uv = vertex.uv;
        out.tint_layer = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        return out;
    }

    let yaw = r3 * 6.2831853;
    let cs = cos(yaw);
    let sn = sin(yaw);
    let w_scale = 0.72 + 0.45 * r4;
    let h_scale = (0.58 + 0.46 * fract(r3 * 17.3)) * shrink;

    let lx = (vertex.position.x * cs - vertex.position.z * sn) * w_scale;
    let lz = (vertex.position.x * sn + vertex.position.z * cs) * w_scale;
    let ly = vertex.position.y * h_scale - 0.08;

    var wp = vec3<f32>(xz.x + lx, h + ly, xz.y + lz);
    let sway_w = vertex.cell_info.z;
    let phase = dot(wp.xz, vec2<f32>(0.22, 0.17))
        + material.cam_pos.w * (2.0 + material.wind.z * 2.8);
    let amp = (0.05 + 0.13 * material.wind.z) * sin(phase);
    wp.x += material.wind.x * amp * sway_w;
    wp.z += material.wind.y * amp * sway_w;

    // Color match with underlying grass terrain + subtle per-tuft variation.
    let tn = textureSampleLevel(cloud_noise, cloud_sampler, xz * 0.014, 0.0).r;
    let tone = mix(0.84, 1.12, tn) * (0.85 + 0.25 * r4) * cav_ao;
    let tint = vec3<f32>(0.92 * tone, 1.02 * tone, 0.82 * tone);
    let layer = floor(fract(r2 * 13.7 + r4 * 5.3) * 4.0);

    out.clip_position = view_bindings::view.clip_from_world * vec4<f32>(wp, 1.0);
    out.world_position = wp;
    out.normal = n0;
    out.uv = vertex.uv;
    out.tint_layer = vec4<f32>(tint, layer);
    return out;
}

struct FragmentInput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tint_layer: vec4<f32>,
};

@fragment
fn fragment(input: FragmentInput) -> @location(0) vec4<f32> {
    let layer = clamp(i32(input.tint_layer.w + 0.5), 0, 3);
    let tex = textureSampleLevel(veg_sprites, veg_sampler, input.uv, layer, 0.0);
    if (tex.a < 0.5) {
        discard;
    }
    let wet = material.grass_params.w;
    let albedo_rgb = tex.rgb * input.tint_layer.rgb * mix(1.0, 0.80, wet);

    let n = normalize(input.normal);
    let cam = view_bindings::view.world_position.xyz;
    let dist = distance(input.world_position, cam);
    let v = (cam - input.world_position) / max(dist, 1e-4);
    let l = material.sun_dir.xyz;
    let ndotl = max(dot(n, l), 0.0);

    var shadow = 1.0;
    if (material.sun_dir.w > 0.0 && ndotl > 0.0) {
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

    var lit = vec3<f32>(material.wind.w);
    let sun = material.sun_color.rgb * 0.80;
    lit += sun * ndotl * shadow;
    let trans = pow(max(dot(-v, l), 0.0), 4.0) * 0.25 * shadow;
    lit += sun * trans;

    let hemi = mix(material.ground_bounce.rgb, material.sky_zenith.rgb, n.y * 0.5 + 0.5);
    var color = vec4<f32>(albedo_rgb * (lit + hemi), 1.0);

    let fog_span = max(material.fog_params.y - material.fog_params.x, 0.0001);
    let fog_t0 = clamp((dist - material.fog_params.x) / fog_span, 0.0, 1.0);
    let mist = exp(-max(input.world_position.y - material.params0.y, 0.0) * material.params0.x);
    let fog_t = fog_t0 * mix(0.65, 1.0, mist);
    color = mix(color, material.fog_color, fog_t);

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
