// Depth/shadow prepass for the GPU-driven CDLOD terrain material.
//
// Displaces vertices with the exact same bilinear heightmap lookup and CDLOD
// morphing as `terrain_gpu.wesl` (using `material.cam_pos` so shadow cascades
// match the main camera pass bit-for-bit).

import bevy_pbr::render::mesh_functions::get_world_from_local;
import bevy_pbr::render::mesh_view_bindings as view_bindings;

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

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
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
fn vertex(vertex: Vertex) -> @builtin(position) vec4<f32> {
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
    var pos = view_bindings::view.clip_from_world * vec4<f32>(wp, 1.0);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    pos.z = min(pos.z, 1.0);
    return pos;
}
