// Dual-channel voxel light material — hybrid baked-GI + real-time PBR.
//
// Per-vertex light arrives in ATTRIBUTE_COLOR: r = skylight * ao,
// g = blocklight * ao, b = the face's raw directional shade, a = ao
// (`0.45..=1.0`, `1.0` on unoccluded and coarse-LOD vertices). Block identity
// is a custom float attribute that indexes a 2D texture array, one 16x16 layer
// per block id, so UVs above 1.0 keep tiling with Repeat addressing instead of
// being packed into an atlas. A companion PBR array carries per-texel normal
// perturbation (RG), roughness (B) and an emissive mask (A).
//
// The baked voxel channels act as global illumination (sky visibility + warm
// emitter bounce + contact AO); on top of that this shader evaluates a direct
// sun/moon term with Bevy's cascaded shadow map (`fetch_directional_shadow`),
// a GGX specular highlight, hemisphere sky bounce, HDR emissive (feeding
// bloom), height-aware aerial perspective, and forward Mie sun in-scatter.

import bevy_pbr::render::mesh_functions::{get_world_from_local, mesh_position_local_to_clip};
import bevy_pbr::render::mesh_view_bindings as view_bindings;
import bevy_pbr::render::shadows::fetch_directional_shadow;

@if(DISTANCE_FOG)
import bevy_pbr::render::pbr_functions::apply_fog;

@if(TONEMAP_IN_SHADER)
import bevy_core_pipeline::tonemapping::tone_mapping;

struct VoxelLightMaterial {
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
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: VoxelLightMaterial;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var block_atlas: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var block_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var cloud_noise: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var cloud_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var block_pbr_atlas: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(8) var pbr_sampler: sampler;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) light: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) block: f32,
    @location(4) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) block: f32,
    @location(3) world_position: vec3<f32>,
    @location(4) normal: vec3<f32>,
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
    // Chunk transforms are pure translations, but transform the direction
    // anyway so any future rotation stays correct.
    out.normal = normalize((world_from_local * vec4<f32>(vertex.normal, 0.0)).xyz);
    out.light = vertex.light;
    out.uv = vertex.uv;
    // Every vertex of a quad carries the same block id, so interpolation is a
    // no-op and the layer index is exact in the fragment.
    out.block = vertex.block;
    return out;
}

struct FragmentInput {
    @builtin(position) frag_coord: vec4<f32>,
    @location(0) light: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) block: f32,
    @location(3) world_position: vec3<f32>,
    @location(4) normal: vec3<f32>,
};

// Cloud-shadow projection: sample the same density field `clouds.wesl`
// marches (keep these constants in sync!), offset along the sun slant so the
// shadow lands under the cloud that casts it. Returns a 0.72..1.0 multiplier.
fn cloud_shadow(world_xz: vec2<f32>, sun_elev: f32) -> f32 {
    let drift = material.cloud_wind.xy;
    let coverage = material.cloud_wind.z;
    // Distance up to the slab mid-plane, projected horizontally along the sun.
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

// Reconstruct an orthonormal tangent basis around an axis-aligned face normal
// (the classic two-divide construction) and map a tangent-space normal into
// world space. Voxel faces are axis-aligned, so no tangent vertex attribute
// is needed.
fn tangent_to_world(n: vec3<f32>, nt: vec3<f32>) -> vec3<f32> {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = vec3<f32>(b, sign + n.y * n.y * a, -sign * n.y);
    return normalize(t * nt.x + bt * nt.y + n * nt.z);
}

@fragment
fn fragment(input: FragmentInput) -> @location(0) vec4<f32> {
    let layer = i32(input.block + 0.5);
    let albedo = textureSample(block_atlas, block_sampler, input.uv, layer);
    let pbr = textureSample(block_pbr_atlas, pbr_sampler, input.uv, layer);
    let dist = distance(input.world_position, view_bindings::view.world_position.xyz);

    // Distance-fade micro-scale shading before the Lod0 -> Lod1 seam so coarse
    // and fine geometry meet with identical brightness and riser contrast at
    // every altitude:
    //  * `ao` (stored in `light.a`) smoothly un-bakes to 1.0 over
    //    `[detail_fade_start, detail_fade_end]`.
    //  * `face_shade` (`light.b`) smoothly pulls toward 1.0 across the same
    //    band and continues softening gently across the outer rings so 4x4 and
    //    8x8 height steps do not read as dark contour stripes.
    //  * normal-map perturbation fades out over the same band (and with the
    //    quality gain) so distant LODs never shimmer or sparkle.
    let detail_t = smoothstep(material.detail_fade_start, material.detail_fade_end, dist);
    let far_t = smoothstep(material.detail_fade_end, material.fog_end, dist);
    let ao = clamp(input.light.a, 0.45, 1.0);
    let ao_gain = mix(ao, 1.0, detail_t) / ao;
    let ao_eff = mix(ao, 1.0, detail_t);
    let shade_pull = 0.70 * detail_t + 0.16 * far_t;
    let shade = mix(input.light.b, 1.0, shade_pull);

    let n0 = normalize(input.normal);
    let bump_gain = (1.0 - detail_t) * material.params1.z;
    var n = n0;
    if (bump_gain > 0.001) {
        let nt = normalize(vec3<f32>((pbr.rg * 2.0 - 1.0) * bump_gain, 1.0));
        n = tangent_to_world(n0, nt);
    }

    let cam_to_world = view_bindings::view.world_position.xyz - input.world_position;
    let v = cam_to_world / max(dist, 1e-4);

    // Weather wetness hook (`params0.z`, written by `weather.rs`): faces with
    // a strong baked skylight channel are sky-exposed, so they get slick (low
    // roughness) and visibly darker albedo while rain-soaked, dry cave
    // interiors (skylight < 0.6) stay untouched.
    let sky_exposed = smoothstep(0.6, 0.95, input.light.r) * step(0.5, n0.y);
    let sea_y = material.params2.z - 3.0;
    // Wet shoreline collar: 1.5 blocks above sea_level where lake water meets
    // sand and rock stays subtly damp and darkened.
    let shore_wet = select(
        0.0,
        smoothstep(sea_y + 1.6, sea_y + 0.05, input.world_position.y)
            * smoothstep(sea_y - 0.5, sea_y + 0.1, input.world_position.y),
        material.fog_start < 1e8,
    );
    let wet = max(material.params0.z * sky_exposed, shore_wet * 0.72);
    var roughness = clamp(mix(pbr.b, 0.14, wet), 0.05, 1.0);
    // World-space tonal micro-variation breaks up large uniform hillsides.
    var tone_var = 1.0;
    if (material.fog_start < 1e8) {
        let tn = textureSampleLevel(cloud_noise, cloud_sampler, input.world_position.xz * 0.014, 0.0).r;
        tone_var = mix(0.92, 1.07, tn);
    }
    var albedo_rgb = albedo.rgb * tone_var * mix(1.0, 0.79, wet);

    // Subtle rain puddles (`params2.x`): form on sky-exposed flat ground during
    // rain and physically shrink inward over 20s after rain stops by raising
    // the noise threshold as `puddle_level` decays toward 0.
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

    // Linear distance fog factor computed early so fully fogged horizon
    // fragments can skip cloud shadows and shadow-map lookups.
    let fog_span = max(material.fog_end - material.fog_start, 0.0001);
    let fog_t0 = clamp((dist - material.fog_start) / fog_span, 0.0, 1.0);

    // Drifting cloud shadows mute the skylight channel (strength 0, low sun,
    // or fully fogged horizon disables the 4-tap noise sample entirely).
    var cloud_shade = 1.0;
    if (material.cloud_sun.w > 0.0 && material.cloud_sun.y > 0.05 && fog_t0 < 0.999) {
        cloud_shade = cloud_shadow(input.world_position.xz, material.cloud_sun.y);
    }

    // The baked skylight gates the direct term so deep caves and interiors
    // never catch shadow-map edge light beyond the cascade range.
    let sky_gate = smoothstep(0.0, 0.25, input.light.r);

    let l = material.sun_dir.xyz;
    let ndotl = dot(n0, l);

    // Real-time cascaded sun/moon shadow (Bevy's directional shadow map,
    // light 0). Skipped completely on back-faces, caves, and fragments beyond
    // the active cascade range, and smoothly faded over the outer 20% of the
    // cascade so mountain shadows never terminate in a hard cutoff line.
    var shadow = 1.0;
    let shadow_max = material.ground_bounce.w;
    let shadow_fade = select(
        0.0,
        1.0 - smoothstep(shadow_max * 0.80, shadow_max, dist),
        shadow_max > 0.0,
    );
    if (material.sun_dir.w > 0.0 && ndotl > 0.0 && sky_gate > 0.001 && shadow_fade > 0.001) {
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

    // Direct sun/moon: lambert diffuse + energy-conserving GGX specular
    // (dielectric F0 = 0.04, Schlick-GGX geometry term with `ndotl` cancelled
    // out of the denominator so grazing angles never blow out). Specular is
    // kept separate from `albedo_rgb` so grass/wood don't get neon-tinted
    // specular spikes.
    var lit = vec3<f32>(material.min_ambient);
    var spec_light = vec3<f32>(0.0);
    if (ndotl > 0.0 && sky_gate > 0.001) {
        let sun = material.sun_color.rgb * material.params1.w;
        // Micro-relief subtly modulates diffuse so bump detail reads cleanly
        // without relying on glare.
        let ndotl_n = max(dot(n, l), 0.0);
        lit += sun * mix(ndotl, ndotl_n, 0.5) * shadow * sky_gate * cloud_shade * ao_eff;
        let spec_gain = material.params1.y * shadow * sky_gate * cloud_shade * (1.0 - detail_t * 0.85);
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

    // Indirect: hemisphere sky bounce scaled by the baked skylight channel
    // (our sky-visibility GI), keeping the face-shade distance fade so coarse
    // LODs meet Lod0 seamlessly.
    let hemi = mix(material.ground_bounce.rgb, material.sky_zenith.rgb, n0.y * 0.5 + 0.5);
    let indirect = input.light.r * hemi * cloud_shade * ao_gain * shade;

    // Warm local blocklight with a slightly nonlinear falloff near lanterns,
    // plus HDR emissive so bloom wraps lanterns/glowstone in a soft halo.
    let block_term = material.torch_color.rgb * pow(input.light.g, 1.15) * ao_gain;
    let emissive = albedo_rgb * pbr.a * material.params0.w;

    var surface_rgb = albedo_rgb * (lit + indirect + block_term) + spec_light + emissive;
    // Animated shallow underwater caustics on submerged lakebeds/sand.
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
                * caust * depth_w * dist_w * sky_gate * 0.55;
        }
    }
    if (puddle > 0.005) {
        // Subtle glassy sky reflection in standing puddles (Schlick Fresnel).
        let nv_p = max(dot(n, v), 0.0);
        let f_puddle = clamp(0.03 + 0.97 * pow(1.0 - nv_p, 5.0), 0.0, 1.0);
        let puddle_sky = mix(material.fog_color.rgb, material.sky_zenith.rgb * 2.2, 0.40);
        surface_rgb = mix(surface_rgb, puddle_sky, puddle * f_puddle * 0.62);
    }
    var color = vec4<f32>(surface_rgb, albedo.a);

    // Material-owned linear distance fog blended with a height-exponential
    // mist: valleys hold atmospheric haze while mountain peaks stay crisp.
    // `fog_start >= fog_end` (or absurdly large values) disables the blend.
    let mist = exp(-max(input.world_position.y - material.params1.x, 0.0) * material.params0.x);
    let fog_t = fog_t0 * mix(0.55, 1.0, mist);
    color = mix(color, material.fog_color, fog_t);

    // Subtle low-altitude ground fog (`params2.y` density, `params2.z` base Y):
    // stays completely clear near the player in Clear weather (starts past
    // 75 blocks) and pools softly in distant valleys/lakes; creeps closer when
    // wet/rainy (`params0.z`). Disabled when distance fog is off (`fog_start >= 1e8`).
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

    // Forward Mie in-scatter: a subtle glow when looking toward the sun/moon
    // through the haze — cinematic backlit atmosphere in the distance band.
    let sun_align = max(dot(-v, l), 0.0);
    let mie = pow(sun_align, 9.0) * material.params0.y * fog_t;
    color = vec4<f32>(color.rgb + mie * material.sun_color.rgb, color.a);

    // Subtle volumetric god rays (`params2.w` strength): raymarch Bevy's
    // cascaded shadow map along the view ray when looking toward a low sun
    // dipping behind hills or tree edges. Strictly gated so looking away from
    // the sun or running on Low quality skips the loop with zero cost.
    let ray_strength = material.params2.w;
    let low_sun = smoothstep(-0.01, 0.07, l.y) * (0.35 + 0.65 * (1.0 - smoothstep(0.16, 0.65, l.y)));
    if (ray_strength > 0.001 && material.sun_dir.w > 0.0 && material.fog_start < 1e8
        && sun_align > 0.20 && low_sun > 0.01 && shadow_max > 0.0) {
        let march_dist = min(dist, min(shadow_max * 0.75, 200.0));
        if (march_dist > 4.0) {
            let steps = select(8, 14, ray_strength > 0.26);
            let jitter = fract(52.9829189 * fract(dot(input.frag_coord.xy, vec2<f32>(0.06711056, 0.00583715))));
            let cam_pos = view_bindings::view.world_position.xyz;
            let ray_dir = -v;
            var lit_air = 0.0;
            for (var i: i32 = 0; i < steps; i = i + 1) {
                let frac = (f32(i) + jitter) / f32(steps);
                let sample_pos = cam_pos + ray_dir * (march_dist * frac);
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
                    input.frag_coord.xy,
                );
                let alt_w = 0.65 + 0.35 * exp(-max(sample_pos.y - material.params2.z, 0.0) * 0.03);
                lit_air += s * alt_w;
            }
            let shaft = lit_air / f32(steps);
            let phase = pow(sun_align, 4.0) * 0.55 + pow(sun_align, 14.0) * 0.65;
            let dist_w = smoothstep(4.0, 45.0, march_dist);
            let beam = shaft * phase * low_sun * dist_w * ray_strength * material.sun_dir.w;
            color = vec4<f32>(color.rgb + material.sun_color.rgb * beam * 1.45, color.a);
        }
    }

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
