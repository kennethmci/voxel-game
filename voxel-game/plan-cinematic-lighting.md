# Plan: Cinematic / Hyper-Real Lighting & Post-Processing Effects

## 1. Goal & Scope

Elevate the rendering pipeline from flat unlit vertex-tinted quads to a cohesive, filmic, hyper-real lighting experience — **while preserving `voxel_core`'s Bevy-free dual-channel skylight/blocklight architecture and fast async meshing**.

### Key visual pillars
1. **Real-time Cascaded Directional Shadows (CSM)**: crisp, angled sun/moon shadows cast by mountains, cliffs, overhangs, and structures (replacing the flat static `face_shade` look with dynamic depth).
2. **Surface Micro-Detail & Physically Inspired Shading (Cook-Torrance BRDF)**: restore vertex normals to `VoxelLightMaterial`, add a procedural material-property texture array (roughness, metallic, bump/normal perturbation, emissive mask per `block_id`), and compute directional diffuse + specular highlights + hemisphere bounce light + Fresnel rim.
3. **Atmospheric Scattering & Volumetric Sun Shafts (God Rays)**: height-aware aerial perspective + directional Mie in-scattering toward the sun in `voxel_light.wesl`, plus an optional lightweight screen-space radial sun-shaft / volumetric fog pass.
4. **Filmic Post-Processing Stack**: HDR camera (`Camera3d` + `Hdr`), soft physical `Bloom` (making lanterns, glowstone, sun disc, and specular glints glow cinematically), `Tonemapping::AgX` (or `TonyMcMapFace`), subtle `ColorGrading` / exposure adaptation, and `ScreenSpaceAmbientOcclusion` (or enhanced multi-scale voxel AO).

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `voxel_core::mesher` already computes `MeshVertex::normal` for every vertex, and `world_sync::to_bevy_mesh` currently drops normals because `VoxelLightMaterial::specialize` only binds `POSITION(0), COLOR(1), UV_0(2), ATTRIBUTE_BLOCK(3)`.
- `VoxelLightMaterial::enable_prepass()` returns `false`, opting chunks out of Bevy's depth/normal prepass and shadow map rendering.
- `Cargo.toml` already includes `bevy_pbr`, `bevy_post_process`, `bevy_anti_alias`, and `tonemapping_luts`.
- `lighting.rs` computes smooth 4-bit skylight & blocklight in `voxel_core` — this acts as our **baked global illumination (GI) & sky visibility**, which pairs brilliantly with real-time sun shadows!

### Hooks for other plans
- **Day-Night & Clouds (`plan-day-night-clouds.md`)**: supplies `AtmosphereState::sun_dir`, `sun_color`, `horizon_color`, `zenith_color`. If `plan-day-night-clouds.md` is not yet implemented, read sun direction from the `DirectionalLight`'s `Transform` and `DayNight`.
- **Water (`plan-water-volumes.md`)**: shares the same `sun_dir`, `fog`, and HDR bloom pipeline; water specular glints naturally trigger bloom.
- **Rain & Weather (`plan-rain-weather.md`)**: exposes a `wetness: f32` uniform (`0.0..1.0`) in `VoxelLightMaterial` that darkens albedo slightly and drops surface roughness on sky-exposed faces (`light.r > 0.5 && normal.y > 0.5`) so wet stone and grass gleam realistically in rain.

---

## 3. Architecture & Data Flow

```
voxel_core (UNCHANGED dependency rules — zero Bevy):
  - skylight (0..15)  = indirect sky visibility / cavity GI
  - blocklight (0..15)= warm local emissive GI (lanterns, glowstone)
  - AO (0.45..1.0)    = micro-voxel contact occlusion
  - MeshVertex::normal = geometric face normal (now forwarded to Bevy Mesh!)

voxel_client (Bevy 0.20 HDR + Shadow Pipeline):
  1. Depth / Shadow Pass:
     - DirectionalLight with shadows_enabled = true + CascadeShadowConfigBuilder
     - VoxelLightMaterial::enable_prepass() = true (custom minimal shadow/prepass vertex shader or standard prepass)
     - Only Lod0 + Lod1 cast shadows (Lod2/Lod3 disable NotShadowCaster to keep shadow pass < 1ms!)
  2. Main Opaque Pass (voxel_light.wesl):
     - Samples block_atlas (albedo) + block_pbr_atlas (normal_xy, roughness, emissive)
     - Evaluates Bevy shadow map via bevy_pbr::shadows::fetch_directional_shadow(...)
     - Combines:
         Direct Sun   = NdotL * shadow * sun_direct_color * (diffuse + GGX specular)
         Sky Indirect = skylight * hemisphere_ambient(N, zenith, ground_bounce) * ao
         Local GI     = blocklight * torch_color * ao (with warm subsurface lift)
         Emissive     = albedo * emissive_mask * emissive_strength (HDR > 1.0 -> Bloom!)
     - Applies height-exponential aerial perspective + Mie sun-inscatter fog
  3. Post-Processing (Camera3d):
     - Bloom::NATURAL (HDR threshold ~1.0, soft knee, low intensity ~0.12)
     - Tonemapping::AgX (filmic highlight desaturation) + DebandDither::Enabled
     - Optional MSAA / FXAA / TAA (check Bevy 0.20 features)
```

---

## 4. Detailed Implementation Steps

### Step 1: Forward Normals & Material Property Array (`world_sync.rs`, `textures.rs`)
1. In `world_sync::to_bevy_mesh`, insert `Mesh::ATTRIBUTE_NORMAL` from `chunk_mesh.vertices`.
2. In `textures.rs`, build a companion `block_pbr_texture_array() -> Image` (same `BLOCK_LAYERS`, 16×16, 5 mip levels, `Rgba8Unorm` linear — **NOT** `Srgb`!):
   - `R, G`: tangent-space normal perturbation `(nx, ny)` encoded in `[0, 1]` derived from the Sobel gradient of each block's procedural height/speckle pattern (gives bevelled micro-relief and crisp specular catch-lights on stone, brick, wood grain, snow!).
   - `B`: perceptual roughness (`stone = 0.78`, `dirt = 0.92`, `grass = 0.85`, `wood = 0.72`, `snow = 0.45`, `lantern/glowstone = 0.35`).
   - `A`: emissive mask (`0.0` for opaque solids, `1.0` for `LANTERN` / `GLOWSTONE` pixels).
   - Define a clean `BlockMaterialProps { base_color, roughness, metallic, bump_strength, emissive }` table indexed by `block_id` so adding new block types is one table row.

### Step 2: Enable Cascaded Shadow Maps (`main.rs`, `material.rs`, `lod_manager.rs`)
1. On the scene's `DirectionalLight`:
   - Enable `shadows_enabled: true`.
   - Attach `CascadeShadowConfigBuilder { num_cascades: 4, minimum_distance: 0.2, first_cascade_far_bound: 24.0, maximum_distance: 280.0, overlap_proportion: 0.2 }.build()`.
   - Tune `shadow_depth_bias: 0.03` and `shadow_normal_bias: 0.6` to eliminate voxel shadow acne without Peter-Panning.
2. On `VoxelLightMaterial`:
   - Update `specialize` to bind `ATTRIBUTE_NORMAL` at `@location(4)`.
   - Enable `enable_prepass() -> true` and provide a lightweight `prepass_vertex_shader` (or let Bevy's prepass read `POSITION` at location 0 — **important**: verify `specialize` vs `PrepassPipeline` layout in Bevy 0.20; if custom `specialize` is used, implement `Material::prepass_vertex_shader` or keep `POSITION` at location 0 and test with `--smoke-test` to ensure zero wgpu validation errors!).
   - **Performance optimization**: attach `bevy::pbr::NotShadowCaster` to `Lod2` and `Lod3` chunk entities in `lod_manager.rs` so distant coarse geometry never bloats the shadow map draw calls.

### Step 3: Upgrade `voxel_light.wesl` to Hybrid Physically-Based + Voxel GI Shading
1. Extend `VoxelLightMaterial` uniform struct (all at `#[uniform(0)]`, maintaining strict field order & 16-byte alignment!):
   - Add `sun_dir: vec4<f32>` (`xyz` normalized direction toward sun, `w` = shadow strength `0..1`),
   - `sky_zenith_color: vec4<f32>`, `ground_bounce_color: vec4<f32>`,
   - `fog_height_falloff: f32`, `mie_scatter_strength: f32`, `wetness: f32`, `emissive_boost: f32`.
   - Bind `block_pbr_atlas` at `@binding(5)` (`dimension = "2d_array"`), reusing `block_sampler` at `@binding(4)`.
2. In `fragment`:
   - Reconstruct tangent-space basis `(T, B, N)` cheaply from the axis-aligned face normal `N` (no tangent vertex attribute needed for axis-aligned voxel faces!) and perturb `N` using `block_pbr_atlas.rg` (faded out by `detail_t` so distant LODs stay smooth and shimmer-free).
   - **Real-time sun shadow**: sample Bevy's directional shadow map via `bevy_pbr::shadows::fetch_directional_shadow(0u, vec4(world_pos, 1.0), world_normal, view_z)` (gated by `@if(SHADOW_FILTER_METHOD_HARDWARE_2X2)` or a feature flag, multiplied by `smoothstep(0.0, 0.25, input.light.r)` so deep caves never leak shadow-map edge light!).
   - **Direct lighting (Sun/Moon)**:
     - `NdotL = saturate(dot(N, sun_dir))`
     - Diffuse: `albedo / PI * NdotL`
     - Specular: lightweight GGX / Schlick-Fresnel (`F0 = 0.04`, roughness modulated by `wetness`: `roughness = mix(roughness, 0.12, wet_mask)`).
     - Attenuated by `shadow * sun_color`.
   - **Indirect GI (Voxel Skylight + Hemisphere Bounce)**:
     - `hemi = mix(ground_bounce_color, sky_zenith_color, N.y * 0.5 + 0.5)`
     - Multiplied by `input.light.r` (skylight) and `ao_gain` so overhangs and interiors still receive rich, soft sky-colored ambient occlusion.
   - **Warm Local Blocklight + Emissive**:
     - `blocklight` uses a slightly nonlinear curve `pow(input.light.g, 1.15)` for richer warm falloff near lanterns, plus HDR emissive `albedo * emissive_mask * emissive_boost` (values `2.5..4.0` linear so Bloom creates a soft warm halo around lanterns and glowstone).
   - **Aerial Perspective & Mie Sun Glow**:
     - Combine distance fog with subtle height-exponential mist (`exp(-max(world_pos.y - fog_base_y, 0.0) * fog_height_falloff)`) so deep valleys hold atmospheric haze while mountain peaks stay crisp.
     - Add subtle forward Mie scattering `pow(saturate(dot(view_dir, sun_dir)), 8.0) * mie_scatter_strength * fog_t * sun_color` for cinematic backlit haze when looking toward the sun!

### Step 4: Camera HDR, Bloom & Filmic Tonemapping (`main.rs`, `player.rs`, `smoke_test.rs`)
1. On the interactive (and LOD smoke test) `Camera3d`:
   - Ensure HDR is active (`bevy::render::view::Hdr` / default HDR on `Camera3d`).
   - Add `bevy::post_process::bloom::Bloom { intensity: 0.12, low_frequency_boost: 0.6, high_pass_frequency: 1.0, prefilter: BloomPrefilter { threshold: 1.05, threshold_softness: 0.35 }, ..default() }`.
   - Set `Tonemapping::AgX` (or `TonyMcMapFace` — verify both with `tonemapping_luts` in Bevy 0.20) + `DebandDither::Enabled`.
2. Add a `LightingQuality` resource (`Low / Medium / High`) so shadow cascade count/resolution, specular, and bloom can be scaled or toggled cleanly.
3. Keep `--smoke-test` diorama deterministic with fixed `DayNight::frozen(0.5)` and calibrated exposure so AO, lantern glow, and face gradients stay crisp and testable.

---

## 5. Performance & Generalization Strategy

- **No per-chunk tangent buffers**: axis-aligned voxel faces allow reconstructing `(T, B)` in 3 ALU instructions in the fragment shader from `world_normal`, saving 16 bytes per vertex.
- **Shadow caster culling**: only `Lod0` (and optionally `Lod1`) cast shadows; `Lod2`/`Lod3` receive aerial perspective and sky-channel lighting without incurring shadow-pass vertex overhead.
- **Distance-faded micro-shading**: normal perturbation and specular highlights fade smoothly over `[detail_fade_start, detail_fade_end]` to prevent sub-pixel specular aliasing on distant terrain and preserve seamless Lod0→Lod1 transitions.
- **Shared lighting uniforms**: `sun_dir`, `sky_zenith_color`, `ground_bounce_color`, and `wetness` can be extracted into a reusable `SceneLightingParams` struct shared by terrain, water, and vegetation shaders.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **WESL shadow imports**: in Bevy 0.20.1, inspect exact module paths in Bevy's `bevy_pbr` shaders (`fetch_directional_shadow`, `view_bindings::lights`, `view_bindings::view`) before finalizing `voxel_light.wesl` — import paths shifted between 0.15 and 0.20!
- **Prepass + Custom `specialize`**: when `enable_prepass() -> true`, Bevy's prepass pipeline expects `Mesh::ATTRIBUTE_POSITION` and may run `PrepassPipeline::specialize` separately. Verify with `cargo run -p voxel_client -- --smoke-test` that ZERO wgpu validation `ERROR` lines appear in the log.
- **`Rgba8Unorm` vs `Rgba8UnormSrgb`**: `block_pbr_texture_array` MUST use `TextureFormat::Rgba8Unorm` (linear) so normal-map XY and roughness aren't gamma-decoded!
- **`tonemapping_luts`**: already enabled in `Cargo.toml`, required for `AgX` / `TonyMcMapFace`.
- **Uniform struct alignment**: WGSL `uniform` buffers require `vec4` fields to be 16-byte aligned; pack scalar `f32` fields into `vec4<f32>` groups (e.g. `params0: vec4<f32>`) or explicitly order `vec4`s first to avoid silent std140/WGSL layout mismatches with `AsBindGroup`.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test -p voxel_core`)**: all core lighting & meshing tests remain green (zero Bevy deps added).
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → inspect `smoke_test.png` (crisp directional shadows cast by overhanging S4/S2 blocks, warm blooming lantern, micro-relief specular, zero magenta, zero `ERROR` logs).
   - `cargo run -p voxel_client -- --smoke-test-lod` → inspect `smoke_test_lod.png` (cinematic mountain shadows, atmospheric valley haze, backlit sun scatter, seamless Lod0→Lod1 transition, zero `ERROR` logs).
   - Verify framerate stays smooth (≥ 60 FPS on target GPU) via `VOXEL_SHOT=1` debug HUD FPS readout.
3. **Docs to update**: `docs/rendering-and-assets.md`, `docs/bevy-020-gotchas.md` (document any Bevy 0.20 WESL shadow/prepass discoveries).
4. **Commit**: single clean commit once all gates pass.
