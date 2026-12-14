# Rendering & Assets (`voxel_client`: textures / material / atmosphere / sky)

## The atlas problem and the chosen solution

The spec forbids a packed 2D sprite sheet (UV tiling would bleed across
tiles) and requires `uv > 1.0` to wrap via `ImageAddressMode::Repeat`.
Chosen spec-sanctioned alternative:

> **A 16×16 texture ARRAY, one layer per `block_id`, tiled by the mesher's
> continuous UVs, with the layer index carried in a custom vertex attribute.**

Block identity therefore lives in geometry (the layer index), which frees
`ATTRIBUTE_COLOR` for the two light channels + face shade the mesher bakes.
The old "shared grayscale tile tinted per material by vertex color" scheme is
gone; the mesher's color is now lighting, not material.

## `textures.rs`

- `block_texture_array() -> Image`: `BLOCK_LAYERS = 16` layers of 16×16 (a
  power of two above the highest material ID, `WATER = 10`, so new strata never
  fold onto layer 0) with a
  full 5-level sRGB-correct mip chain (`16 → 8 → 4 → 2 → 1`, layer-major),
  layer `i` = the deterministic speckle pattern tinted by `block_color(i)`.
  Built with `Image::new_fill(Extent3d { depth_or_array_layers: 16 }, D2, pixel,
  Rgba8UnormSrgb, default())`, `mip_level_count = 5`, then
  `image.data = Some(Vec<u8>)`. Sampler: `mag_filter = Nearest` (crisp close-up
  texels), `min_filter = Linear`, `mipmap_filter = Linear`, and
  `address_mode_u/v = Repeat`.
- `block_layer(id) -> u32`: layer for a block id; ids ≥ `BLOCK_LAYERS` fold
  back onto layer 0, which is magenta.
- `BlockMaterialProps` + `block_props(id)`: the per-block surface table —
  `base_color`, `roughness`, `metallic` (0 today; ore hook), `bump_strength`,
  `emissive`. The single row a new block type adds; `block_color` and the PBR
  array both read it so albedo and micro-surface can never drift apart.
- `block_color(id) -> [f32; 4]` palette: 1 stone, 2 dirt, 3 grass, 4 wood,
  5 lantern, 6 glowstone, 7 snow, 8 cliff rock, 9 sand/scree, 10 water
  (the fluid's albedo for debris; the rendered surface itself is the
  `WaterMaterial` shader, not this layer);
  **unknown ids → magenta** (deliberate debug
  fallback — magenta in a screenshot means a block_id/palette bug, not a
  material bug). Terrain IDs (terrain.rs `STONE/DIRT/GRASS/SNOW/CLIFF_ROCK/SAND`)
  must stay in sync with this. Also used by debris and particles, which have
  no layer.
- `block_pbr_texture_array() -> Image`: companion to `block_texture_array()`
  with the same layer/mip layout, but **linear** `Rgba8Unorm` (no sRGB):
  `RG` = tangent-space normal perturbation (Sobel of the shared speckle
  height field × `bump_strength`, encoded `0.5 + 0.5·n`, wrapping so it tiles
  like the albedo), `B` = perceptual roughness, `A` = emissive mask (1.0 for
  lantern/glowstone). Mips average the encoded bytes linearly; the sampler is
  fully linear so micro-relief softens instead of shimmering with distance,
  and the shader renormalizes after filtering and fades the perturbation to
  flat beyond `detail_fade_end`.
- `crack_texture(stage) -> Image`: 16×16 transparent RGBA with dark cracks
  radiating from the tile center (deterministic LCG, no rand dep); stage
  0–2 adds cracks/length. Rendered as an `AlphaMode::Blend` + `unlit`
  `StandardMaterial` overlay cube on a block being mined (see `player.rs`).
- `cloud_noise_texture() -> Image`: 256×256 tileable RGBA8 noise for the
  cloud layer — R puffs, G wisps, B billows, A warped erosion field (the
  lattice hash wraps every `period` cells so `x in 0..period` tiles
  seamlessly). `Repeat` + linear filtering; shared by `clouds.wesl` (the
  raymarched slab) and `voxel_light.wesl` (the cloud-shadow projection), so
  terrain shadows always match the clouds overhead.

## `material.rs` — `VoxelLightMaterial`

A fully custom `bevy_pbr::Material` (not `ExtendedMaterial`), registered with
`MaterialPlugin::<VoxelLightMaterial>::default()` inside `material::build`,
which `world_sync::build` calls so both modes get it.

Shaders: `crates/voxel_client/assets/shaders/voxel_light.wesl` (vertex +
fragment) and `voxel_prepass.wesl` (depth-only shadow prepass) — WESL, not
WGSL, see gotchas.

Material bind group (group 3):

| binding | kind | contents |
|---|---|---|
| 0 | uniform | `sun_color`, `torch_color`, `min_ambient`, `fog_start`, `fog_end`, `fog_color`, `detail_fade_start`, `detail_fade_end`, `cloud_sun` (xyz = sun direction, w = cloud-shadow strength; `0` disables the sample), `cloud_wind` (xy drift, z coverage, w unused), `sun_dir` (xyz = unit vector toward the lighting body the `DirectionalLight` tracks, w = shadow strength; `0` skips the shadow sample), `sky_zenith` / `ground_bounce` (pre-scaled hemisphere bounce colors), `params0` (x fog height falloff, y Mie strength, z wetness hook, w HDR emissive boost), `params1` (x mist base altitude, y specular gain, z micro-detail gain, w direct-sun gain) — all fifteen Rust fields are `#[uniform(0)]` so the derive merges them into ONE buffer; the WGSL member names must match the Rust field names |
| 3 | texture | `#[texture(3, dimension = "2d_array")]` mipmapped block array |
| 4 | sampler | nearest mag + trilinear min/mip + repeat |
| 5 | texture | `#[texture(5)]` shared `cloud_noise_texture()` (cloud shadows) |
| 6 | sampler | linear + repeat (same sampler config as the cloud shader's) |
| 7 | texture | `#[texture(7, dimension = "2d_array")]` companion PBR array |
| 8 | sampler | fully linear + repeat (micro-relief softens with distance) |

`enable_prepass() -> true` + `enable_shadows() -> true` +
`prepass_vertex_shader() -> voxel_prepass.wesl`: chunk geometry renders depth
into Bevy's cascaded directional shadow map, and the fragment shader samples
that map back via `bevy_pbr::render::shadows::fetch_directional_shadow`. The
prepass **must** be a custom shader: `specialize` runs for the prepass
pipeline too and rewrites the vertex layout, while Bevy's stock prepass shader
expects its own attribute locations (UV at 1, normal at 3). `voxel_prepass.wesl`
therefore reads ONLY POSITION at location 0 — the one attribute guaranteed to
agree between specializations (chunk transforms are pure translations, so
depth needs nothing else). See bevy-020-gotchas.md.

`specialize` rebuilds the vertex buffer layout from exactly the five
attributes the shader reads — POSITION(0), COLOR(1), UV_0(2),
`ATTRIBUTE_BLOCK`(3), a `Float32` custom attribute (`MeshVertexAttribute::
new("BlockId", 945312347, VertexFormat::Float32)`), and NORMAL(4) (the
mesher's geometric face normal, forwarded by `to_bevy_mesh`). The block id is
a float because a quad's four vertices always agree, so interpolation is
exact and no flat interpolation is needed.

Shading model (fragment) — baked voxel channels act as GI, real-time PBR sits
on top:

```
albedo   = textureSample(array, sampler, uv, i32(block + 0.5))
pbr      = textureSample(pbr_array, pbr_sampler, uv, layer)  // RG nmap, B rough, A emissive
detail_t = smoothstep(detail_fade_start, detail_fade_end, dist)
far_t    = smoothstep(detail_fade_end, fog_end, dist)
ao_gain  = mix(light.a, 1.0, detail_t) / light.a
ao_eff   = mix(light.a, 1.0, detail_t)
shade    = mix(light.b, 1.0, 0.70 * detail_t + 0.16 * far_t)
n        = tangent_to_world(normal, pbr.rg * 2 - 1)          // faded by (1-detail_t) * params1.z
cloud    = cloud_shadow(world.xz, sun_elev)                  // 0.72..1.0, skipped when
                                                             // cloud_sun.w == 0 or sun <= 0.05
shadow   = fetch_directional_shadow(0, world_pos, normal,    // CSM PCF; skipped when
           frag_coord)                                        // sun_dir.w == 0
sky_gate = smoothstep(0.0, 0.25, light.r)                     // caves stay dark
direct   = sun_color * params1.w * ndotl * shadow * sky_gate * cloud * ao_eff
         + GGX specular (F0 0.04, G ≈ 0.25) * params1.y
indirect = light.r * mix(ground_bounce, sky_zenith, n.y·0.5+0.5) * cloud * ao_gain * shade
block    = torch_color * pow(light.g, 1.15) * ao_gain
emissive = albedo * pbr.a * params0.w                         // HDR → bloom
color    = albedo * (direct + indirect + block + min_ambient) + emissive
mist     = exp(-max(y - params1.x, 0) * params0.x)            // valley haze
fog_t    = saturate((dist - fog_start) / (fog_end - fog_start)) * mix(0.55, 1.0, mist)
color    = mix(color, fog_color, fog_t)
color   += pow(max(dot(-v, sun_dir), 0), 9) * params0.y * fog_t * sun_color  // Mie in-scatter
```

`light.b` (the raw directional face shade) dims the indirect term, and
`light.a` carries the baked vertex AO (`0.45..=1.0`, `1.0` on coarse LOD);
over `[detail_fade_start, detail_fade_end]` (placed inside the Lod0 ring by
`sync_lod_fog`), AO fades to `1.0`, side-face contrast softens, and the
normal-map perturbation fades to flat so Lod0 and Lod1 meet with zero shading
discontinuity even from high altitude. Defaults `1e9 / 1e9+1` disable both
fades and distance fog for the close-up diorama smoke test. The wetness hook
(`params0.z`, written by `weather.rs`) slicks sky-exposed up-faces — gated by
`smoothstep(0.6, 0.95)` on the baked skylight channel so dry cave interiors
never change — (roughness → 0.12, albedo ×0.78). Optional Bevy fog and
tonemapping are
applied under `@if(DISTANCE_FOG)` / `@if(TONEMAP_IN_SHADER)`, whose defines
the mesh pipeline already pushes.

## Water (`water.rs` + `assets/shaders/water.wesl`)

The second custom voxel material: renders the mesher's **water pass** meshes
in Bevy's transparent pass (`AlphaMode::Blend`, `cull_mode: None` via
`specialize`, and — unlike the block material — `enable_prepass() == false`
and `enable_shadows() == false`: transparent water must not write the depth
prepass it measures thickness against, and the default prepass vertex shader
would not match the voxel vertex layout). Water meshes reuse the block
material's five vertex attributes (`to_bevy_mesh` is shared), so `specialize`
installs the same layout. All uniforms share binding 0 (one merged buffer;
the WGSL struct order must match the Rust fields exactly); binding 1/2 reuse
the shared cloud-noise texture as the wave flow noise.

The fragment shader evaluates: scrolling multi-octave wave normals (finite
differences of the flow noise, horizontal faces only, distance-faded and
skipped beyond 240 units so distant ocean rings never shimmer or waste noise
taps), Schlick Fresnel (`F = 0.02 + 0.98·(1−N·V)⁵`) against a sky-gradient
reflection plus a tight sun/moon glitter lobe, **Beer-Lambert depth absorption**
(shallow turquoise → deep navy; water thickness = camera `DepthPrepass` scene
depth − surface depth via `prepass_depth` + `view_from_clip`, working for both
MSAA and single-sampled cameras, with the baked skylight channel as a buried-
face cue), lit shoreline foam where the column is thin (skipped in open ocean),
a glassy dark underside when viewed from below, and the same linear distance
fog as `voxel_light.wesl` (ramping alpha to 1 into the horizon) so oceans merge
into the sky.

Quality: `WaterQuality::{Low, Medium, High}` presets on `WaterConfig`
(wave octaves 1/2/3, wave amplitude, sparkle gain, foam gain) — all consumed
as uniforms, so switching needs no recompile; `--water-quality low|medium|high`
on the CLI. `water::sync_water_material` mirrors `AtmosphereState` colors
(modulating shallow/deep body tints by current sun + sky illumination so
midnight water stays dark) and the block material's current fog band into the
water material each frame (it never owns them); `sync_underwater_fog` runs
`.after(atmosphere::sync_voxel_material)`, keeps overriding the block
material's fog to a day/night-scaled blue-green murk while
`UnderwaterState::eyes_submerged` (written by `player.rs`), and restores the
owners' values the frame the camera breaches the surface. `underwater_overlay`
fades a full-screen cyan UI tint in with eye depth.

## Weather (`weather.rs` + `assets/shaders/{rain,splash}.wesl`)

`WeatherState` is the single source of truth for the weather mix: a state
machine over four regimes (`WeatherKind::{Clear, Overcast, Rain, Storm}`),
each a data-driven `WeatherProfile` (rain intensity, cloud coverage ×,
cloud darkness, fog density ×, sun dimming, wind strength, lightning rate).
`advance` interpolates the live values toward the target profile over
`transition_secs` (12 s), tracks `wetness` (+0.08/s × rain, −0.025/s while
dry, so ground stays damp long after the rain stops), drifts the wind
direction, and fires multi-flicker lightning envelopes (~0.35 s) at
`lightning_rate` during storms. `auto_cycle` (random dwell, then a random
new target) is the interactive default; both smoke gates stay `Clear` with
`auto_cycle = false`, and `Clear` is the neutral identity, so the baseline
PNGs are pixel-identical to a weatherless build.

Every frame the live values fan out: `sync_weather_modifiers` writes
`atmosphere::WeatherAtmosphereModifiers` (incl. `lightning`, which brightens
the whole sky stack for a strike), `sync_wetness` writes `params0.z` on the
block material, `sync_water_rain` writes `params0.w` on the water material
(raindrop ripples; `water.wesl` preserves the channel), and
`terrain_gpu::sync_terrain_fog` divides its fog band by `fog_density_mult` so
storms pull the mist in without a second fog owner. `weather::build` runs in
every mode (state machine + syncs, from `world_sync::build`);
`weather::build_visuals` (interactive only) adds the precipitation draw
calls and `WeatherConfig`.

Precipitation is 100% GPU-driven — two draw calls, zero per-particle CPU:

- **Roof occlusion**: a 64×64 `R32Float` heightmap around the camera stores
  the highest opaque cell top (`y + 1`) or fluid meniscus (`y + 1 -
  WATER_TOP_RECESS`) per voxel column (exact top-down scan of the loaded Lod0
  chunks, rebuilt only when the camera crosses a cell boundary or a window
  chunk is dirty). Both shaders `textureLoad` it in the vertex stage (R32Float
  is non-filterable — no sampler) and collapse any particle below the surface:
  rain never falls through roofs, caves, overhangs, or underwater, and splashes
  snap to the real exposed ground or water surface.
- **Rain/snow streaks** (`rain.wesl`): one static mesh of streak quads whose
  POSITION carries a deterministic seed and UV_0 the quad corner. The vertex
  shader hides particles whose hash exceeds `rain_intensity` (smooth
  drizzle→downpour density), wraps them modulo a 48×32×48 camera box, clips
  against the heightmap, and billboards each streak along camera-right ×
  velocity. Above the terrain snow line (`WeatherConfig::snow_line_y`) a
  smoothstep blend slows the fall to a quarter, shrinks streaks into
  tumbling flakes, and adds a lateral wobble. Near-lens, box-edge, and
  top-of-box fades hide the volume walls; the fragment draws a soft streak
  profile (`ax²·√ay`) tinted by fog/sun mix + lightning flash.
- **Ground splashes** (`splash.wesl`): pooled quads wrapped in a 48×48 XZ box
  (snapped to whole cells so rings never shimmer under sub-cell camera
  motion), snapped to `surf + 0.05` where `surf` comes directly from the
  heightmap (covering roofs, terrain, oceans, lakes, and player-placed water);
  surfaces far above the camera are skipped, and opacity starts at 0.5× near
  the camera and fades smoothly to 0 by the box edge. The pool splits by seed
  hash: half draw flat expanding thin rings (`fract(t·2.8 + hash)`), half draw
  camera-facing droplet crowns that pop up ~0.35 units and fall back — flat
  rings are edge-on (invisible) from a standing eye level, so the crowns are
  what make splashes read at ground level.

Quality: `WeatherQuality::{Low, Medium, High}` presets on `WeatherConfig`
(streaks 2500/6000/8000, splashes 700/1750/3500 with per-cycle rate/size/position
jitter and intermittent duty cycle) — switching swaps the two
static meshes once at runtime, no recompile; `--weather-quality
low|medium|high` on the CLI. `--weather clear|overcast|rain|storm` pins a
regime instantly (`snap_to`, auto-cycle off) for testing and `VOXEL_SHOT`
verification shots; `F6` cycles the target live and `Shift+1..4` snaps
straight to clear/overcast/rain/storm (both disable the auto-cycle; the debug
HUD prints the current weather).

## Lighting quality (`lighting.rs`)

The settings-screen seam for the whole shadow/post pipeline (rule 6 pattern,
like `CloudQuality`): `LightingQuality::{Low, Medium, High}` presets on the
`LightingConfig` resource, consumed as data by three chained `Update` systems
installed from `world_sync::build`:

| knob | Low | Medium (default) | High |
|---|---|---|---|
| shadow cascades | 0 (off) | 3 | 4 |
| shadow map size | — | 2048 | 2048 |
| shadow max distance | — | 450 | 750 |
| GGX specular gain (`params1.y`) | 0 | 1 | 1 |
| micro-detail gain (`params1.z`) | 0 | 1 | 1 |
| bloom on cameras | no | yes | yes |

- `sync_shadow_setup` writes `shadow_maps_enabled`, `shadow_depth_bias =
  0.025` / `shadow_normal_bias = 0.55` (voxel faces self-shadow cleanly), and a
  `CascadeShadowConfig` (first far bound 28, max 450 on Medium / 750 on High)
  onto every `DirectionalLight`, plus `DirectionalLightShadowMap.size`.
- `sync_bloom` inserts/removes a soft physical `Bloom` (intensity 0.12,
  threshold 1.05, additive) on every `Camera3d`.
- `sync_material_gains` writes `params1` (mist base Y 24, gains, sun gain 0.78),
  checking with `.get()` before `.get_mut()` so steady frames do not emit
  spurious asset-modified events.
- `atmosphere::sync_voxel_material` reads `LightingConfig::shadow_strength()`
  into `sun_dir.w` (faded smoothly to 0 near the horizon so sunrise/sunset
  shadows never stretch or snap-flip) and packs `shadow_max_distance()` into
  `ground_bounce.w` so `voxel_light.wesl` smoothly fades shadows over the outer
  20% of the cascade range and skips `fetch_directional_shadow` entirely on
  back-faces, caves, and fragments beyond the cascade range.
- `terrain_gpu` marks all CDLOD patches as shadow casters (`enable_shadows() -> true`),
  and `terrain_gpu_prepass.wesl` displaces shadow depth using `material.cam_pos`
  so distant mountains cast long sunrise/sunset shadows into valleys matching
  the main camera pass bit-for-bit.
- All 3D cameras carry `DepthPrepass`: the position-only `voxel_prepass.wesl`
  populates scene depth for both Early-Z rejection on `voxel_light.wesl` and
  exact Beer-Lambert water thickness in `water.wesl`.

CLI: `--lighting-quality low|medium|high` (interactive and both smoke gates).

## Atmosphere (`atmosphere.rs`) — single source of truth

The day-night cycle lives here now (it moved out of `material.rs`). Three
resources:

- `DayNight` — the clock: normalized `time` (0 midnight, 0.25 sunrise, 0.5
  noon, 0.75 sunset), `day_length_secs` (default 240 s; 0 = frozen),
  `time_scale` + `paused` (debug keys), and `day_count` (completed days,
  drives the moon phase). Hooks for later plans: `clock_24h() -> (hour, min)`,
  `phase() -> DayPhase`, `sun_altitude()`.
- `WeatherAtmosphereModifiers` — written every frame by `weather.rs`:
  `cloud_coverage` (multiplier), `cloud_darkness`, `fog_density_mult`,
  `sun_dimming`, and `lightning` (a 0..1 flash that briefly brightens the
  whole sky/sun/fog/cloud stack). The default is the neutral identity, so a
  weatherless build — and both smoke gates, which pin `Clear` — evaluates
  exactly as it did before weather existed.
- `AtmosphereState` — everything the renderer needs, evaluated once per frame
  by the pure `evaluate(time, day_count, weather)`: `sun_dir` / `moon_dir`
  (unit vectors; the sun arcs from `+X` east over a 20°-tilted plane),
  `sun_elevation`, `zenith_color` / `horizon_color` / `sun_disc_color` /
  `fog_color` / `sun_light_color` / `torch_light_color` / `min_ambient` /
  `sky_ambient_color` / `cloud_lit_color` / `cloud_shadow_color`,
  `cloud_coverage` / `cloud_speed`, `star_visibility`, `moon_fullness`
  (8-day phase cycle from `day_count`; day 0 = new moon), `fog_density_mult`.

The colors come from an 8-stop cyclic keyframe LUT (midnight / dawn / sunrise /
morning / noon / afternoon / sunset / dusk) interpolated with uniform
Catmull-Rom, so midnight wraps continuously. Noon is calibrated with
`SUN_DIRECT_GAIN = 0.78`, `HEMI_GAIN = 0.34`, and `min_ambient = 0.05` so
sunlit top faces land at ~0.75–0.85 linear without over-brightening grass or
triggering bloom on matte blocks; midnight drops `min_ambient` to `0.005`
linear (~6.5% sRGB) with dark sky/fog/ground-bounce so nighttime is genuinely
dark and lanterns pop.

System chain (`atmosphere::build`, interactive + LOD modes):
`advance_day_night` → `evaluate_atmosphere` → `sync_voxel_material` /
`sync_directional_light` / `sync_ambient_light`, running
`.after(terrain_gpu::sync_terrain_fog)` (fog geometry first, colors land after).
`sync_voxel_material` writes sun/torch/min_ambient/fog colors **plus `sun_dir`
(xyz flips to `moon_dir` at night so the shader's direct term always matches
the shadow-casting light, `w` = shadow strength from `LightingConfig`),
`sky_zenith` and `ground_bounce` (hemisphere bounce from `sky_ambient_color ×
HEMI_GAIN` and a warm earth tone)** into the block material;
`sync_directional_light` cross-fades the Bevy `DirectionalLight`
between sun and moon (`day_w = smoothstep(-0.05, 0.10, elev)`, illuminance
`mix(500, 1000 + 12000·elev², day_w)`, rotation flips to `-moon_dir` past
`day_w = 0.5`) so lit `StandardMaterial` props fade with the sky;
`sync_ambient_light` drives `GlobalAmbientLight` from `sky_ambient_color`.

CLI: `--time <0..1>` freezes the clock at a time of day (with `VOXEL_SHOT=1`
it also freezes the day length, so verification PNGs are stable) and
`--day-length <secs>` sets the cycle length. Debug keys in play mode:
`-`/`=` jump ±30 min, `[`/`]` cycle speed 1x → 4x → 24x → paused.

The smoke tests use a frozen clock (`DayNight::frozen(0.5)` equivalent) so the
PNGs are stable.

## Lighting (both modes)

Chunks are lit by the vertex channels **plus** the real-time terms above:
they cast into (Lod0/Lod1 only) and receive from Bevy's cascaded
`DirectionalLight` shadow map, sampled directly from the custom shader.
`DirectionalLight` + `GlobalAmbientLight { brightness: 350 }` also light the
`StandardMaterial` props (break debris; the crack overlay uses `unlit: true`),
and the atmosphere chain drives their color, illuminance, and rotation (see
above) while `lighting.rs` owns their shadow machinery (cascades, biases,
on/off).

## Sky dome & cloud layer (`sky.rs`, interactive mode only)

`sky::build` adds two `Material`s (plus their `MaterialPlugin`s) and the
`ClearColor` consumer:

- **Sky dome** (`sky_dome.wesl`): a 3000-unit sphere re-centered on the camera
  every frame (back faces only — `cull_mode = Front`). Zenith→horizon gradient
  from `zenith_color`/`horizon_color`, blending into `fog_color` below the
  horizon so the dome and the material fog meet seamlessly; sun disc + glow,
  moon disc with an analytic terminator cap driven by `moon_fullness`, and
  hash-twinkled stars gated by `star_visibility`.
- **Cloud layer** (`clouds.wesl`): a 4800-unit horizontal carrier quad at
  y = 320 (follows the camera in XZ, snapped to a 16-unit grid so the noise
  never shimmers under sub-cell motion) with the slab at `[300, 340]` — kept
  above the LOD smoke camera at y = 260 so the gate always views clouds from
  below. Each fragment intersects the camera
  ray with the slab and marches `CloudQuality::march_steps` steps through the
  shared `cloud_noise` texture (same density constants as the block
  material's shadow sampler), with `shadow_steps`-step self-shadowing toward
  the sun, Henyey-Greenstein forward scattering (silver lining), and
  Beer-Lambert transmittance. Step counts are **uniform-driven** via
  `CloudConfig::quality` (`CloudQuality::{Low, Medium, High}` = 4/0, 6/1,
  10/2 march/shadow steps; Medium is the default — High is the original look,
  ~2× the samples-per-pixel). This is the settings-screen seam: a graphics
  menu writes `CloudConfig::quality` (or the `--cloud-quality
  low|medium|high` CLI does) and the shader follows with no recompile. A
  per-pixel hash jitter of the march offset breaks the regular sample grid
  that otherwise prints comb rows at grazing angles. Distant clouds tint
  toward `fog_color` over `[fog_start, fog_end]` and their alpha dissolves to
  0 before the quad edge, so no horizon seam is possible. `params.y = 1`
  switches to a single-sample flat slice (`CloudMode::Flat`) for weak GPUs.
- **Cloud shadows**: `sync_cloud_uniforms` writes `cloud_sun` / `cloud_wind`
  into the block material (bindings above); `voxel_light.wesl` projects the
  density field along the sun slant and mutes the skylight channel 0.72–1.0.
  `cloud_sun.w = 0` (diorama mode) skips the sample entirely, keeping the
  diorama PNG byte-stable.
- `sync_clear_color` sets `ClearColor` from the atmosphere's horizon color,
  so the background behind the dome matches the sky even before the dome
  rasterizes.

## Sky & fog ownership

- `ClearColor`, `fog_color`, and every sky tint come from `AtmosphereState`
  (`atmosphere.rs`) — nothing else writes them. The old `player::SKY_COLOR`
  constant is gone (its value lives on as the noon keyframe).
- Fog *geometry* (`fog_start`/`fog_end`, `detail_fade_*`) is pushed by
  `terrain_gpu::sync_terrain_fog` (`terrain_gpu::fog_band()` = `420..1100`), divided
  by the weather's `fog_density_mult` (read as data via `Option<Res<
  WeatherState>>`, so modes without weather are untouched); the atmosphere
  chain runs after it so colors always land on current geometry.
- The underwater override (`water::sync_underwater_fog`) runs *after* both and
  is the only exception to the split: while the eyes are submerged it writes
  the fog triple directly, and on the breach frame restores exactly what the
  owners would have written (via `terrain_gpu::fog_band()` + `AtmosphereState`).
- The smoke test deliberately has neither sky module nor fog (dark background
  keeps geometry/tiling verification unambiguous); the LOD smoke test runs
  the full sky + cloud chain.

## Camera

Interactive: the player entity holds `Camera3d::default()` plus `Hdr`,
`Tonemapping::AgX`, `DebandDither::Enabled`, and an explicit
`Projection::Perspective` with `far = 4000.0` — mountain peaks at y = 220 are
visible from far beyond Bevy's default 1000-unit far plane, and the outer
Lod3 ring reaches ~1536 units. `Hdr` puts the frame in an HDR render target so
emissive voxels and specular glints exceed 1.0 and bloom in the post chain;
AgX gives filmic highlight rolloff (both smoke cameras match). `Bloom` is
attached per quality by `lighting::sync_bloom`. Smoke test:
fixed camera (see smoke-test.md). AgX needs the `tonemapping_luts` feature —
see bevy-020-gotchas.md.

## Mesh attribute path

`to_bevy_mesh` (client-world-sync.md) writes POSITION, COLOR (light), UV_0,
`ATTRIBUTE_BLOCK`, and NORMAL (the mesher's geometric face normal, so the
shader can do directional shading and sample the shadow map with a correct
normal bias). If a chunk renders magenta, a `block_id` is outside the palette;
if it renders unlit-flat, check that the light channels are non-zero (i.e.
that the world was relit).

## GPU-Driven Terrain, GPU Grass & Static Tree Sectors

### GPU CDLOD Terrain (`terrain_gpu.rs` + `assets/shaders/terrain_gpu*.wesl`)

- `TerrainGpuMaterial` renders pooled `32 × 32` quadtree patches displaced in
  `terrain_gpu.wesl` / `terrain_gpu_prepass.wesl` from `height_tex` (`1025 × 1025`
  `R32Float`, read via 4-tap `textureLoad`) and `normal_ao_tex` (`Rgba8Unorm`).
- Triplanar `textureSampleGrad` blends `[grass, dirt, stone, cliff_rock, sand,
  snow]` from elevation + slope + noise, with distance-faded POM, CSM shadows,
  cloud shadows, GGX specular, shoreline dampness, rain puddles, caustics, and
  height-mist fog matching `VoxelLightMaterial`.
- `TerrainDetailQuality::{Low, Medium, High}` (`--terrain-quality`, HUD
  Settings) switches CDLOD `base_range` (96/128/192 m) and POM steps (0/8/16)
  at runtime with zero recompiles.

### GPU Grass (`grass_gpu.rs` + `assets/shaders/grass_gpu.wesl`)

- Single static crossed-quad grid mesh, 1 draw call, centered on the camera
  in world-snapped grid cells (zero CPU per-frame work).
- Reads `height_tex` and `normal_ao_tex` directly in the vertex shader, culls
  beaches/water/steep slopes/snow/meadow gaps, smoothly shrinks tufts over the
  outer 32% of `grass_radius`, sways tips with wind, and samples `veg_sprites`
  layers `0..=3` with CSM shadows and backlit translucency.

### Baked Static Tree Sectors (`vegetation.rs`, `vegetation_manager.rs`, `assets/shaders/vegetation.wesl`)

Trees are placed once at startup across the dry 1km island (`place_island_trees`),
bucketed into an `8 × 8` grid of `128 m × 128 m` sectors, and baked in parallel
into two static meshes per sector:

| LOD | Geometry | Active range (`VegQuality`: Low / Medium / High) |
|---|---|---|
| Near | Stylized low-poly 3D trunks + faceted Oak/Pine/Birch crowns (shadow casters, `sprite_id = 0`) | `< 140 / 220 / 320 m` |
| Far | Batched 2D crossed tree billboard cards (`NotShadowCaster`, 4 tris/tree, `sprite_id = 10..=12`) | `>= 140 / 220 / 320 m` |

- Trunk colliders live in a `16 × 16` spatial bucket grid (`64 m` cells) for
  O(1) `collides_player` and `nearby_trees` queries (`ambient_fx`).
- `VegQuality::{Low, Medium, High}` (`--veg-quality`, HUD Settings) controls
  `tree_3d_distance` as well as GPU grass `radius`, `spacing`, and `density`.
