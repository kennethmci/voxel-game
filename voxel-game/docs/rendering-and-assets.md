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
  power of two above the highest material ID, `SAND = 9`, so new strata never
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
- `block_color(id) -> [f32; 4]` palette: 1 stone, 2 dirt, 3 grass, 4 wood,
  5 lantern, 6 glowstone, 7 snow, 8 cliff rock, 9 sand/scree;
  **unknown ids → magenta** (deliberate debug
  fallback — magenta in a screenshot means a block_id/palette bug, not a
  material bug). Terrain IDs (terrain.rs `STONE/DIRT/GRASS/SNOW/CLIFF_ROCK/SAND`)
  must stay in sync with this. Also used by debris and particles, which have
  no layer.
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

Shader: `crates/voxel_client/assets/shaders/voxel_light.wesl` (WESL, not
WGSL — see gotchas). Vertex + fragment entry points in one file.

Material bind group (group 3):

| binding | kind | contents |
|---|---|---|
| 0 | uniform | `sun_color`, `torch_color`, `min_ambient`, `fog_start`, `fog_end`, `fog_color`, `detail_fade_start`, `detail_fade_end`, `cloud_sun` (xyz = sun direction, w = cloud-shadow strength; `0` disables the sample), `cloud_wind` (xy drift, z coverage, w unused) — all ten Rust fields are `#[uniform(0)]` so the derive merges them into ONE buffer; the WGSL member names must match the Rust field names |
| 3 | texture | `#[texture(3, dimension = "2d_array")]` mipmapped block array |
| 4 | sampler | nearest mag + trilinear min/mip + repeat |
| 5 | texture | `#[texture(5)]` shared `cloud_noise_texture()` (cloud shadows) |
| 6 | sampler | linear + repeat (same sampler config as the cloud shader's) |

`enable_prepass() -> false` and `enable_shadows() -> false`: lighting is baked
into the vertices, so there is nothing for a depth/normal prepass or a shadow
map to contribute.

`specialize` rebuilds the vertex buffer layout from exactly the four
attributes the shader reads — POSITION(0), COLOR(1), UV_0(2), and
`ATTRIBUTE_BLOCK`(3), a `Float32` custom attribute (`MeshVertexAttribute::
new("BlockId", 945312347, VertexFormat::Float32)`). Anything else on the mesh
is dropped from the layout. The block id is a float because a quad's four
vertices always agree, so interpolation is exact and no flat interpolation is
needed.

Shading model (fragment):

```
albedo   = textureSample(array, sampler, uv, i32(block + 0.5))
detail_t = smoothstep(detail_fade_start, detail_fade_end, dist)
far_t    = smoothstep(detail_fade_end, fog_end, dist)
ao_gain  = mix(light.a, 1.0, detail_t) / light.a
shade    = mix(light.b, 1.0, 0.70 * detail_t + 0.16 * far_t)
cloud    = cloud_shadow(world.xz, sun_elev)   // 0.72..1.0, skipped when
                                              // cloud_sun.w == 0 or sun <= 0.05
direct   = (sun_color.rgb * cloud * light.r + torch_color.rgb * light.g) * ao_gain
color    = albedo.rgb * (direct * shade + min_ambient)
color    = mix(color, fog_color, saturate((dist - fog_start) / (fog_end - fog_start)))
```

`light.b` (the raw directional face shade) dims the direct term only, and
`light.a` carries the baked vertex AO (`0.45..=1.0`, `1.0` on coarse LOD);
over `[detail_fade_start, detail_fade_end]` (placed inside the Lod0 ring by
`sync_lod_fog`), AO fades to `1.0` and side-face contrast softens so Lod0 and
Lod1 meet with zero shading discontinuity even from high altitude. Defaults
`1e9 / 1e9+1` disable both fades and distance fog for the close-up diorama
smoke test. Optional
Bevy fog and tonemapping are applied under `@if(DISTANCE_FOG)` /
`@if(TONEMAP_IN_SHADER)`, whose defines the mesh pipeline already pushes.

## Atmosphere (`atmosphere.rs`) — single source of truth

The day-night cycle lives here now (it moved out of `material.rs`). Three
resources:

- `DayNight` — the clock: normalized `time` (0 midnight, 0.25 sunrise, 0.5
  noon, 0.75 sunset), `day_length_secs` (default 240 s; 0 = frozen),
  `time_scale` + `paused` (debug keys), and `day_count` (completed days,
  drives the moon phase). Hooks for later plans: `clock_24h() -> (hour, min)`,
  `phase() -> DayPhase`, `sun_altitude()`.
- `WeatherAtmosphereModifiers` — the weather-plan hook, currently the neutral
  identity: `cloud_coverage = 1.0`, `cloud_darkness = 0.0`,
  `fog_density_mult = 1.0`, `sun_dimming = 1.0`. Every field is consumed by
  `evaluate`, so a weather plan only has to write this resource.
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
Catmull-Rom, so midnight wraps continuously. The **noon keyframe is calibrated
to reproduce the legacy fixed values exactly** (sun light
`[0.81, 0.792, 0.765]`, torch `[0.65, 0.403, 0.182]`, `min_ambient 0.13`,
ambient 350/white, horizon = the old `SKY_COLOR` in linear), which is what
keeps `smoke_test.png` byte-stable across the refactor.

System chain (`atmosphere::build`, interactive + LOD modes):
`advance_day_night` → `evaluate_atmosphere` → `sync_voxel_material` /
`sync_directional_light` / `sync_ambient_light`, running
`.after(lod_manager::sync_lod_fog)` (fog geometry first, colors land after).
`sync_voxel_material` writes sun/torch/min_ambient/fog colors into the block
material; `sync_directional_light` cross-fades the Bevy `DirectionalLight`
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

Bevy's own lighting no longer touches the terrain: chunks are lit by the
vertex channels. `DirectionalLight` + `GlobalAmbientLight { brightness: 350 }`
remain for lit `StandardMaterial` props (break debris; the crack overlay uses
`unlit: true`), and the atmosphere chain drives their color, illuminance, and
rotation (see above).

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
- Fog *geometry* (`fog_start`/`fog_end`, `detail_fade_*`) is still pushed by
  `lod_manager::sync_lod_fog` sized to the outer LOD ring (`lod.md`); the
  atmosphere chain runs after it so colors always land on current geometry.
- The smoke test deliberately has neither sky module nor fog (dark background
  keeps geometry/tiling verification unambiguous); the LOD smoke test runs
  the full sky + cloud chain.

## Camera

Interactive: the player entity holds `Camera3d::default()` plus an explicit
`Projection::Perspective` with `far = 4000.0` — mountain peaks at y = 220 are
visible from far beyond Bevy's default 1000-unit far plane, and the outer
Lod3 ring reaches ~1536 units. Smoke test:
fixed camera (see smoke-test.md). Default tonemapping needs the
`tonemapping_luts` feature — see bevy-020-gotchas.md.

## Mesh attribute path

`to_bevy_mesh` (client-world-sync.md) writes POSITION, COLOR (light), UV_0
and `ATTRIBUTE_BLOCK`; normals are dropped since the shader is unlit. If a
chunk renders magenta, a `block_id` is outside the palette; if it renders
unlit-flat, check that the light channels are non-zero (i.e. that the world
was relit).
