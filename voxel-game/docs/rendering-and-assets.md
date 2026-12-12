# Rendering & Assets (`voxel_client`: textures / material / day-night)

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

## `material.rs` — `VoxelLightMaterial`

A fully custom `bevy_pbr::Material` (not `ExtendedMaterial`), registered with
`MaterialPlugin::<VoxelLightMaterial>::default()` inside `material::build`,
which `world_sync::build` calls so both modes get it.

Shader: `crates/voxel_client/assets/shaders/voxel_light.wesl` (WESL, not
WGSL — see gotchas). Vertex + fragment entry points in one file.

Material bind group (group 3):

| binding | kind | contents |
|---|---|---|
| 0 | uniform | `sun_color`, `torch_color`, `min_ambient`, `fog_start`, `fog_end`, `fog_color`, `detail_fade_start`, `detail_fade_end` — all eight Rust fields are `#[uniform(0)]` so the derive merges them into ONE buffer; the WGSL member names must match the Rust field names |
| 3 | texture | `#[texture(3, dimension = "2d_array")]` mipmapped block array |
| 4 | sampler | nearest mag + trilinear min/mip + repeat |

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
direct   = (sun_color.rgb * light.r + torch_color.rgb * light.g) * ao_gain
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

## Day-night cycle (`material::DayNight`)

Resource with `day_length_secs` (default 240 s; 0 = frozen) and normalized
`time` (default 0.32; 0 midnight, 0.25 sunrise, 0.5 noon). `advance_day_night`
ticks it; `sync_day_night` converts it through the pure functions
`sun_color_at`, `torch_color_at`, `min_ambient_at` and writes them into the
material asset (only when a value actually changed, so the asset isn't
re-uploaded every frame). It also mirrors the sun onto the scene's
`DirectionalLight` so lit `StandardMaterial` props (break debris) fade with
the sky.

Calibration: at the zenith a fully sky-lit, unoccluded top face lands at ≈1.0
linear. Pushing the sun above that blows out the AO gradients through the
tonemapper — the first tuning pass did exactly that and the screenshot came
back flat. Below the horizon `sun_color_at` returns a dim cool moonlight
instead of black, so caves and night skies keep a skylight channel.

The smoke test uses `DayNight::frozen(0.5)` so the PNG is stable.

## Lighting (both modes)

Bevy's own lighting no longer touches the terrain: chunks are lit by the
vertex channels. `DirectionalLight` + `GlobalAmbientLight { brightness: 350 }`
remain for lit `StandardMaterial` props (break debris; the crack overlay uses
`unlit: true`), and `sync_day_night` drives the directional light's color and
illuminance.

## Sky & fog (interactive mode only)

- `ClearColor` = `player::SKY_COLOR` (light blue `srgb(0.56, 0.79, 0.95)`).
- Fog is owned by the **block material**, not the camera: `sync_lod_fog`
  pushes `fog_start/fog_end/fog_color` sized to the outer LOD ring
  (`lod.md`), so coarse and fine geometry fade identically into the sky
  color and the ring edge disappears at the horizon. Bevy's `DistanceFog`
  component was removed — the custom shader only honored it for voxel
  geometry anyway, and one fog source (the material) can't disagree with
  itself.
- The smoke test deliberately has neither (dark background keeps geometry/
  tiling verification unambiguous); the LOD smoke test sets `ClearColor`
  and lets the material fog run.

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
