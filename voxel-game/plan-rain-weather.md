# Plan: Rain & Dynamic Weather Effects

## 1. Goal & Scope

Build a generalized, high-performance dynamic weather system supporting smooth transitions between `Clear`, `Overcast`, `Rain`, and `Storm` (plus optional high-elevation `Snow`), featuring:
- **Weather state machine**: deterministic or time-driven transitions with smooth intensity curves (no abrupt pop-in).
- **GPU-driven rain & snow precipitation**: camera-anchored instanced/batched rain streaks (and snowflakes above `snow_line_y`) in a single draw call, with **voxel-column roof occlusion** so rain never falls through roofs, caves, or cliff overhangs!
- **Ground splash particles**: lightweight pooled splash rings/droplets where rain strikes exposed top surfaces near the player.
- **World & atmosphere reaction**: darkened/thickened clouds, reduced sun intensity, tighter misty horizon fog, wet-surface darkening/sheen on sky-exposed terrain, wind sway boost, and dramatic lightning flashes during storms.

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `voxel_client::material::VoxelLightMaterial` controls terrain shading and distance fog (`fog_start`, `fog_end`, `fog_color`).
- `voxel_core::world::VoxelWorld` stores loaded `Lod0` chunks around the player and their per-cell skylight (`skylight == 15` directly identifies every air cell with an unobstructed path to the sky!).
- **Key architectural insight**: Because `voxel_core::lighting` already maintains exact column skylight (`skylight == 15` iff no solid block exists above `(x, y, z)`), we can build a tiny **64×64 heightmap / rain-occlusion texture** around the player in microseconds with zero raycasts!

### Hooks for other plans
- **Day-Night & Clouds (`plan-day-night-clouds.md`)**: weather writes `WeatherAtmosphereModifiers { cloud_coverage, cloud_darkness, sun_dimming, fog_density_mult }` so storms thicken clouds and dim the sky cleanly. (If not yet implemented, weather directly modulates `VoxelLightMaterial`'s `sun_color`, `fog_start`, `fog_end`, `fog_color`, and `ClearColor`.)
- **Cinematic Lighting (`plan-cinematic-lighting.md`)**: weather drives `wetness: f32` (ramps up during rain, dries out slowly after rain stops) for wet glossy stone/grass reflections.
- **Water (`plan-water-volumes.md`)**: weather feeds `rain_intensity` to `WaterMaterial` for raindrop surface ripples.
- **Terrain (`plan-terrain-mountains-cliffs.md`)**: above `snow_line_y`, precipitation streaks morph into slower, drifting snowflakes.
- **Vegetation (`plan-micro-voxel-vegetation.md`)**: weather exposes `wind_strength: f32` and `wind_dir: Vec2` for storm-bent grass and tree canopies.

---

## 3. Architecture & Data Flow

```
WeatherState (Resource):
  - current / target WeatherKind { Clear, Overcast, Rain, Storm }
  - transition_t: f32, timer: f32, auto_cycle: bool
  - rain_intensity: f32 (0..1)
  - wetness: f32 (0..1, lags behind rain — wets fast, dries slowly)
  - wind_dir: Vec2, wind_strength: f32
  - lightning_flash: f32 (0..1 decaying spike)
       │
       ├──► update_rain_heightmap (runs only when camera moves ≥ 1 cell or world edits occur):
       │      Scans 64×64 XZ window around camera in SharedWorld (Lod0 chunks)
       │      Finds highest opaque Y per column (or uses skylight==15 boundary)
       │      Uploads 64×64 R32Float (or R16Float) texture to GPU (`rain_occlusion_tex`)
       │
       ├──► RainMaterial (1 single draw call, camera-snapped volume):
       │      Pre-built static mesh of ~4,000–8,000 billboarded streak quads in a 48×32×48 box
       │      Vertex shader wraps particles modulo box around camera + wind slant + fall speed
       │      Fragment/Vertex clips any particle with `world_pos.y < sample(rain_occlusion_tex, xz)`
       │      Zero CPU particle loop per frame!
       │
       ├──► SplashEffect (lightweight pooled quads or GPU shader):
       │      Spawns short-lived ground splash rings on exposed surfaces within 18m of player
       │
       └──► Atmosphere / Material Sync:
              Modulates fog, sun/ambient, lightning sky flash, wetness uniform
```

---

## 4. Detailed Implementation Steps

### Step 1: Generalized `WeatherState` & State Machine (`crates/voxel_client/src/weather.rs`)
1. Define `WeatherKind`: `Clear`, `Overcast`, `Rain`, `Storm`.
2. Define a data-driven `WeatherProfile` struct for each kind:
   - `rain_intensity`, `cloud_coverage`, `cloud_darkness`, `fog_scale` (e.g. `1.0` clear → `0.45` storm), `sun_dimming` (`1.0` → `0.35`), `wind_strength`, `lightning_rate`.
3. `advance_weather(time, mut weather)`:
   - Smoothly interpolates active parameters toward the target `WeatherProfile` over `transition_secs` (default ~12 s).
   - Updates `wetness`: rises at `+0.08/s * rain_intensity` when raining, decays at `-0.025/s` when dry.
   - During `Storm`, triggers occasional `lightning_flash` spikes (sharp rise to `1.0`, multi-flicker exponential decay over ~0.35 s, temporarily brightening sky/sun/fog).
   - Provide CLI override (`--weather clear|rain|storm`) and a debug keybind (e.g. `P` or `F6`) to cycle weather states immediately during testing.
   - Smoke tests default to `WeatherKind::Clear` (`auto_cycle: false`) so baseline screenshots stay 100% deterministic.

### Step 2: Voxel-Column Rain Occlusion Map (`weather.rs`)
1. Create a `64×64` `TextureFormat::R32Float` (or `R16Unorm` scaled to `0..256`) `Image` asset storing the highest blocking surface `Y` for every `(x, z)` in `[cam_x - 32, cam_x + 32) × [cam_z - 32, cam_z + 32)`.
2. Recompute only when the player's integer `(floor(cam.x), floor(cam.z))` changes OR when chunks are dirtied (e.g. player builds a roof over their head!).
3. **Fast scan**: lock `SharedWorld` once per update, iterate the 64×64 columns, and scan downward from the highest loaded chunk's top until hitting the first opaque cell (`blocks::is_opaque` / `!cell.is_air()`). For 4,096 columns × ~16–32 checked cells on average, this takes **< 0.15 ms** on CPU and can be further accelerated by checking `skylight == 15` or caching per-chunk 32×32 heightmaps!
4. Pass `occlusion_origin_xz: vec2<f32>` into `RainMaterial` so the shader maps `world_pos.xz` directly into `[0, 1]` UV of the occlusion texture.

### Step 3: Single-Draw-Call GPU Precipitation (`assets/shaders/rain.wesl`)
1. At startup, procedurally build ONE static `Mesh` containing `N = 6,000` camera-facing vertical streak quads (24,000 vertices, 36,000 indices):
   - Each quad encodes its deterministic random seed position `(rx, ry, rz) ∈ [0, 1)³` in `POSITION` and its quad corner `(-0.5..0.5, -0.5..0.5)` in `UV_0`.
   - Attach this mesh to a single entity with `FrustumCulling` disabled (`bevy::camera::visibility::NoFrustumCulling`, since vertices are wrapped around the camera in the vertex shader!).
2. In `rain.wesl`:
   - **Vertex shader**:
     - Hide excess streaks when `rain_intensity < 1.0`: use a deterministic per-particle threshold (`particle_id_hash > rain_intensity`) to collapse inactive quads to zero area (smooth density scaling from light drizzle to torrential downpour!).
     - Wrap particle position around `camera_pos` inside a `48 × 32 × 48` box using `fract(seed_pos - vec3(wind_x, fall_speed, wind_z) * time - camera_pos / box_size)`.
     - Sample `rain_occlusion_tex` at `(world_pos.xz - occlusion_origin_xz) / 64.0`. If `world_pos.y < roof_y`, collapse quad to zero area (instant, pixel-exact roof/cave occlusion!).
     - Billboard the quad horizontally toward the camera along the camera's right vector, stretched along the velocity vector `normalize(vec3(wind_x, -fall_speed, wind_z))` (long thin streaks for rain; small square tumbling flakes when `world_pos.y > snow_line_y`).
   - **Fragment shader**:
     - Soft elliptical/linear alpha gradient along UV, tinted by `mix(fog_color, sun_color, 0.35) + lightning_flash`, faded near the box edges and near the camera (`smoothstep(0.6, 2.0, dist)`) so drops don't pop in front of the lens.
   - `AlphaMode::Blend`, `depth_write_enabled = false`, `enable_prepass() = false`.

### Step 4: Ground Splashes & Surface Wetness
1. **Ground splashes**: build a second lightweight GPU mesh of `~1,000` horizontal quads wrapped in a `24 × 24` XZ box around the camera, snapped to `y = sample(rain_occlusion_tex, xz) + 0.03` in the vertex shader!
   - Animate each splash quad on a staggered 0.35 s phase (`fract(time * 2.8 + hash)`) as an expanding/fading ring.
   - Automatically skips roofs above the camera (`roof_y > camera_pos.y + 12.0`) and skips areas where `rain_intensity == 0`.
   - Total CPU cost: **0.00 ms** (1 single draw call!).
2. **Wetness in `voxel_light.wesl`**:
   - Add `wetness: f32` (shared with `plan-cinematic-lighting.md`; if that plan isn't done yet, still darken sky-exposed albedo by `mix(1.0, 0.78, wetness * smoothstep(0.6, 0.95, input.light.r))` so rain visibly dampens outdoor ground while dry cave interiors stay untouched!).

---

## 5. Performance & Generalization Strategy

- **Zero per-particle CPU simulation**: both rain streaks and ground splashes run 100% on the GPU in 2 static draw calls total (~0.2 ms GPU time), scaling effortlessly to 8,000+ drops at 120+ FPS.
- **Event-driven heightmap upload**: the 64×64 occlusion texture only updates when the player crosses a 1-block boundary or edits a block — idle frames do zero world locking.
- **Generalized precipitation**: switching between rain, drizzle, storm, and high-altitude snow is purely parameter-driven in the same shader (streak length, fall speed, wobble, alpha).
- **Clean decoupling**: `WeatherState` writes modifiers; atmosphere, terrain shader, water, and vegetation simply read `Option<Res<WeatherState>>` or shared modifier structs.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **`NoFrustumCulling`**: because the rain & splash meshes wrap around the camera in the vertex shader, their local AABB is tiny `[0, 1]³`. Attach `bevy::camera::visibility::NoFrustumCulling` (verify exact module path in Bevy 0.20) or update their `Transform` to `camera.translation` every frame so Bevy doesn't frustum-cull the rain!
- **Vertex-stage texture sampling**: WebGPU/WGSL allows `textureSampleLevel(tex, samp, uv, 0.0)` in the vertex shader (never `textureSample`, which is fragment-only!). Use `textureLoad` with integer texel coords for `R32Float` (note: `R32Float` is non-filterable without a feature flag, so `textureLoad` with `Nearest` or `R16Unorm` avoids wgpu filterable-float validation errors!).
- **Single uniform binding `0`**: pack all `RainMaterial` uniforms at `#[uniform(0)]`, matching WGSL order and alignment.
- **Smoke test stability**: keep `--smoke-test` and `--smoke-test-lod` on `WeatherKind::Clear` by default; support `--weather storm` for visual verification.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test`)**:
   - `weather`: smooth transition interpolation between `Clear` → `Rain` → `Storm` → `Clear`; wetness rises faster than it dries; lightning flash decays to `0.0`.
   - `occlusion`: helper computing 64×64 column heights over a mock `VoxelWorld` accurately detects an overhang roof and reports the roof `Y` instead of the floor `Y`.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → unchanged, exit 0, zero `ERROR` logs.
   - `VOXEL_SHOT=1 cargo run -p voxel_client -- --weather storm` → inspect `hud_check.png`: visible slanted rain streaks, wet darkened ground, misty fog, splashes on exposed ground, and **zero rain** inside a covered overhang/shelter.
3. **Docs to update**: `docs/rendering-and-assets.md`, `docs/architecture.md`, `docs/bevy-020-gotchas.md` (if `R32Float` `textureLoad` note is helpful).
4. **Commit**: single clean commit once all gates pass.
