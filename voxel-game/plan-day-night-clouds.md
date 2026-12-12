# Plan: Day-Night Cycle, Dynamic Atmosphere & Clouds

## 1. Goal & Scope

Expand the existing minimal `DayNight` resource (which currently only tints `sun_color`, `torch_color`, and `min_ambient` while leaving the sky a static `ClearColor(SKY_COLOR)`) into a complete, cohesive atmospheric day-night cycle featuring:
- **Dynamic procedural sky dome**: smooth zenith-to-horizon gradient, Rayleigh/Mie sunrise & sunset glow, visible sun disc, moon with phases, and twinkling night stars.
- **Synchronized lighting & horizon fog**: `VoxelLightMaterial`'s `fog_color`, `sun_color`, `torch_color`, `min_ambient`, plus `DirectionalLight` rotation/color/illuminance and `GlobalAmbientLight` all driven from one unified `AtmosphereState` resource.
- **Generalized cloud system**: multi-layered volumetric-style or thick voxel-styled GPU cloud layer floating high above the terrain, drifting with wind, lit dynamically by the sun/moon (golden-hour undersides, silver night edges), and fading smoothly into the horizon fog.

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `crates/voxel_client/src/material.rs`: `DayNight { day_length_secs: 240.0, time: 0.32 }` with `advance_day_night` and `sync_day_night`.
- `crates/voxel_client/src/lod_manager.rs`: `sync_lod_fog` hardcodes `fog_color = SKY_COLOR` (static light blue).
- `crates/voxel_client/src/main.rs`: sets `ClearColor(player::SKY_COLOR)` once at startup and spawns a static-angle `DirectionalLight`.
- `crates/voxel_client/assets/shaders/voxel_light.wesl`: blends distant terrain toward `material.fog_color`.

### Hooks for other plans
- **HUD UI (`plan-hud-ui.md`)**: reads `DayNight.time` (normalized `0.0..1.0`), `DayNight.day_count: u32`, and helper methods `DayNight::clock_24h() -> (u8, u8)` and `DayNight::phase() -> DayPhase` (`Dawn`, `Day`, `Dusk`, `Night`).
- **Cinematic Lighting (`plan-cinematic-lighting.md`)**: consumes `AtmosphereState::sun_dir: Vec3`, `moon_dir: Vec3`, `sun_color`, `sky_ambient_color`, and `horizon_color` for directional shadows, specular highlights, and aerial perspective.
- **Rain & Weather (`plan-rain-weather.md`)**: writes a `WeatherAtmosphereModifiers { cloud_coverage: f32, cloud_darkness: f32, fog_density_mult: f32, sun_dimming: f32 }` multiplier into the atmosphere evaluation so storms seamlessly darken clouds, mute the sun, and thicken fog without fighting `sync_day_night`.

---

## 3. Architecture & Data Flow

```
DayNight (time, day_length_secs, day_count, paused, time_scale)
   + WeatherAtmosphereModifiers (default neutral)
       │
       ▼  evaluate_atmosphere()  (pure function, unit-testable)
AtmosphereState (Resource):
  - sun_dir: Vec3, moon_dir: Vec3, sun_elevation: f32
  - zenith_color, horizon_color, sun_disc_color, fog_color: LinearRgba
  - sun_light_color, torch_light_color: LinearRgba, min_ambient: f32
  - cloud_lit_color, cloud_shadow_color, cloud_coverage, cloud_speed
       │
       ├──► sync_voxel_material: updates VoxelLightMaterial uniforms (sun/torch/ambient/fog_color)
       ├──► sync_directional_light: rotates DirectionalLight to match sun_dir (or moon_dir at night)
       ├──► sync_sky_dome: updates SkyMaterial uniforms (follows camera translation, renders behind world)
       └──► sync_clouds: updates CloudMaterial uniforms (world-space XZ scrolling, sun-lit shading, horizon fade)
```

### Design principle: Single Source of Truth
`sync_lod_fog` in `lod_manager.rs` should **only** own `fog_start`, `fog_end`, `detail_fade_start`, `detail_fade_end` (geometry-driven distances). `fog_color` is owned exclusively by the atmosphere system so day/night and weather never fight `lod_manager` over `fog_color`.

---

## 4. Detailed Implementation Steps

### Step 1: `AtmosphereState` & Keyframe Curves (`crates/voxel_client/src/atmosphere.rs`)
1. Create a dedicated `atmosphere.rs` module (moving/re-exporting `DayNight` from `material.rs` or keeping `DayNight` in `atmosphere.rs` and importing it where needed).
2. Add `day_count: u32`, `paused: bool`, and `clock_24h() -> (u8, u8)` to `DayNight` (0.0 = 00:00 midnight, 0.25 = 06:00 sunrise, 0.5 = 12:00 noon, 0.75 = 18:00 sunset).
3. Define a **keyframe LUT** (e.g., 6–8 time-of-day stops: Midnight `0.0`, Pre-Dawn `0.21`, Sunrise `0.26`, Morning `0.33`, Noon `0.50`, Golden Hour `0.71`, Sunset `0.76`, Dusk `0.81`) with cyclic cubic/Hermite interpolation for:
   - `zenith_color`, `horizon_color`, `fog_color`
   - `sun_light_color`, `torch_light_color`, `min_ambient`
   - `cloud_lit_color`, `cloud_shadow_color`
   - `star_visibility` (smoothly 1.0 at night, 0.0 during day)
   Using a data-driven keyframe table makes color grading trivial to tune and generalize, and preserves the calibrated linear-range rule from `docs/rendering-and-assets.md` (noon top-face ≈ 1.0 linear so AO gradients never blow out).
4. Compute orbital vectors:
   - `sun_angle = time * TAU - FRAC_PI_2` (rises in `+X` East, arcs overhead with a slight `Z` tilt of ~20° so north/south faces also get subtle angle variation, sets in `-X` West).
   - `moon_dir = -sun_dir`.
   - Active `DirectionalLight` tracks `sun_dir` when `sun_elevation > -0.05`, and smoothly cross-fades illuminance down and flips to `moon_dir` (cool dim moonlight) at night.

### Step 2: Procedural Sky Dome (`assets/shaders/sky_dome.wesl`)
1. Create a custom `Material` (`SkyMaterial`) bound to an inverted sphere (or large cube/icosphere mesh, radius `~3000.0`, spawned at startup in interactive & LOD-smoke modes, **omitted** in the `--smoke-test` diorama).
2. Keep the sky dome centered on the active camera's translation each frame (never rotated) so the player can never fly out of it.
3. Configure pipeline state on `SkyMaterial`:
   - `enable_prepass() -> false`, `enable_shadows() -> false`
   - `cull_mode = None` (or `Some(Face::Front)` for inside-out sphere)
   - `depth_write_enabled = false`, `depth_compare = CompareFunction::GreaterEqual` (Bevy uses reverse-Z! Verify depth compare: in Bevy reverse-Z, far plane = `0.0`, near = `1.0`, so sky rendered at `z = 0.0` with `GreaterEqual` draws strictly behind all geometry without clipping!).
4. In `sky_dome.wesl`:
   - Compute view ray `dir = normalize(in.local_pos)`.
   - Sky vertical gradient: `mix(horizon_color, zenith_color, pow(saturate(dir.y), 0.55))`.
   - Horizon Mie/sunrise scatter band: boost warm horizon tint near `dot(dir, sun_dir)` when `sun_elevation` is low (`abs(sun_elevation) < 0.35`).
   - Crisp sun disc (`smoothstep` on `dot(dir, sun_dir)`) + soft corona halo.
   - Moon disc on `dot(dir, moon_dir)` with simple analytical phase shading (driven by `day_count % 8`).
   - Procedural starfield for `dir.y > 0.0` when `star_visibility > 0.0`: hash 3D grid cells on the unit sphere (`floor(dir * 180.0)`) for crisp, non-stretching stars with subtle time-based twinkle.
   - Below horizon (`dir.y < 0.0`): blend cleanly into `fog_color` so there is zero seam beneath the terrain horizon.

### Step 3: Generalized Cloud Layer (`assets/shaders/clouds.wesl`)
1. Design a **GPU-evaluated layered cloud plane/slab** (fast, zero CPU meshing per frame, infinite world coverage):
   - Spawn a high-altitude horizontal quad/mesh (e.g. `y = 260.0`, above max mountain height, extent `±2400` units, centered on camera XZ snapped to a grid cell to avoid shimmer).
   - **Two rendering modes (configurable via `CloudConfig`)**:
     - **Default (Volumetric-Lite Raymarched Slab — 6 to 8 steps)**: in the fragment shader, intersect the camera ray with a horizontal slab `[cloud_base_y, cloud_top_y]` (e.g. `250.0..285.0`) and march 6–8 steps through a 2D/3D tiled FBM noise texture (or analytical value-noise FBM) scrolled by `wind_offset = wind_vel * elapsed_secs`.
     - Compute cheap directional self-shadowing (1–2 sample steps toward `sun_dir` inside the slab) + Henyey-Greenstein forward scattering (silver lining around the sun!) + Beer's law transmittance.
     - Blend lit cloud color (`cloud_lit_color`) and shaded underside (`cloud_shadow_color`), then fade alpha smoothly to `0.0` over `[fog_start, fog_end]` so clouds dissolve seamlessly into the horizon fog.
   - Use `AlphaMode::Blend`, `depth_write_enabled = false`, `cull_mode = None` (visible both from below and from mountain peaks above!).
2. **Optional Cloud Shadow Projection on Terrain** (super high visual impact, near-zero cost):
   - Sample the exact same 2D cloud density function (or precomputed 256×256 tileable cloud noise texture) in `voxel_light.wesl` at `world_pos.xz + wind_offset - sun_dir.xz * height_proj`, gently modulating `sun_color` by `mix(1.0, 0.72, cloud_shadow)` when `sun_elevation > 0.05`.
   - Keep this toggleable via a uniform `cloud_shadow_strength` (0.0 in `--smoke-test` diorama).

### Step 4: Integration & Debug Controls
- Add optional interactive time controls (or CLI `--time 0.25` / `--day-length 240`) so testing dawn, noon, sunset, and midnight is instantaneous.
- Keep `DayNight::frozen(0.5)` for `--smoke-test` and `--smoke-test-lod` so existing baseline screenshots remain deterministic, and add a `--time <0..1>` CLI flag to capture sunset/night verification shots.
- Remove `fog_color = SKY_COLOR` from `lod_manager::sync_lod_fog` so `atmosphere::sync_atmosphere` is the sole owner of `fog_color` and `ClearColor`.

---

## 5. Performance & Generalization Strategy

- **Zero CPU work per frame for sky & clouds**: sky dome is 1 draw call (low-poly sphere/cube), cloud slab is 1 draw call (single oversized quad).
- **Precomputed 2D tileable noise texture** (256×256 RGBA8 generated once at startup in Rust: R = low-freq Perlin, G = high-freq detail, B = Worley/billow, A = curl/erosion): sampling a tiny hardware-filtered 2D texture in `clouds.wesl` is 5–10× faster than evaluating 3D procedural noise per raymarch step and gives richer billowing clouds.
- **Dirty-check uniform updates**: only mutate `Assets<VoxelLightMaterial>` / `Assets<SkyMaterial>` when values change beyond epsilon (matching the existing pattern in `material.rs`).
- **System ordering**: run `(advance_day_night, evaluate_atmosphere, sync_atmosphere, sync_sky_and_clouds).chain()` after `lod_manager::sync_lod_fog` so `fog_start`/`fog_end` are already current when `clouds` reads them.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **WESL syntax**: shaders must be `.wesl` in `crates/voxel_client/assets/shaders/` (see `docs/bevy-020-gotchas.md`).
- **Single uniform binding**: all `#[uniform(0)]` fields in `SkyMaterial` and `CloudMaterial` MUST share binding index `0`, with WGSL struct fields in the exact same order and names (watch 16-byte alignment / `vec4` padding!).
- **Reverse-Z depth**: Bevy 0.20 uses reverse-Z (`0.0` = far, `1.0` = near). For the sky dome, output `clip_pos.z = 0.0` (or `clip_pos.w * 0.0`) with `CompareFunction::GreaterEqual` and `depth_write_enabled = false`.
- **No `ERROR` logs**: wgpu validation errors still exit 0; always check stderr/stdout for `ERROR` after running `--smoke-test` and `--smoke-test-lod`.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test`)**:
   - `atmosphere`: keyframe interpolation continuity across midnight wrap (`0.99 -> 0.01`), `sun_dir` unit length, `clock_24h()` accuracy (`0.0 -> 00:00`, `0.25 -> 06:00`, `0.5 -> 12:00`, `0.75 -> 18:00`), `WeatherAtmosphereModifiers` neutral identity.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → `smoke_test.png` unchanged, exit 0, zero `ERROR`.
   - `cargo run -p voxel_client -- --smoke-test-lod` → `smoke_test_lod.png` shows sky gradient, clouds fading cleanly into horizon fog, zero seam between sky and fog.
   - Capture additional interactive shots via `VOXEL_SHOT=1 --time 0.26` (sunrise), `--time 0.75` (sunset), `--time 0.0` (night with moon, stars, and glowing lanterns).
3. **Docs to update**: `docs/rendering-and-assets.md`, `docs/architecture.md`, `docs/lod.md`.
4. **Commit**: single clean commit once all gates pass.
