# Bevy 0.20 Gotchas (learned the hard way)

Landmines hit while bringing this project up on Bevy 0.20.1. Check here
before debugging anything rendering- or input-related.

## Features: the spec list is not enough

Beyond the obvious render features, these are REQUIRED (see
build-and-toolchain.md for the full list):

- **`tonemapping_luts`** — without it, default `Camera3d` tonemapping
  ("TonyMcMapFace") fails and the main pass silently renders EVERYTHING
  magenta via a debug fallback fragment. This cost hours: the error is only
  logged with `bevy_log` enabled.
- **`bevy_log`** — otherwise all engine warnings/errors are swallowed.
  First thing to enable when debugging.
- **`zstd_rust`** (or `zstd_c`) — `bevy_image` fails to compile without a
  zstd backend choice.
- `bevy_anti_alias`, `bevy_post_process`, `bevy_image` — pulled by the
  `3d` umbrella in normal setups; needed explicitly with
  `default-features = false`.
- **`bevy_ui_render`** — in 0.20 the UI renderer is a SEPARATE crate from
  `bevy_ui` (which is layout/logic only). With `default-features = false`,
  enabling just `bevy_ui` spawns `UiPlugin` (layout runs, no errors) but
  NOTHING DRAWS UI — nodes are invisible with zero warnings. Add
  `bevy_ui_render` for `UiRenderPlugin`. This cost a long debug loop on the
  crosshair: pixel-scan the screenshot center before suspecting your own
  layout math.
- **`bevy_text` + `default_font`** — needed for any UI `Text` (the debug HUD).
  Under `default-features = false`, omitting `default_font` leaves text
  silently invisible with no warnings. Also note the bundled FiraMono subset
  omits `°`, so the HUD prints `deg`.
- `bevy_gilrs` — gamepad support (GilrsPlugin auto-included in
  DefaultPlugins). Its `libudev-sys` build dep needs pkg-config to find
  libudev; this box has the runtime `.so.1` but no `libudev-dev` — see
  build-and-toolchain.md for the shim.

## Gamepad API (0.20)

- `Gamepad` is a component on auto-spawned entities: `Query<&Gamepad>`,
  `gamepad.digital()` → `&ButtonInput<GamepadButton>`,
  `gamepad.get(GamepadButton::LeftTrigger)` → analog `f32`,
  `left_stick()/right_stick()` → `Vec2`. **Stick-up is +Y on Linux**:
  evdev's ABS_Y is inverted at the source, and gilrs re-flips it
  (`IS_Y_AXIS_REVERSED = true` on the linux platform backend), so pushing
  up reads `+1.0`. Do not negate again (cost a user-visible bug).
- `Gamepad`, `GamepadButton` are in the prelude; rumble types
  (`GamepadRumbleRequest`, `GamepadRumbleIntensity`) need explicit
  `bevy::input::gamepad::` imports. Rumble =
  `commands.write_message(GamepadRumbleRequest::Add { gamepad: Entity,
  duration, intensity })`.

## EntityCommands in 0.20

- `EntityCommands` has NO `add_child`/`with_child`. Use
  `commands.entity(parent).queue(|mut e: EntityWorldMut| { e.add_child(child); })`
  — note the closure must return `()` (`add_child` returns `&mut Self`, so
  brace it, don't use it as a tail expression).

## Events are now *messages* (0.20 ECS rework)

- Send app exit: `commands.write_message(AppExit::Success)` (not
  `send_event`).
- Screenshot completion event is **`ScreenshotCaptured`** at
  `bevy::render::view::screenshot` (not `ScreenshotSaved`); flow is
  `spawn(Screenshot::primary_window()).observe(save_to_disk(path))`.
- Raw input deltas are messages too: `MessageReader<MouseMotion>`
  (`bevy::input::mouse::MouseMotion`).

## Input API locations

- `ButtonInput`, `KeyCode`, `MouseButton` arrive via `bevy::prelude`
  (re-exported from `bevy_input::prelude`). `bevy::input::ButtonInput`
  works; `bevy::input::KeyCode`/`MouseButton` root re-exports are PRIVATE.
- `bevy::input::button_input` module is private — don't import from it.
- Cursor locking is the `CursorOptions` component on the window entity
  (`grab_mode = CursorGrabMode::Locked`; X11 falls back to Confined).

## Mesh/material component wrappers

- Entities take `Mesh3d(handle)` + `MeshMaterial3d(handle)` — the old
  `Handle<Mesh>`/`StandardMaterial` bundle fields are gone.

## Constructors & renames

- `Mesh::new(PrimitiveTopology::TriangleList, default())`; indices via
  `insert_indices(Indices::U32(vec))`; `ATTRIBUTE_COLOR` is **Float32x4**.
- `Transform`/`GlobalTransform` have NO `from_scale_rotation_translation` —
  use struct literals / `from_xyz` / `GlobalTransform::from(transform)`.
- `Image::new_fill(size, dimension, pixel, format, usages)` with
  `image.data: Option<Vec<u8>>`; samplers at `bevy::image::{ImageSampler,
  ImageSamplerDescriptor, ImageAddressMode}`, ctor
  `ImageSamplerDescriptor::nearest()`.
- Shape primitives live in `bevy::shape` (e.g. `bevy::shape::Cuboid::new(x,
  y, z)` implements `Into<Mesh>`).
- Gizmos: `gizmos.cube(transform, color)` draws a unit cube × transform
  scale (use for selection boxes); no `wireframe_cuboid` helper.

## Custom `Material` + WESL shaders (0.20)

All four of these produced a validation error, not a compile error, and the
app quits with `Quitting the application due to Validation RenderError` while
still exiting 0 — always grep the log for `ERROR`, never trust the exit code
alone.

- **Shaders are `.wesl`, not `.wgsl`.** Entry points are plain `@vertex`/
  `@fragment` functions in one file; imports look like
  `import bevy_pbr::render::mesh_functions::{get_world_from_local,
  mesh_position_local_to_clip};`, and conditional blocks are `@if(DEF)` lines
  rather than `#ifdef`. Bind group 3 is spelled
  `@group(constants::MATERIAL_BIND_GROUP)` (no import needed).
- **Asset paths resolve against the CRATE's `assets/` dir**, not the
  workspace's: `crates/voxel_client/assets/shaders/foo.wesl`. Putting it at
  `voxel-game/assets/` logs `Path not found: .../crates/voxel_client/assets/…`.
- **…and that resolution only works when the process is launched the way
  `cargo run` launches it.** Bevy derives the asset root from the executable's
  location, so `cd target/debug && ./voxel_client` makes it look in
  `target/debug/assets/` instead. The shader silently fails to load, every
  chunk pipeline fails to prepare, and the window shows **nothing but the
  clear color** — while `StandardMaterial` props (crack overlay, debris) still
  render, which makes it look like a meshing bug rather than an asset bug.
  Fix: bake the real directory in at startup with
  `AssetPlugin { file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets") }`
  (`file_path` is a plain `String`, and it is `join`ed onto the base path, so
  an absolute path replaces it). Verified by running the smoke test from
  `target/debug/` and from `/`.
- **Multiple `#[uniform(n)]` fields only merge into one buffer when they share
  the SAME binding index.** `#[uniform(0)] a, #[uniform(1)] b` creates two
  separate buffers; a WGSL struct with three members at binding 0 then fails
  with `Buffer structure size 48 … greater than the given min_binding_size,
  which is 16`. Put all uniform fields at `#[uniform(0)]`, and keep the WGSL
  member names/order identical to the Rust fields.
- **A texture array needs its dimension declared**: `#[texture(3, dimension =
  "2d_array")]`. The default is `2d`, and a D2Array view fails with `Texture
  binding 3 expects dimension = D2`. Valid values: `1d`, `2d`, `2d_array`,
  `3d`, `cube`, `cube_array`.
- **WGSL binding indices must equal the Rust `AsBindGroup` indices.** The
  shader's `@binding(n)` is not independent: mismatch gives `Shader global
  ResourceBinding { group: 3, binding: 1 } is not available in the pipeline
  layout`.
- `Material` has **no required methods** (the trait is `Asset + AsBindGroup +
  Clone`), so `#[derive(Asset, TypePath, AsBindGroup)]` + the two shader-path
  overrides is the minimum. Register with
  `app.add_plugins(MaterialPlugin::<T>::default())`.
- `enable_prepass() -> false` opts a material out of the depth/normal prepass
  (and therefore out of shadow-map rendering, which reuses that pipeline).
  `enable_shadows() -> true` IS read in 0.20.1 (`bevy_pbr/src/render/light.rs`
  gates shadow-caster collection on it) — set BOTH true to cast shadows. The
  per-light switch is `DirectionalLight.shadow_maps_enabled` (there is no
  `shadows_enabled` field).
- **A custom material that enables the prepass needs a custom
  `prepass_vertex_shader`.** `specialize` runs for the prepass pipeline too
  and overwrites `descriptor.vertex.buffers`, but Bevy's stock prepass shader
  reads its own attribute locations (UV at 1, normal at 3) — with a voxel
  layout (UV at 2, block at 3, normal at 4) that is a validation error. Fix:
  a minimal position-only prepass shader (`voxel_prepass.wesl`) reading ONLY
  POSITION at location 0. The prepass is depth-only here (no
  `NormalPrepass`/`MotionVector` components), so no prepass fragment is
  needed.
- **A custom fragment can sample Bevy's cascaded directional shadows
  directly**: `import bevy_pbr::render::shadows::fetch_directional_shadow;`
  then `fetch_directional_shadow(light_id, world_pos_vec4, normal, view_z,
  frag_coord.xy)`. The shadow textures (view group 0, bindings 5/6) and the
  `SHADOW_FILTER_METHOD_HARDWARE_2X2` define are unconditional in the mesh
  pipeline layout, so the call is safe even with no shadows configured — with
  `num_cascades = 0` it returns 1.0. `view_z` =
  `dot(vec4(view.view_from_world[0..2].z, [3].z), vec4(world_pos, 1))`.
- **WGSL has no swizzle assignment**: `color.rgb += x` is a *parse* error
  (`cannot assign to this expression`), not a type error. Write
  `color = vec4<f32>(color.rgb + x, color.a)`.
- **`R32Float` textures are non-filterable**: `textureSample` on one is a
  validation error. Read it with `textureLoad(tex, vec2<i32>, 0)` (legal in
  the *vertex* stage, unlike `textureSample`) and clamp the texel coords
  yourself. The weather roof-height map (`weather.rs` + `rain.wesl` /
  `splash.wesl`) works exactly like this: `#[texture(1)]` with no sampler.
- **Camera-following FX meshes need `NoFrustumCulling`**
  (`bevy::camera::visibility::NoFrustumCulling`): the rain/splash meshes are
  positioned entirely in the vertex shader from seeds packed into POSITION,
  so their CPU-side `Aabb` is a tiny [0,1]³ at the origin and they get
  frustum-culled the moment the camera looks anywhere else. `NoCpuCulling` is
  NOT the escape hatch here — it only applies to the GPU-preprocessing /
  meshlet path, which this project does not enable.
- **Custom vertex attributes** need three coordinated pieces: a
  `MeshVertexAttribute::new("Name", <high random id>, VertexFormat::Float32)`
  constant, `mesh.insert_attribute(ATTR, data)`, and a `specialize` that
  rebuilds the layout:
  `descriptor.vertex.buffers = vec![layout.0.get_layout(&[
  Mesh::ATTRIBUTE_POSITION.at_shader_location(0), ATTR.at_shader_location(1)
  ])?]`. There is no attribute reflection — the shader's `@location(n)` must
  match the `at_shader_location(n)` you chose, and attributes you don't list
  are silently dropped from the layout.
- Optional post-effects you can call from a custom fragment:
  `bevy_core_pipeline::tonemapping::tone_mapping(color, view.color_grading)`
  under `@if(TONEMAP_IN_SHADER)`, and
  `bevy_pbr::render::pbr_functions::apply_fog(view_bindings::fog, color,
  world_pos, view.world_position.xyz, frag_coord.xy)` under `@if(DISTANCE_FOG)`.
  Both defines are pushed by the mesh pipeline's own specialization, so they
  just work. `TONEMAP_IN_SHADER` is only set for non-HDR cameras; the default
  `Camera3d` is HDR and tonemaps in a post node instead.
- `Image::new_fill` with `depth_or_array_layers: N` and `TextureDimension::D2`
  produces a D2Array texture; sample it with `textureSample(tex, s, uv, layer)`.

## glam version

Workspace `glam` must match Bevy 0.20's (0.33). Two glam versions compile
side by side and then fail with confusing "expected Vec3, found Vec3" errors.

## Timing / GPU notes (this machine: RX 9070 XT, RADV)

- First-run shader compilation outlives dozens of frames; anything
  screenshot-gated must wait on wall-clock time, not frame count.
- "radv is not conformant" warning is benign.
- `RenderAssetUsages::default()` (MAIN|RENDER) is correct for CPU-built meshes.
