# Architecture Overview

Multi-scale voxel engine: power-of-two block sizes (1/2/4) on a shared 1×1×1
grid, split into a Bevy-free simulation core and a Bevy 0.20 client.

## Workspace layout

```
voxel-game/
├── Cargo.toml                  # workspace: members + [workspace.dependencies] + lints
├── .cargo/config.toml          # clang + mold linker (see build-and-toolchain.md)
├── crates/
│   ├── voxel_core/             # pure simulation — NEVER depends on bevy
│   │   └── src/
│   │       ├── types.rs        # BlockSize, CellData, FaceDir, chunk constants
│   │       ├── chunk.rs        # 32³ flat cell storage + packed light bytes
│   │       ├── world.rs        # chunk map, cross-chunk place/remove, dirty flags
│   │       ├── lighting.rs     # dual-channel skylight/blocklight BFS + relight
│   │       ├── mesher.rs       # padded snapshot + greedy sub-face meshing, AO
│   │       ├── lod.rs          # LodLevel/LodChunk downsampling + override map
│   │       ├── raycast.rs      # DDA raycast + anchor resolution
│   │       └── terrain.rs      # deterministic multi-noise terrain generation
│   └── voxel_client/           # Bevy presentation layer
│       ├── assets/shaders/     # voxel_light.wesl, sky_dome.wesl, clouds.wesl
│       └── src/
│           ├── main.rs         # CLI (--smoke-test, --smoke-test-lod, --seed N,
│           │                   #   --time T, --day-length S)
│           ├── world_sync.rs   # async mesh pipeline + terrain streaming
│           ├── lod_manager.rs  # concentric LOD ring scheduler + fog sync
│           ├── atmosphere.rs   # day-night clock + AtmosphereState (all sky colors)
│           ├── weather.rs      # weather state machine + GPU rain/snow + splashes
│           ├── sky.rs          # sky dome + raymarched cloud layer + ClearColor
│           ├── material.rs     # VoxelLightMaterial (custom block material)
│           ├── player.rs       # first-person controller + interaction + HUD
│           ├── debris.rs       # break debris physics + fade-out
│           ├── textures.rs     # block texture array + cloud noise + palette
│           └── smoke_test.rs   # deterministic screenshot harness
└── docs/                       # this folder
```

## Dependency rules

- `voxel_client` → `voxel_core` (one direction only).
- `voxel_core` deps: `glam` and `noise` only. No Bevy, ever. This keeps
  `cargo test -p voxel_core` at ~10 ms with no window/GPU context.
- `glam` is pinned at workspace level (0.33) to match Bevy 0.20's glam —
  two glam versions in one build break type compat.

## Data flow (interactive mode)

```
 player input ──► player.rs systems ──► VoxelWorld mutations (via SharedWorld lock)
│                                  │ marks chunks dirty AND relights the
│                                  │ chunks whose light changed
 terrain: StreamingCenter ──► stream_terrain ──┤ (AsyncComputeTaskPool generates cells)
                                              ▼
 receive_terrain: spawn one insert+relight task per arrival on the compute
 pool (locks the world for that single bounded insert; relight no longer runs
 on the main thread)
                                              ▼
 queue_dirty_chunks: snapshot ≤4 dirty chunks/frame into PaddedChunk (cells
                     + light, under lock), spawn mesh_padded + to_bevy_mesh
                     on AsyncComputeTaskPool (no locks) — bakes smooth light
                     + AO into vertex colors
                                              │ mpsc channel
                                              ▼
 receive_meshes: ≤16/frame meshes.add + spawn/replace Mesh3d on chunk entities
 lod_manager: plan_lod_transitions (ring plan, ≤16 coarse meshing tasks on
              the compute pool: override > live chunk > procedural) ──mpsc──►
              receive_lod_meshes (atomic Mesh3d swap per coarse coord) →
              unload_far_lod0 (release 32³ memory once coarse is on screen)
                                              │
                                              ▼
 VoxelLightMaterial: albedo × (sun·skylight × cloud_shadow + torch·blocklight)
                     × face_shade + min_ambient, distance-fogged toward the
                     atmosphere's fog_color, sampled from the block texture array
sky dome + cloud slab: same AtmosphereState (gradient, sun/moon/stars; clouds
                     raymarched, dissolving into the same fog)
weather: WeatherState (state machine) ──► atmosphere modifiers, block wetness
                    (params0.z), water rain ripples (params0.w), fog band ÷
                    fog_density_mult; GPU rain/splash draw calls read a
                    64×64 roof-height map (exact voxel-column occlusion)
```

The world lives in `Arc<Mutex<VoxelWorld>>` (`SharedWorld`). Locks are held
only for short phases (snapshot under the main-thread lock; one bounded
insert+relight per terrain-arrival task); all heavy work (meshing, terrain
gen, relight) runs on the compute pool and returns results via `std::sync::
mpsc`. Every receive path has a per-frame budget so arrival bursts spread
across frames instead of spiking one.

Lighting is computed in the core, never in the shader: `lighting.rs` keeps two
4-bit channels per cell current on every edit, and the mesher converts them
into per-vertex values. The client only tints them with the day-night colors.

## System order (Update, per chain)

1. `player`: `mouse_look` → `gamepad_look` → `grab_on_click` →
   `apply_movement` → `exit_on_escape` → `landing_rumble` →
   `update_streaming_center` → `selection_gizmo` → `block_interaction` →
   `crack_overlay` → `crosshair_visibility` → `update_debug_hud`
   (+ `debris::debris_physics` unchained)
2. `world_sync` (two separate chains):
   - `queue_dirty_chunks` → `receive_meshes`
   - `stream_terrain` → `receive_terrain` (when terrain streaming is enabled)
3. `lod_manager` (after `receive_meshes`): `plan_lod_transitions` →
   `receive_lod_meshes` → `unload_far_lod0` → `sync_lod_fog`
4. `weather` (all modes, from `world_sync::build`): `advance_weather_system`
   → `sync_weather_modifiers` (`.before(evaluate_atmosphere)`); interactive
   visuals run after `evaluate_atmosphere`: `update_rain_heightmap` →
   `follow_rain` → `sync_rain_fx`
5. `atmosphere` (after `sync_lod_fog`): `advance_day_night` →
   `evaluate_atmosphere` → `sync_voxel_material` / `sync_directional_light` /
   `sync_ambient_light`
6. `sky` (after `evaluate_atmosphere`): `follow_camera` → `sync_sky_uniforms`
   → `sync_cloud_uniforms` → `sync_clear_color`

`atmosphere.rs` is the single source of truth for every sky-driven color: the
`DayNight` clock + `WeatherAtmosphereModifiers` evaluate into one
`AtmosphereState` per frame, and all consumers (block material sun/torch/fog
colors, `DirectionalLight`, `GlobalAmbientLight`, `ClearColor`, sky dome,
cloud layer, cloud shadows) read that one resource — they never re-derive
colors from the clock themselves.

## Detailed docs

- `world-model.md` — cell packing, anchors, placement/removal semantics
- `lighting.md` — dual-channel propagation, incremental relight, dirty lists
- `mesher.md` — padded snapshots, culling, greedy merge, AO, UV rules
- `raycast.md` — DDA + anchor math
- `terrain.md` — multi-noise terrain generation (mountains, cliffs, strata)
- `lod.md` — LOD rings: downsampling, coarse meshing, ring scheduler, fog
- `client-world-sync.md` — resources, channels, mesh pipeline
- `player-controls.md` — bindings, physics, interaction
- `rendering-and-assets.md` — texture array, custom material, atmosphere
  (day-night), weather (rain/snow), sky dome & clouds
- `smoke-test.md` — the screenshot verification harness
- `bevy-020-gotchas.md` — API landmines hit the hard way
- `build-and-toolchain.md` — linker, profiles, feature flags
