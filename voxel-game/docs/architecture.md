# Architecture Overview

Multi-scale voxel engine: power-of-two block sizes (1/2/4) on a shared 1×1×1
grid, combined with a 1km × 1km GPU-driven CDLOD island terrain, GPU grass, and
static baked tree sectors, split into a Bevy-free simulation core and a Bevy
0.20 client.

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
│   │       ├── world.rs        # sparse chunk map, place_block_sparse, dirty flags
│   │       ├── lighting.rs     # dual-channel skylight/blocklight BFS + relight
│   │       ├── mesher.rs       # padded snapshot + greedy sub-face meshing, AO
│   │       ├── lod.rs          # LodLevel/LodChunk downsampling + override map
│   │       ├── raycast.rs      # DDA raycast + anchor resolution
│   │       ├── terrain.rs      # deterministic multi-noise terrain field
│   │       ├── heightmap.rs    # 1km × 1km island heightmap bake + CDLOD quadtree
│   │       └── vegetation.rs   # island tree placement + 8×8 sector 3D/billboard meshes
│   └── voxel_client/           # Bevy presentation layer
│       ├── assets/shaders/     # terrain_gpu*.wesl, grass_gpu.wesl, voxel_light.wesl,
│       │                       # sky_dome.wesl, clouds.wesl, water.wesl, vegetation*.wesl,
│       │                       # rain.wesl, splash.wesl, ambient_fx.wesl
│       └── src/
│           ├── main.rs         # CLI (--smoke-test, --smoke-test-lod, --smoke-test-edit,
│           │                   #   --perf-test, --seed N, --time T, quality flags)
│           ├── world_sync.rs   # async sparse player-chunk mesh pipeline
│           ├── terrain_gpu.rs  # GPU CDLOD quadtree patches + height/normal textures + fog sync
│           ├── grass_gpu.rs    # 1-draw-call GPU-driven camera-following grass
│           ├── vegetation.rs   # VegetationMaterial (3D/billboard tree wind + shading)
│           ├── vegetation_manager.rs # 8×8 static tree sectors + visibility LOD + trunk colliders
│           ├── water.rs        # single flat WaterPlane + SSR/Beer-Lambert + underwater state
│           ├── atmosphere.rs   # day-night clock + AtmosphereState (all sky colors)
│           ├── lighting.rs     # CSM cascades, bloom, material gains
│           ├── weather.rs      # weather state machine + GPU rain/snow + splashes
│           ├── sky.rs          # sky dome + raymarched cloud layer + ClearColor
│           ├── ambient_fx.rs   # GPU dust motes, fireflies, canopy leaves/drips, embers
│           ├── material.rs     # VoxelLightMaterial (crisp player-block material)
│           ├── player.rs       # first-person controller + hybrid raycast + block build/break
│           ├── hud.rs          # hotbar + clock + live Graphics Settings overlay
│           ├── debris.rs       # break debris physics + fade-out
│           ├── textures.rs     # block/PBR texture arrays + veg sprites + cloud noise
│           ├── profiler.rs     # per-feature CPU profiler + 20s `--perf-test` benchmark
│           └── smoke_test.rs   # deterministic screenshot harnesses
└── docs/                       # this folder
```

## Dependency rules

- `voxel_client` → `voxel_core` (one direction only).
- `voxel_core` deps: `glam` and `noise` only. No Bevy, ever. This keeps
  `cargo test -p voxel_core` running without a window or GPU context.
- `glam` is pinned at workspace level (0.33) to match Bevy 0.20's glam —
  two glam versions in one build break type compat.

## Data flow (interactive mode)

```
Startup (once, ~43 ms):
  TerrainHeightmap::from_config ──► 1025×1025 R32Float height_tex + Rgba8Unorm normal_ao_tex
                                ──► QuadtreeBounds (6 levels, 32 m .. 1024 m)
                                ──► place_island_trees + 8×8 sector 3D/billboard meshes + trunk buckets

Per frame (Update):
  player input ──► player.rs ──► heightmap ground/cliff collision + tree trunk AABB + sparse VoxelWorld
                            └──► aim_target (DDA vs heightmap raycast): break player blocks only;
                                 place multi-scale blocks lazily via VoxelWorld::place_block_sparse
  world_sync   ──► queue_dirty_chunks (early-out if empty) ──► AsyncComputeTaskPool ──► receive_meshes
  terrain_gpu  ──► sync_terrain_fog (fog band + detail fade)
               ──► update_terrain_cdlod: select_cdlod_patches ──► pooled 32×32 patches (GPU vertex morph + triplanar POM)
  grass_gpu    ──► sync_gpu_grass: 1 draw call camera-snapped grid reading height_tex + normal_ao_tex
  veg_manager  ──► update_tree_lod: O(64) visibility toggle between near 3D & far billboard sectors
  water        ──► single flat WaterPlane centered on camera + SSR + Beer-Lambert depth + underwater fog override
  weather      ──► WeatherState ──► atmosphere modifiers, wetness/puddles, rain ripples, 64×64 heightmap occlusion
  atmosphere   ──► DayNight + weather ──► AtmosphereState ──► all materials + DirectionalLight + sky/clouds
```

Player-placed structures live in `Arc<RwLock<VoxelWorld>>` (`SharedWorld`),
which starts empty (0 chunks) in interactive mode and allocates chunks lazily
only where the player places blocks. Natural terrain is non-deformable and lives
purely in the baked heightmap/normal textures.

## System order (Update, per chain)

1. `player`: `mouse_look` → `gamepad_look` → `grab_on_click` →
   `apply_movement` → `landing_rumble` → `update_streaming_center` →
   `selection_gizmo` → `block_interaction` → `crack_overlay` →
   `crosshair_visibility` → `update_debug_hud` (+ `debris::debris_physics`)
2. `world_sync`: `queue_dirty_chunks` → `receive_meshes`
3. `terrain_gpu` + `atmosphere`: `sync_terrain_fog` → `advance_day_night` →
   `evaluate_atmosphere` → `sync_voxel_material` / `sync_directional_light` /
   `sync_ambient_light` → `update_terrain_cdlod` → `sync_gpu_grass`
4. `water`: `sync_underwater_fog` → `sync_water_material` → `sync_water_plane` →
   `underwater_overlay` (after `sync_voxel_material`)
5. `weather`: `advance_weather_system` → `sync_weather_modifiers` (before
   `evaluate_atmosphere`); visuals: `update_rain_heightmap` → `follow_rain` →
   `sync_rain_fx`
6. `sky`: `follow_camera` → `sync_sky_uniforms` → `sync_cloud_uniforms` →
   `sync_clear_color` (after `evaluate_atmosphere`)
7. `vegetation_manager`: `update_tree_lod` + `sync_vegetation_material`
8. `ambient_fx`: `sync_ambient_uniforms`, `refresh_world_fx`
9. `hud`: `toggle_settings_menu` → `toggle_debug_hud` → `update_hotbar_input` →
   `sync_hotbar_ui` → `sync_clock_ui` → `handle_settings_buttons` →
   `sync_settings_ui`
