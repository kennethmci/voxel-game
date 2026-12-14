# Level of Detail (`voxel_core::heightmap` + `voxel_client::terrain_gpu`)

## GPU-driven CDLOD terrain (`terrain_gpu.rs` + `terrain_gpu.wesl`)

Interactive terrain rendering uses a single reusable pool of `32 × 32` flat
unit-grid meshes (`PATCH_GRID_DIM = 32`), selected per frame by the CPU
quadtree (`select_cdlod_patches`) and displaced + morphed on the GPU:

1. **Quadtree selection**: top-down traversal from `level = 5` (`1024 m`) down
   to `level = 0` (`32 m`). A node subdivides when `dist_xz <= base_range * 2^(level - 1)`.
   Because `base_range >= 96.0 m`, adjacent patches never jump by more than 1
   level.
2. **Continuous GPU vertex morphing**: in `terrain_gpu.wesl` and
   `terrain_gpu_prepass.wesl`, each vertex computes `morph` over
   `[0.65 * range_l, 0.98 * range_l]` from `material.cam_pos.xz` (shared by
   main camera and CSM shadow prepass so silhouettes match bit-for-bit) and
   smoothly snaps odd `(ix, iz)` vertices to their even neighbor. At ring
   boundaries `morph == 1.0`, eliminating T-junctions and cracks without skirts.
3. **Bilinear GPU height lookup**: `sample_height_bilinear` reads `height_tex`
   (`R32Float`, `1025 × 1025`) with 4 `textureLoad` taps (matching
   `TerrainHeightmap::height_at` identically).
4. **Triplanar 6-material shading + POM**: fragment shader samples
   `normal_ao_tex` (`Rgba8Unorm`), derives `[grass, dirt, stone, cliff_rock,
   sand, snow]` weights from `(y, slope, sea_level, snow_line_y)`, and runs
   `textureSampleGrad` triplanar projection with height blending, distance-faded
   POM, CSM shadows, cloud shadows, GGX specular, wet shores, rain puddles,
   caustics, and aerial fog.

### Quality presets (`TerrainDetailQuality`)

Exposed on `TerrainDetailConfig::quality`, `--terrain-quality low|medium|high`
(with `--lod-quality` accepted as a CLI alias), and the HUD Settings menu:

| Preset | `base_range` | POM steps | POM depth |
|---|---|---|---|
| `Low` | `96.0 m` | `0` (off) | `0.0` |
| `Medium` (default) | `128.0 m` | `8` | `0.045` |
| `High` | `192.0 m` | `16` | `0.065` |

## Fog & detail fade (`sync_terrain_fog`)

`terrain_gpu::fog_band()` returns `(420.0, 1100.0)` so the 1km island coastline
and surrounding `WaterPlane` dissolve smoothly into the horizon sky/clouds.
`sync_terrain_fog` divides the band by `weather.fog_density_mult` and pushes
`(fog_start, fog_end, detail_fade_start = 50.0, detail_fade_end = 180.0)` to
`VoxelLightMaterial` (unless `UnderwaterState::eyes_submerged` is active), which
`update_terrain_cdlod`, `grass_gpu`, `water`, and `vegetation` mirror.

## Legacy core LOD module (`voxel_core::lod`)

`voxel_core::lod` (`LodLevel`, `LodChunk`, `ChunkOverrideMap`, `in_lod_disk`)
remains pure and unit-tested in `voxel_core` alongside `mesher::mesh_lod`.
