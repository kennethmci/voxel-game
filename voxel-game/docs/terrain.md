# Terrain (`voxel_core::terrain` + `voxel_core::heightmap`)

## 1. Multi-noise field (`voxel_core::terrain`)

Deterministic multi-noise height generator (`TerrainConfig` +
`TerrainGenerator`) composing six cached `Perlin` fields — continentalness,
erosion, ridged multifractal, domain warp, surface detail, and 3D detail —
through `CONTINENT_SPLINE` into high-relief landscapes (`min_height = 4` to
`max_height = 220`, `sea_level = 48`, `snow_line_y = 176`).

`TerrainGenerator::surface_height_f32(x, z)` evaluates the continuous
float height at any `(x, z)` without allocating per call.

## 2. Baked 1km × 1km island heightmap (`voxel_core::heightmap`)

`TerrainHeightmap::from_config(&TerrainConfig)` bakes the bounded 1km × 1km
world (`[-512, +512]²`, `TERRAIN_SIZE = 1024`, `HEIGHTMAP_DIM = 1025` at 1 m
spacing) in parallel at startup (~24 ms):

- **Island falloff into ocean**: blends radial Euclidean distance and box edge
  (`r_base = 0.78·d_rad + 0.22·d_box`) with a low-frequency coastline warp,
  then clamps `d_box` over `[0.88, 0.96]` so every border texel sits cleanly
  underwater at `sea_floor = max(sea_level - 22, min_height)`. The surrounding
  flat `WaterPlane` therefore merges seamlessly into the horizon fog with no
  hard terrain edge.
- **Spawn clearing**: keeps the `(0, 0)` origin region dry (`>= sea_level + 7`).
- **Precomputed smooth normals + cavity AO**: 1 m central-difference normals and
  two-ring (4 m / 12 m) cavity AO in `[0.55, 1.0]`, packed into:
  - `pack_height_r32f_bytes()` → `1025 × 1025` `R32Float` (`height_tex`)
  - `pack_normal_ao_rgba8()` → `1025 × 1025` `Rgba8Unorm` (`normal_ao_tex`)

### Queries & non-deformable interaction

- `height_at(x, z)`: bilinear interpolation matching `terrain_gpu.wesl`'s
  4-tap `textureLoad` formula bit-for-bit.
- `normal_at(x, z)` / `slope_at(x, z)`: bilinear interpolated smooth normal.
- `raycast(origin, dir, max_dist) -> Option<TerrainHit>`: `0.25 m` raymarch +
  6-step binary refinement for placing blocks onto smooth terrain slopes.
- Terrain is **non-deformable**: players cannot dig the heightmap, and
  player-placed blocks live in the sparse `VoxelWorld` via
  `place_block_sparse`.

### CDLOD quadtree (`QuadtreeBounds` + `select_cdlod_patches`)

- 6-level bottom-up `[min_y, max_y]` bounds pyramid (`level 0 = 32 m` leaf up
  to `level 5 = 1024 m` root).
- `select_cdlod_patches(&bounds, cam_xz, base_range)` enforces
  `base_range >= 96.0` (`> 64·sqrt(2)`), mathematically guaranteeing neighboring
  patches never differ by more than 1 LOD level (`|level_a - level_b| <= 1`)
  and cover the full `1024 × 1024` domain with zero gaps or overlaps.

## Test map

- `voxel_core::heightmap::tests`: determinism, submerged borders & dry origin,
  bilinear midpoint accuracy, raycast hit/miss precision, and full-map CDLOD
  coverage with max 1-level adjacency across center/corner camera positions.
- `voxel_core::terrain::tests`: deterministic multi-noise generator and legacy
  coarse/chunk tests.
