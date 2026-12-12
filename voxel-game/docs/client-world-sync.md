# Client World Sync (`voxel_client::world_sync`)

Bridges the shared `VoxelWorld` to Bevy entities: async meshing pipeline +
optional terrain streaming. Installed via
`build(app, world, terrain, lod0_radius)` (`terrain: Option<Arc<TerrainGenerator>>`
— `None` for the diorama smoke test; `lod0_radius` is the chunk radius
streamed around `StreamingCenter`, i.e. the Lod0 ring when the LOD manager
is active). `build` also calls `material::build(app)`, so the voxel light
material and the day-night cycle are registered by whoever owns the world.

## Resources

| resource | contents |
|---|---|
| `SharedWorld` | `Arc<Mutex<VoxelWorld>>` — the one world handle everyone shares |
| `MeshChannel` | `mpsc` of `(IVec3, Mesh, Option<Mesh>)` (opaque + optional water mesh, both built in the task); receiver is `Mutex`-wrapped (Resource needs Sync) |
| `ChunkEntities` | `map: HashMap<IVec3, Entity>` — one mesh entity per chunk, updated in place; `water: HashMap<IVec3, Entity>` — optional blended water **child** entity per chunk (only for chunks whose water pass is non-empty; despawns cascade with the parent) |
| `BlockAssets` | the shared `Handle<VoxelLightMaterial>` (see rendering-and-assets.md) |
| `StreamingCenter` | chunk coord terrain streaming orbits (player system writes it) |
| `StreamConfig` | `quality: StreamQuality` (`Low`/`Medium`/`High` = ×0.5/×1/×2 on every per-frame pipeline budget; `Medium` = the shipped values) — the settings-screen seam for streaming smoothness vs load speed |
| `TerrainStream` | `Arc<TerrainGenerator>` + `radius` (= Lod0 radius) + `y_chunks` (vertical chunk range `0..=y_chunk_max`) + `generated: HashSet` + cached per-column `col_bounds` + inflight counter + `mpsc` of `(IVec3, Option<Vec<CellData>>)`; `forget(coord)` drops a coord from `generated` so the LOD manager can re-stream a chunk after releasing its Lod0 memory; `is_quiet()` = no generation task in flight (smoke gate) |

## System order (Update)

Two independent chains:
- `queue_dirty_chunks → receive_meshes`
- `stream_terrain → receive_terrain` (only when `terrain` is `Some`)

### Mesh pipeline

1. **`queue_dirty_chunks`** — under the world lock: for up to
   `SNAPSHOT_BUDGET` (4) of the `dirty_chunk_coords()`, snapshot
   `PaddedChunk::from_world`, `clear_dirty` (dirty clears at *snapshot* time;
   later edits re-dirty), clone the channel tx, spawn `mesh_padded_split` +
   `to_bevy_mesh` on `AsyncComputeTaskPool` (pure — no locks in the task),
   `.detach()`. The water mesh is sent as `None` when the chunk's water pass
   is empty. The budget caps the ~1.3 ms-per-chunk snapshot cost per frame;
   leftover dirty chunks wait a frame.
2. **`receive_meshes`** (`pub`, so `lod_manager` chains after it) — drain up
   to `MESH_APPLY_BUDGET` (16) with `try_recv`; `meshes.add` + spawn a chunk
   entity (`Mesh3d` + `MeshMaterial3d` + `Transform` at `coord * 32`) on first
   sight, else `insert(Mesh3d)` to swap the handle on the existing entity.
   The water pass rides along as a `ChildOf` entity with the `WaterMaterial`:
   spawned only when the chunk has water, swapped in place on re-meshes, and
   despawned when a re-mesh drains the water (e.g. the player fills the pond).

### Terrain streaming (only when `terrain` is Some)

Mountains span several chunks vertically, so streaming is **vertical**: each
chunk column in the disk streams a stack `cy = 0..=top_cy`, where `top_cy`
comes from the cached `column_max_bound` of that column (max surface height +
margin, so chunks strictly above the terrain are never even requested).

1. **`stream_terrain`** — for each column inside the circular
   `in_lod_disk(center, column, radius)` disk around `StreamingCenter`, look
   up (or compute once) its `col_bounds`, then collect every unloaded,
   not-yet-requested `cy ∈ y_chunks.start()..=top_cy` as a candidate. Sort
   candidates closest-column-first and spawn at most `STREAM_SPAWN_BUDGET`
   (24) `generate_chunk_cells` tasks per frame on `AsyncComputeTaskPool`
   (the ground under the player lands before the distant ring; rapid flight
   never spikes frame time). Each task bumps the shared inflight counter and
   sends `(coord, Option<Vec<CellData>>)`.
2. **`receive_terrain`** — drain and spawn one **insert + relight** task per
   arrival on `AsyncComputeTaskPool`: the task locks the world, calls
   `world.insert_chunk(Chunk::with_cells(..))`, and marks already-loaded
   neighbors dirty — horizontal **and** vertical — then unlocks. A `None`
   payload (AllAir sky chunk) is dropped without insertion or meshing.
   `insert_chunk` relights the new chunk against its loaded neighbors
   (`relight_chunk`, ~1.4 ms) — this ran on the main thread before and was the
   dominant streaming stutter source; now the main thread only pays a bounded
   lock wait. Neighbor re-dirtying ensures boundary faces emitted before the
   new chunk arrived are re-meshed and culled. The mesh pipeline picks the
   chunk up on its next `queue_dirty_chunks` run (chunks stay dark — and
   unmeshed — until their insert task runs).

There is no unloading in `world_sync` itself — chunk retirement lives in the
LOD manager (`unload_far_lod0`, see `lod.md`), which releases Lod0 memory
beyond the Lod0 radius and calls `TerrainStream::forget` so the chunk can
stream back if the player returns.

## `to_bevy_mesh(&ChunkMesh) -> Mesh`

`Mesh::new(PrimitiveTopology::TriangleList, default())` + four attributes,
exactly the ones `VoxelLightMaterial::specialize` declares:

| attribute | format | source |
|---|---|---|
| `ATTRIBUTE_POSITION` | Float32x3 | `v.position` (local chunk space) |
| `ATTRIBUTE_COLOR` | Float32x4 | `v.color` — **light**, not material: r `skylight·ao`, g `blocklight·ao`, b raw face shade, a `ao` (`0.45..=1.0`) |
| `ATTRIBUTE_UV_0` | Float32x2 | `v.uv` |
| `material::ATTRIBUTE_BLOCK` | Float32 | `textures::block_layer(v.block_id)` as a float texture-array layer index |

Normals are deliberately **not** inserted: the material is unlit, and
`specialize` only requests the four attributes above, so any extra attribute
on the mesh would just cost memory. Indices via
`insert_indices(Indices::U32(..))`.

## Threading invariants

- Never hold the world `MutexGuard` across an `.await` or into a task.
- Tasks receive owned data (`Arc<PaddedChunk>`, `Vec<CellData>`) and return
  over mpsc; main thread applies results under a short lock.
- The one task that *takes* the lock is the terrain insert+relight task (it
  owns its `Arc<Mutex<VoxelWorld>>` clone and holds the lock for a single
  bounded insert). Main-thread phases never block on more than one such insert.
- Per-frame budgets (`STREAM_SPAWN_BUDGET`, `SNAPSHOT_BUDGET`,
  `MESH_APPLY_BUDGET`, `COARSE_TASK_BUDGET`, `COARSE_APPLY_BUDGET`) cap every
  receive path so bursts of arrivals spread across frames instead of spiking
  one. The constants are Medium-reference values scaled by
  `StreamConfig::quality` (`StreamQuality::scaled`): Low halves them
  (smoother frames, slower load), High doubles them (faster load, chunkier
  frames). CLI form: `--stream-quality low|medium|high`.
- `std::sync::mpsc::Receiver` isn't Sync → `Mutex` wrapper in the resources.
- `cargo run --release -p voxel_core --example bench_stream` prints per-stage
  streaming costs (generate / relight / snapshot / mesh) for a Lod0 disk.
