# Client World Sync (`voxel_client::world_sync`)

Bridges the shared `VoxelWorld` to Bevy entities: async meshing pipeline +
optional terrain streaming. Installed via
`build(app, world, terrain, lod0_radius)` (`terrain: Option<TerrainConfig>`
— `None` for the diorama smoke test; `lod0_radius` is the chunk radius
streamed around `StreamingCenter`, i.e. the Lod0 ring when the LOD manager
is active). `build` also calls `material::build(app)`, so the voxel light
material and the day-night cycle are registered by whoever owns the world.

## Resources

| resource | contents |
|---|---|
| `SharedWorld` | `Arc<Mutex<VoxelWorld>>` — the one world handle everyone shares |
| `MeshChannel` | `mpsc` of `(IVec3, ChunkMesh)`; receiver is `Mutex`-wrapped (Resource needs Sync) |
| `ChunkEntities` | `HashMap<IVec3, Entity>` — one mesh entity per chunk, updated in place |
| `BlockAssets` | the shared `Handle<VoxelLightMaterial>` (see rendering-and-assets.md) |
| `StreamingCenter` | chunk coord terrain streaming orbits (player system writes it) |
| `TerrainStream` | config + `radius` (= Lod0 radius) + `generated: HashSet` + `mpsc` of `(IVec3, Vec<CellData>)`; `forget(coord)` drops a coord from `generated` so the LOD manager can re-stream a chunk after releasing its Lod0 memory |

## System order (Update)

Two independent chains:
- `queue_dirty_chunks → receive_meshes`
- `stream_terrain → receive_terrain` (only when `terrain` is `Some`)

### Mesh pipeline

1. **`queue_dirty_chunks`** — under the world lock: for each
   `dirty_chunk_coords()`, snapshot `PaddedChunk::from_world`,
   `clear_dirty` (dirty clears at *snapshot* time; later edits re-dirty),
   clone the channel tx, spawn `mesh_padded` on `AsyncComputeTaskPool`
   (pure — no locks in the task), `.detach()`.
2. **`receive_meshes`** (`pub`, so `lod_manager` chains after it) — drain the
   channel with `try_recv`; `to_bevy_mesh` into `Assets<Mesh>`; spawn a chunk
   entity (`Mesh3d` + `MeshMaterial3d` + `Transform` at `coord * 32`) on
   first sight, else `insert(Mesh3d)` to swap the handle on the existing
   entity.

### Terrain streaming (only when `terrain` is Some)

1. **`stream_terrain`** — for each unloaded, not-yet-requested chunk inside the
   circular `in_lod_disk(center, coord, radius)` disk around `StreamingCenter`:
   mark requested, clone config+tx, generate `generate_chunk_cells` on the
   compute pool, send back.
2. **`receive_terrain`** — drain and `world.insert_chunk(Chunk::with_cells(..))`,
   then mark any already-loaded horizontal neighbors dirty so boundary faces
   emitted before the new chunk arrived are re-meshed and culled.
   `insert_chunk` relights the new chunk against its loaded neighbors and
   marks affected chunks dirty, so the mesh pipeline picks them up on its next
   `queue_dirty_chunks` run.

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
- `std::sync::mpsc::Receiver` isn't Sync → `Mutex` wrapper in the resources.
