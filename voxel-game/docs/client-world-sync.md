# Client World Sync (`voxel_client::world_sync`)

Manages the shared sparse `VoxelWorld` and asynchronous meshing of player-placed
multi-scale blocks (`1×1`, `2×2`, `4×4`).

In interactive mode, natural terrain is rendered purely on the GPU
(`terrain_gpu.rs`), so `world_sync::build(app, VoxelWorld::new())` starts with
zero loaded chunks and allocates chunks lazily only when the player places
blocks (`VoxelWorld::place_block_sparse`). In `--smoke-test` diorama mode,
`world` arrives pre-populated with the fixed diorama chunks.

## Resources

| resource | contents |
|---|---|
| `SharedWorld` | `Arc<RwLock<VoxelWorld>>` — shared across `player`, `weather`, `ambient_fx`, and background mesh tasks |
| `MeshChannel` | `mpsc` of `(IVec3, Option<Mesh>)` + `inflight` atomic counter (`is_quiet()`) |
| `ChunkEntities` | `map: HashMap<IVec3, Entity>` — one opaque mesh entity per sparse chunk |
| `BlockAssets` | shared `Handle<VoxelLightMaterial>` and tileable `cloud_noise` |
| `StreamingCenter` | player's current chunk column (used by `ambient_fx` emitter scanning) |

## Mesh pipeline (`Update` chain)

1. **`queue_dirty_chunks`**: checks `dirty_chunk_coords()` under `try_read()`;
   returns immediately with zero allocations when no player chunks are dirty.
   Otherwise claims up to `SNAPSHOT_BUDGET` (8) dirty chunks, snapshots
   `PaddedChunk::from_world` on `AsyncComputeTaskPool`, and runs
   `mesher::mesh_padded` + `to_bevy_mesh`.
2. **`receive_meshes`**: drains up to `MESH_APPLY_BUDGET` (16) finished meshes
   per frame and spawns or updates each chunk's `Mesh3d` entity.
