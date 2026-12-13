//! Async chunk meshing + entity spawning.
//!
//! Dirty chunks are snapshotted into `PaddedChunk`s under the world lock,
//! meshed on the `AsyncComputeTaskPool` (pure mesher, no locks), and the
//! results are streamed back over a channel and applied to chunk entities.

use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::blocks;
use voxel_core::chunk::Chunk;
use voxel_core::collision::ChunkCollider;
use voxel_core::mesher::{self, ChunkMesh, PaddedChunk};
use voxel_core::surface_nets::{self, SmoothMesh};
use voxel_core::terrain::TerrainGenerator;
use voxel_core::types::{CellData, CHUNK_SIZE};
use voxel_core::world::VoxelWorld;

use crate::material::{self, VoxelLightMaterial};
use crate::terrain_material::{self, SmoothTerrainAssets, TerrainDetailConfig};
use crate::textures;

/// Shared world handle so mesh tasks never hold a Bevy resource lock.
/// Uses `RwLock` so main-thread readers (`player`, `lod_plan`, `veg_plan`,
/// `stream_terrain`) and background read tasks (`PaddedChunk` snapshots,
/// `VegLod0` lighting queries) run concurrently without blocking each other.
#[derive(Resource)]
pub struct SharedWorld(pub Arc<RwLock<VoxelWorld>>);

impl SharedWorld {
    /// Acquires a shared read lock and records wait time in `WorldLockWait`
    /// when profiling is active.
    #[inline]
    pub fn read_timed(&self) -> std::sync::RwLockReadGuard<'_, VoxelWorld> {
        if crate::profiler::is_enabled() {
            let t0 = std::time::Instant::now();
            let guard = self.0.read().unwrap();
            crate::profiler::record_ns(
                crate::profiler::Feature::WorldLockWait,
                t0.elapsed().as_nanos() as u64,
            );
            guard
        } else {
            self.0.read().unwrap()
        }
    }

    /// Acquires an exclusive write lock and records wait time in
    /// `WorldLockWait` when profiling is active.
    #[inline]
    pub fn write_timed(&self) -> std::sync::RwLockWriteGuard<'_, VoxelWorld> {
        if crate::profiler::is_enabled() {
            let t0 = std::time::Instant::now();
            let guard = self.0.write().unwrap();
            crate::profiler::record_ns(
                crate::profiler::Feature::WorldLockWait,
                t0.elapsed().as_nanos() as u64,
            );
            guard
        } else {
            self.0.write().unwrap()
        }
    }
}

/// Material + texture handles created once at startup.
#[derive(Resource)]
pub struct BlockAssets {
    pub material: Handle<VoxelLightMaterial>,
    /// Tileable cloud noise, shared between the block material (cloud shadows)
    /// and the cloud layer shader (`sky.rs`).
    pub cloud_noise: Handle<Image>,
}

/// Entity per chunk coordinate, updated in place when fresh meshes arrive.
/// `smooth` tracks the optional Surface Nets smooth terrain child entity
/// (despawns cascade with the parent); `near_subdiv` records which chunks were
/// meshed at 0.5 m (`Lod0-Near`) resolution.
#[derive(Resource, Default)]
pub struct ChunkEntities {
    pub map: HashMap<IVec3, Entity>,
    pub smooth: HashMap<IVec3, Entity>,
    pub near_subdiv: HashSet<IVec3>,
}

/// Per-chunk smooth-terrain triangle colliders for `Lod0` (used by `player.rs`
/// for smooth slope walking and smooth-surface raycasting).
#[derive(Resource, Default)]
pub struct ChunkColliders {
    pub map: HashMap<IVec3, Arc<ChunkCollider>>,
}

/// Finished chunk payload from the compute pool:
/// `(coord, crisp_mesh, smooth_mesh, smooth_collider, was_near_subdiv)`.
type MeshDone = (IVec3, Option<Mesh>, Option<Mesh>, Option<Arc<ChunkCollider>>, bool);

/// Channel carrying finished meshes from the compute pool back to the main
/// world. The tasks build the Bevy `Mesh` themselves (`to_bevy_mesh` is pure),
/// so the main thread only inserts into `Assets<Mesh>`. The receiver is
/// mutex-wrapped because `Resource` requires `Sync`.
#[derive(Resource)]
pub struct MeshChannel {
    tx: mpsc::Sender<MeshDone>,
    rx: Mutex<mpsc::Receiver<MeshDone>>,
}

impl Default for MeshChannel {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { tx, rx: Mutex::new(rx) }
    }
}

/// Chunk coordinate that terrain streaming is centered on (written by the
/// player system each frame).
#[derive(Resource)]
pub struct StreamingCenter(pub IVec3);

/// Streaming-pipeline quality presets — the settings-screen seam. Scales the
/// per-frame chunk pipeline budgets (generation spawns, dirty snapshots,
/// mesh applications). Low = smoother frames but slower world load; High =
/// faster load with chunkier frames. Medium reproduces the shipped values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamQuality {
    Low,
    Medium,
    High,
}

impl StreamQuality {
    fn scale(self) -> f32 {
        match self {
            Self::Low => 0.5,
            Self::Medium => 1.0,
            Self::High => 2.0,
        }
    }

    /// Scale a Medium-reference budget (always at least 1).
    pub fn scaled(self, medium: usize) -> usize {
        ((medium as f32) * self.scale()).round().max(1.0) as usize
    }

    /// Parse the `--stream-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Holds the streaming quality; inserted by [`build`], written by the CLI now
/// and the settings screen later.
#[derive(Resource, Clone, Debug)]
pub struct StreamConfig {
    pub quality: StreamQuality,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self { quality: StreamQuality::Medium }
    }
}

/// Medium-reference budgets; every one is scaled by `StreamQuality::scaled`.
/// Max terrain chunk-generation tasks spawned per frame (sorted closest
/// first) so rapid flight over mountains never spikes frame time.
const STREAM_SPAWN_BUDGET: usize = 24;

/// Max dirty-chunk snapshots taken per frame. Each snapshot copies a 34³
/// cells+light block under the world lock (~1.3 ms); capping keeps a burst of
/// newly-lit chunks from spiking one frame — leftover dirty chunks wait a
/// frame and are picked up on the next `queue_dirty_chunks` run.
const SNAPSHOT_BUDGET: usize = 4;

/// Max finished Lod0 meshes applied (spawn/replace `Mesh3d`) per frame. The
/// vertex→`Mesh` conversion now happens in the mesh task; this only bounds the
/// `Assets<Mesh>` inserts and entity updates on the main thread.
const MESH_APPLY_BUDGET: usize = 16;

/// Terrain generation streaming state: which chunks were requested and the
/// channel carrying generated cell arrays back to the main world. Columns
/// stream a vertical stack `cy ∈ y_chunks` (mountains span several chunks
/// vertically); chunks strictly above the local terrain bound are never
/// requested at all.
#[derive(Resource)]
pub struct TerrainStream {
    pub generator: Arc<TerrainGenerator>,
    pub radius: i32,
    /// Vertical chunk range streamed for every column in the disk.
    pub y_chunks: RangeInclusive<i32>,
    generated: HashSet<IVec3>,
    /// Cached per-column max-height bounds (chunk columns are static).
    col_bounds: HashMap<(i32, i32), i32>,
    /// Tasks spawned but not yet delivered (used by the LOD smoke gate).
    inflight: Arc<AtomicUsize>,
    /// Active background `insert_chunk` writer tasks (capped at 1 so writers
    /// never form a convoy that starves main-thread readers).
    insert_inflight: Arc<AtomicUsize>,
    tx: mpsc::Sender<(IVec3, Option<Vec<CellData>>)>,
    rx: Mutex<mpsc::Receiver<(IVec3, Option<Vec<CellData>>)>>,
}

/// Installs the world-sync pipeline for `world`. When `terrain` is given,
/// chunk columns are streamed in around [`StreamingCenter`] on the compute
/// pool, out to `lod0_radius` chunks (the full-detail core of the LOD rings),
/// vertically from `0` up to each column's terrain bound.
pub fn build(
    app: &mut App,
    world: VoxelWorld,
    terrain: Option<Arc<TerrainGenerator>>,
    lod0_radius: i32,
) {
    material::build(app);
    terrain_material::build(app);
    crate::atmosphere::build(app);
    crate::lighting::build(app);
    crate::weather::build(app);
    app.insert_resource(SharedWorld(Arc::new(RwLock::new(world))))
        .init_resource::<MeshChannel>()
        .init_resource::<ChunkEntities>()
        .init_resource::<ChunkColliders>()
        .init_resource::<StreamConfig>()
        .add_systems(Startup, setup_block_assets)
        .add_systems(Update, (queue_dirty_chunks, receive_meshes).chain());
    if let Some(generator) = terrain {
        let y_chunks = 0..=generator.y_chunk_max();
        let (tx, rx) = mpsc::channel();
        app.insert_resource(StreamingCenter(IVec3::ZERO)).insert_resource(TerrainStream {
            generator,
            radius: lod0_radius.max(1),
            y_chunks,
            generated: HashSet::new(),
            col_bounds: HashMap::new(),
            inflight: Arc::new(AtomicUsize::new(0)),
            insert_inflight: Arc::new(AtomicUsize::new(0)),
            tx,
            rx: Mutex::new(rx),
        });
        app.add_systems(Update, (stream_terrain, receive_terrain).chain());
    }
}

/// Creates the shared block material + textures. `pub(crate)` so `sky::build`
/// can order its spawn after this (it needs `BlockAssets.cloud_noise`).
pub(crate) fn setup_block_assets(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    use crate::lighting::LightingConfig;
    let atlas = images.add(textures::block_texture_array());
    let pbr_atlas = images.add(textures::block_pbr_texture_array());
    let cloud_noise = images.add(textures::cloud_noise_texture());
    let material = materials.add(VoxelLightMaterial {
        sun_color: LinearRgba::WHITE,
        torch_color: LinearRgba::WHITE,
        min_ambient: 0.1,
        // Fog off until something (the LOD manager) pushes real distances:
        // the shader's blend saturates at t = 0 for any sane draw distance.
        fog_start: 1e9,
        fog_end: 1e9 + 1.0,
        fog_color: LinearRgba::WHITE,
        detail_fade_start: 1e9,
        detail_fade_end: 1e9 + 1.0,
        // Cloud shadows off until the sky system (sky.rs) turns them on.
        cloud_sun: Vec4::ZERO,
        cloud_wind: Vec4::ZERO,
        // Sun direction + shadow strength land from `atmosphere.rs` /
        // `lighting.rs` each frame; zenith/bounce from the atmosphere too.
        sun_dir: Vec4::Y,
        sky_zenith: Vec4::new(0.2, 0.2, 0.25, 1.0),
        ground_bounce: Vec4::new(0.05, 0.045, 0.04, 1.0),
        params0: Vec4::new(
            LightingConfig::FOG_HEIGHT_FALLOFF,
            LightingConfig::MIE_STRENGTH,
            LightingConfig::WETNESS,
            LightingConfig::EMISSIVE_BOOST,
        ),
        // Gains land from `lighting.rs` (quality) on the first frame.
        params1: Vec4::new(
            LightingConfig::MIST_BASE_Y,
            1.0,
            1.0,
            LightingConfig::SUN_DIRECT_GAIN,
        ),
        params2: Vec4::ZERO,
        block_atlas: atlas,
        cloud_noise: cloud_noise.clone(),
        block_pbr_atlas: pbr_atlas,
    });
    commands.insert_resource(BlockAssets { material, cloud_noise });
}

/// Requests terrain generation for every unloaded chunk within the circular
/// Lod0 stream disk around [`StreamingCenter`], across each column's vertical
/// stack up to its cached height bound.
fn stream_terrain(
    world: Res<SharedWorld>,
    center: Res<StreamingCenter>,
    streams: Res<StreamConfig>,
    mut stream: ResMut<TerrainStream>,
    mut settled: Local<Option<(IVec3, i32)>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::TerrainStream);
    let (radius, center) = (stream.radius, center.0);
    if !stream.is_changed() && *settled == Some((center, radius)) {
        return;
    }
    let Ok(world) = world.0.try_read() else {
        return; // writer active; retry next frame with zero main-thread stall
    };
    let mut candidates: Vec<(i32, IVec3)> = Vec::new();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let column = center + IVec3::new(dx, 0, dz);
            if !voxel_core::lod::in_lod_disk(center, column, radius) {
                continue;
            }
            let bound = match stream.col_bounds.get(&(column.x, column.z)) {
                Some(&b) => b,
                None => {
                    let b = stream.generator.column_max_bound(column.x, column.z);
                    stream.col_bounds.insert((column.x, column.z), b);
                    b
                }
            };
            let top_cy = (bound / CHUNK_SIZE as i32).min(*stream.y_chunks.end());
            for cy in *stream.y_chunks.start()..=top_cy {
                let coord = IVec3::new(column.x, cy, column.z);
                if stream.generated.contains(&coord) || world.is_loaded(coord) {
                    continue;
                }
                candidates.push((voxel_core::lod::column_distance_sq(center, column), coord));
            }
        }
    }
    if candidates.is_empty() {
        *settled = Some((center, radius));
        return;
    }
    *settled = None;
    // Closest columns first so the ground under the player lands before the
    // distant ring, and cap per-frame spawns to keep frame time flat.
    candidates.sort_by_key(|(d2, _)| *d2);
    for (_, coord) in candidates
        .into_iter()
        .take(streams.quality.scaled(STREAM_SPAWN_BUDGET))
    {
        stream.generated.insert(coord);
        let generator = stream.generator.clone();
        let tx = stream.tx.clone();
        let inflight = stream.inflight.clone();
        inflight.fetch_add(1, Ordering::Relaxed);
        AsyncComputeTaskPool::get()
            .spawn(async move {
                let cells = generator.generate_chunk_cells(coord);
                inflight.fetch_sub(1, Ordering::Relaxed);
                let _ = tx.send((coord, cells));
            })
            .detach();
    }
}

/// Drains generated chunks and spawns one background *insert + relight* task
/// per arrival: `insert_chunk` runs the full skylight/blocklight relight
/// (~1.4 ms) plus neighbor repair, which used to stall the main thread for
/// every streamed chunk. The task holds the world lock for that single insert
/// (bounded, and the same lock the main-thread phases already take), then
/// re-dirties already-meshed neighbors too: a chunk meshed while a neighbor was
/// missing emitted its boundary faces against the air halo, and once the
/// neighbor lands those faces sit buried in solid ground, poking out as dark
/// seam lines. Re-meshing the neighbor pair culls them. Vertical neighbors
/// matter as much as horizontal ones now that columns stack. Chunks stay dark
/// (unmeshable) until their task runs, so the mesh pipeline can never bake a
/// lightless chunk.
fn receive_terrain(world: Res<SharedWorld>, stream: Res<TerrainStream>) {
    let _p = crate::profiler::scope(crate::profiler::Feature::TerrainReceive);
    // Keep at most one background writer task in flight so `insert_chunk`
    // write locks never pile up into a convoy that stalls main-thread readers.
    if stream.insert_inflight.load(Ordering::Relaxed) > 0 {
        return;
    }
    let mut batch: Vec<(IVec3, Vec<CellData>)> = Vec::with_capacity(2);
    {
        let rx = stream.rx.lock().unwrap();
        while batch.len() < 2 {
            let Ok((coord, cells)) = rx.try_recv() else { break };
            if let Some(cells) = cells {
                batch.push((coord, cells));
            }
        }
    }
    if batch.is_empty() {
        return;
    }
    let shared = world.0.clone();
    let insert_inflight = stream.insert_inflight.clone();
    insert_inflight.fetch_add(1, Ordering::Relaxed);
    AsyncComputeTaskPool::get()
        .spawn(async move {
            for (coord, cells) in batch {
                // Acquire and release per chunk so readers can interleave
                // between inserts without waiting for the whole batch.
                let mut world = shared.write().unwrap();
                world.insert_chunk(Chunk::with_cells(coord, cells));
                let neighbors: Vec<IVec3> = [
                    coord + IVec3::new(1, 0, 0),
                    coord + IVec3::new(-1, 0, 0),
                    coord + IVec3::new(0, 0, 1),
                    coord + IVec3::new(0, 0, -1),
                    coord + IVec3::new(0, 1, 0),
                    coord + IVec3::new(0, -1, 0),
                ]
                .into_iter()
                .filter(|&n| world.is_loaded(n))
                .collect();
                world.mark_dirty(&neighbors);
            }
            insert_inflight.fetch_sub(1, Ordering::Relaxed);
        })
        .detach();
}

impl TerrainStream {
    /// Forgets that `coord` was generated so it can be streamed again after the
    /// LOD manager released its Lod0 memory.
    pub fn forget(&mut self, coord: IVec3) {
        self.generated.remove(&coord);
    }

    /// `true` when no generation or insertion task is in flight (LOD smoke gate).
    pub fn is_quiet(&self) -> bool {
        self.inflight.load(Ordering::Relaxed) == 0
            && self.insert_inflight.load(Ordering::Relaxed) == 0
    }
}

/// Claims up to `SNAPSHOT_BUDGET` dirty chunks and spawns a background
/// snapshot + meshing task for each. Dirty flags clear immediately on the main
/// thread; the expensive 34³ `PaddedChunk::from_world` copy runs on the compute
/// pool under a shared `RwLock::read()` so it never stalls the main thread.
fn queue_dirty_chunks(
    world: Res<SharedWorld>,
    channel: ResMut<MeshChannel>,
    streams: Res<StreamConfig>,
    terrain_cfg: Res<TerrainDetailConfig>,
    stream: Option<Res<TerrainStream>>,
    center: Option<Res<StreamingCenter>>,
    entities: Res<ChunkEntities>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::MeshQueue);
    let budget = streams.quality.scaled(SNAPSHOT_BUDGET);
    let near_r = terrain_cfg.quality.near_subdiv_radius();
    let micro = terrain_cfg.quality.micro_detail();
    let center_c = center.as_deref().map_or(IVec3::ZERO, |c| c.0);

    // Also re-queue any loaded chunk whose 0.5m near-subdivision state flipped
    // (player moved or `TerrainDetailQuality` switched at runtime).
    let mut subdiv_flips: Vec<IVec3> = Vec::new();
    if stream.is_some() {
        for &coord in entities.map.keys() {
            let want_near = near_r > 0 && voxel_core::lod::in_lod_disk(center_c, coord, near_r);
            let is_near = entities.near_subdiv.contains(&coord);
            if want_near != is_near {
                subdiv_flips.push(coord);
                if subdiv_flips.len() >= budget {
                    break;
                }
            }
        }
    }

    let has_dirty = !subdiv_flips.is_empty()
        || {
            let Ok(w) = world.0.try_read() else { return };
            !w.dirty_chunk_coords().is_empty()
        };
    if !has_dirty {
        return;
    }
    let mut coords: Vec<IVec3> = {
        let Ok(mut w) = world.0.try_write() else { return };
        let coords: Vec<IVec3> = w.dirty_chunk_coords().into_iter().take(budget).collect();
        for &coord in &coords {
            w.clear_dirty(coord);
        }
        coords
    };
    for c in subdiv_flips {
        if coords.len() >= budget {
            break;
        }
        if !coords.contains(&c) {
            coords.push(c);
        }
    }
    let gen_opt = stream.as_ref().map(|s| s.generator.clone());
    for coord in coords {
        let shared = world.0.clone();
        let tx = channel.tx.clone();
        let gen = gen_opt.clone();
        let is_near = near_r > 0 && voxel_core::lod::in_lod_disk(center_c, coord, near_r);
        let step = if is_near { 0.5 } else { 1.0 };
        let micro_amp = if is_near { micro } else { 0.0 };
        AsyncComputeTaskPool::get()
            .spawn(async move {
                let padded = {
                    let w = shared.read().unwrap();
                    if !w.is_loaded(coord) {
                        return;
                    }
                    PaddedChunk::from_world(&w, coord)
                };
                if let Some(ref generator) = gen {
                    // Hybrid mode (interactive + LOD smoke test): smooth Surface
                    // Nets for natural terrain, crisp greedy mesher for man-made
                    // and multi-scale (`S2`/`S4`) blocks.
                    let crisp_cm = mesher::mesh_padded_crisp(&padded);
                    let crisp = (!crisp_cm.vertices.is_empty()).then(|| to_bevy_mesh(&crisp_cm));
                    let smooth_sm = surface_nets::mesh_smooth_chunk(
                        coord,
                        &padded,
                        Some(generator.as_ref()),
                        step,
                        micro_amp,
                    );
                    let origin = (coord * CHUNK_SIZE as i32).as_vec3();
                    let collider = ChunkCollider::from_smooth_mesh(origin, &smooth_sm).map(Arc::new);
                    let smooth = (!smooth_sm.is_empty()).then(|| to_bevy_smooth_mesh(&smooth_sm));
                    let _ = tx.send((coord, crisp, smooth, collider, is_near));
                } else {
                    // Diorama / non-procedural mode (`--smoke-test`): pure crisp blocks.
                    let mesh = mesher::mesh_padded(&padded);
                    let opaque = (!mesh.vertices.is_empty()).then(|| to_bevy_mesh(&mesh));
                    let _ = tx.send((coord, opaque, None, None, false));
                }
            })
            .detach();
    }
}

/// Applies up to `MESH_APPLY_BUDGET` finished meshes to chunk entities (spawn
/// on first sight, replace the `Mesh3d` handle on updates). `pub` so the LOD
/// manager can chain its ring transitions after this frame's Lod0 mesh
/// arrivals.
pub fn receive_meshes(
    channel: ResMut<MeshChannel>,
    streams: Res<StreamConfig>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<BlockAssets>,
    smooth_assets: Option<Res<SmoothTerrainAssets>>,
    mut entities: ResMut<ChunkEntities>,
    mut colliders: ResMut<ChunkColliders>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::MeshApply);
    let budget = streams.quality.scaled(MESH_APPLY_BUDGET);
    let rx = channel.rx.lock().unwrap();
    for _ in 0..budget {
        let Ok((coord, crisp_mesh, smooth_mesh, collider, is_near)) = rx.try_recv() else { break };
        if is_near {
            entities.near_subdiv.insert(coord);
        } else {
            entities.near_subdiv.remove(&coord);
        }
        match collider {
            Some(c) => {
                colliders.map.insert(coord, c);
            }
            None => {
                colliders.map.remove(&coord);
            }
        }
        let handle = crisp_mesh.map(|m| meshes.add(m));
        let origin = IVec3::new(
            coord.x * voxel_core::types::CHUNK_SIZE as i32,
            coord.y * voxel_core::types::CHUNK_SIZE as i32,
            coord.z * voxel_core::types::CHUNK_SIZE as i32,
        )
        .as_vec3();
        let parent = match entities.map.get(&coord).copied() {
            Some(entity) => {
                let mut e = commands.entity(entity);
                if let Some(h) = handle {
                    e.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                } else {
                    e.remove::<(Mesh3d, MeshMaterial3d<material::VoxelLightMaterial>)>();
                }
                entity
            }
            None => {
                let mut spawn = commands.spawn((
                    Transform::from_translation(origin),
                    Visibility::default(),
                ));
                if let Some(h) = handle {
                    spawn.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                }
                let entity = spawn.id();
                entities.map.insert(coord, entity);
                entity
            }
        };
        match (smooth_mesh, entities.smooth.get(&coord).copied()) {
            (Some(smesh), Some(child)) => {
                let h = meshes.add(smesh);
                commands.entity(child).insert(Mesh3d(h));
            }
            (Some(smesh), None) => {
                let Some(sa) = smooth_assets.as_ref() else { continue };
                let h = meshes.add(smesh);
                let child = commands
                    .spawn((
                        ChildOf(parent),
                        Mesh3d(h),
                        MeshMaterial3d(sa.material.clone()),
                    ))
                    .id();
                entities.smooth.insert(coord, child);
            }
            (None, Some(child)) => {
                commands.entity(child).despawn();
                entities.smooth.remove(&coord);
            }
            (None, None) => {}
        }
    }
}

/// Converts a `voxel_core` [`SmoothMesh`] into a Bevy `Mesh` carrying the 5
/// attributes declared by [`terrain_material::SmoothTerrainMaterial`].
pub fn to_bevy_smooth_mesh(sm: &SmoothMesh) -> Mesh {
    let mut mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default());
    let len = sm.vertices.len();
    let mut positions = Vec::with_capacity(len);
    let mut colors = Vec::with_capacity(len);
    let mut normals = Vec::with_capacity(len);
    let mut splat_a = Vec::with_capacity(len);
    let mut splat_b = Vec::with_capacity(len);
    for v in &sm.vertices {
        positions.push(v.position);
        colors.push(v.color);
        normals.push(v.normal);
        let mut a = [0.0f32; 4]; // [grass, dirt, stone, cliff_rock]
        let mut b = [0.0f32; 4]; // [sand, snow, 0, 0]
        for k in 0..4 {
            let w = v.mat_weights[k];
            if w <= 0.0 {
                continue;
            }
            match v.mat_ids[k] as u16 {
                blocks::GRASS => a[0] += w,
                blocks::DIRT => a[1] += w,
                blocks::STONE => a[2] += w,
                blocks::CLIFF_ROCK => a[3] += w,
                blocks::SAND => b[0] += w,
                blocks::SNOW => b[1] += w,
                _ => a[2] += w,
            }
        }
        splat_a.push(a);
        splat_b.push(b);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(terrain_material::ATTRIBUTE_SPLAT_A, splat_a);
    mesh.insert_attribute(terrain_material::ATTRIBUTE_SPLAT_B, splat_b);
    mesh.insert_indices(bevy::mesh::Indices::U32(sm.indices.clone()));
    mesh
}

/// Converts the core's pure mesh into a Bevy `Mesh`.
///
/// `ATTRIBUTE_COLOR` carries light (not material color): `r` skylight * ao,
/// `g` blocklight * ao, `b` raw face shade, `a` raw ao (`0.45..=1.0`). Block
/// identity moves to the custom float attribute the material uses as a
/// texture-array layer index. The mesher's geometric face normal is forwarded
/// so the material can do directional shading and sample the shadow map.
pub fn to_bevy_mesh(cm: &ChunkMesh) -> Mesh {
    let mut mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        cm.vertices.iter().map(|v| v.position).collect::<Vec<[f32; 3]>>(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cm.colors());
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        cm.vertices.iter().map(|v| v.uv).collect::<Vec<[f32; 2]>>(),
    );
    mesh.insert_attribute(
        material::ATTRIBUTE_BLOCK,
        cm.vertices
            .iter()
            .map(|v| textures::block_layer(v.block_id) as f32)
            .collect::<Vec<f32>>(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        cm.vertices.iter().map(|v| v.normal).collect::<Vec<[f32; 3]>>(),
    );
    mesh.insert_indices(bevy::mesh::Indices::U32(cm.indices.clone()));
    mesh
}
