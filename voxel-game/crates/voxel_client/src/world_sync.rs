//! Async chunk meshing + sparse player-chunk entity spawning.
//!
//! In interactive mode, natural terrain is rendered purely on the GPU
//! (`terrain_gpu`), so `VoxelWorld` starts empty and chunks are created lazily
//! only when the player places blocks (`place_block_sparse`). Dirty chunks
//! are snapshotted into `PaddedChunk`s under the world lock, meshed on the
//! `AsyncComputeTaskPool`, and applied to chunk entities.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::mesher::{self, ChunkMesh, PaddedChunk};
use voxel_core::types::CHUNK_SIZE;
use voxel_core::world::VoxelWorld;

use crate::material::{self, VoxelLightMaterial};
use crate::textures;

/// Shared world handle so mesh tasks never hold a Bevy resource lock.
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
    /// Tileable cloud noise, shared between terrain/block/water/grass shaders
    /// and the cloud layer shader (`sky.rs`).
    pub cloud_noise: Handle<Image>,
}

/// Entity per sparse chunk coordinate, updated in place when fresh meshes arrive.
#[derive(Resource, Default)]
pub struct ChunkEntities {
    pub map: HashMap<IVec3, Entity>,
}

/// Finished sparse-chunk payload `(coord, mesh)`.
type MeshDone = (IVec3, Option<Mesh>);

/// Channel carrying finished chunk meshes from the compute pool back to the
/// main world.
#[derive(Resource)]
pub struct MeshChannel {
    tx: mpsc::Sender<MeshDone>,
    rx: Mutex<mpsc::Receiver<MeshDone>>,
    inflight: Arc<AtomicUsize>,
}

impl Default for MeshChannel {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            tx,
            rx: Mutex::new(rx),
            inflight: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl MeshChannel {
    /// `true` when no background chunk mesh tasks are in flight.
    pub fn is_quiet(&self) -> bool {
        self.inflight.load(Ordering::Relaxed) == 0
    }
}

/// Player's current chunk column (used by `ambient_fx` emitter scanning).
#[derive(Resource, Default)]
pub struct StreamingCenter(pub IVec3);

const SNAPSHOT_BUDGET: usize = 8;
const MESH_APPLY_BUDGET: usize = 16;

/// Installs the sparse-chunk meshing pipeline and shared atmosphere/lighting/weather
/// resources for `world`.
pub fn build(app: &mut App, world: VoxelWorld) {
    material::build(app);
    crate::atmosphere::build(app);
    crate::lighting::build(app);
    crate::weather::build(app);
    app.insert_resource(SharedWorld(Arc::new(RwLock::new(world))))
        .init_resource::<MeshChannel>()
        .init_resource::<ChunkEntities>()
        .init_resource::<StreamingCenter>()
        .add_systems(Startup, setup_block_assets)
        .add_systems(Update, (queue_dirty_chunks, receive_meshes).chain());
}

/// Creates the shared block material + textures.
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
        fog_start: 1e9,
        fog_end: 1e9 + 1.0,
        fog_color: LinearRgba::WHITE,
        detail_fade_start: 1e9,
        detail_fade_end: 1e9 + 1.0,
        cloud_sun: Vec4::ZERO,
        cloud_wind: Vec4::ZERO,
        sun_dir: Vec4::Y,
        sky_zenith: Vec4::new(0.2, 0.2, 0.25, 1.0),
        ground_bounce: Vec4::new(0.05, 0.045, 0.04, 1.0),
        params0: Vec4::new(
            LightingConfig::FOG_HEIGHT_FALLOFF,
            LightingConfig::MIE_STRENGTH,
            LightingConfig::WETNESS,
            LightingConfig::EMISSIVE_BOOST,
        ),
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

/// Claims up to `SNAPSHOT_BUDGET` dirty sparse chunks and meshes them on the
/// `AsyncComputeTaskPool`. Immediately returns when no chunks are dirty.
fn queue_dirty_chunks(world: Res<SharedWorld>, channel: Res<MeshChannel>) {
    let _p = crate::profiler::scope(crate::profiler::Feature::MeshQueue);
    {
        let Ok(w) = world.0.try_read() else { return };
        if w.dirty_chunk_coords().is_empty() {
            return;
        }
    }
    let coords: Vec<IVec3> = {
        let Ok(mut w) = world.0.try_write() else { return };
        let coords: Vec<IVec3> = w.dirty_chunk_coords().into_iter().take(SNAPSHOT_BUDGET).collect();
        for &coord in &coords {
            w.clear_dirty(coord);
        }
        coords
    };
    for coord in coords {
        let shared = world.0.clone();
        let tx = channel.tx.clone();
        let inflight = channel.inflight.clone();
        inflight.fetch_add(1, Ordering::Relaxed);
        AsyncComputeTaskPool::get()
            .spawn(async move {
                let padded = {
                    let w = shared.read().unwrap();
                    if !w.is_loaded(coord) {
                        inflight.fetch_sub(1, Ordering::Relaxed);
                        return;
                    }
                    PaddedChunk::from_world(&w, coord)
                };
                let mesh = mesher::mesh_padded(&padded);
                let opaque = (!mesh.vertices.is_empty()).then(|| to_bevy_mesh(&mesh));
                inflight.fetch_sub(1, Ordering::Relaxed);
                let _ = tx.send((coord, opaque));
            })
            .detach();
    }
}

/// Applies up to `MESH_APPLY_BUDGET` finished meshes to sparse chunk entities.
pub fn receive_meshes(
    channel: Res<MeshChannel>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<BlockAssets>,
    mut entities: ResMut<ChunkEntities>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::MeshApply);
    let rx = channel.rx.lock().unwrap();
    for _ in 0..MESH_APPLY_BUDGET {
        let Ok((coord, opaque_mesh)) = rx.try_recv() else { break };
        let handle = opaque_mesh.map(|m| meshes.add(m));
        let origin = (coord * CHUNK_SIZE as i32).as_vec3();
        match entities.map.get(&coord).copied() {
            Some(entity) => {
                let mut e = commands.entity(entity);
                if let Some(h) = handle {
                    e.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                } else {
                    e.remove::<(Mesh3d, MeshMaterial3d<material::VoxelLightMaterial>)>();
                }
            }
            None => {
                if let Some(h) = handle {
                    let entity = commands
                        .spawn((
                            Transform::from_translation(origin),
                            Visibility::default(),
                            Mesh3d(h),
                            MeshMaterial3d(assets.material.clone()),
                        ))
                        .id();
                    entities.map.insert(coord, entity);
                }
            }
        }
    }
}

/// Converts the core's pure mesh into a Bevy `Mesh`.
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
