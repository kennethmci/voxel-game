//! Async chunk meshing + entity spawning.
//!
//! Dirty chunks are snapshotted into `PaddedChunk`s under the world lock,
//! meshed on the `AsyncComputeTaskPool` (pure mesher, no locks), and the
//! results are streamed back over a channel and applied to chunk entities.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::chunk::Chunk;
use voxel_core::mesher::{self, ChunkMesh, PaddedChunk};
use voxel_core::terrain::TerrainConfig;
use voxel_core::types::CellData;
use voxel_core::world::VoxelWorld;

use crate::material::{self, VoxelLightMaterial};
use crate::textures;

/// Shared world handle so mesh tasks never hold a Bevy resource lock.
#[derive(Resource)]
pub struct SharedWorld(pub Arc<Mutex<VoxelWorld>>);

/// Material + texture handles created once at startup.
#[derive(Resource)]
pub struct BlockAssets {
    pub material: Handle<VoxelLightMaterial>,
}

/// Entity per chunk coordinate, updated in place when fresh meshes arrive.
#[derive(Resource, Default)]
pub struct ChunkEntities {
    pub map: HashMap<IVec3, Entity>,
}

/// Channel carrying finished meshes from the compute pool back to the main world.
/// The receiver is mutex-wrapped because `Resource` requires `Sync`.
#[derive(Resource)]
pub struct MeshChannel {
    tx: mpsc::Sender<(IVec3, ChunkMesh)>,
    rx: Mutex<mpsc::Receiver<(IVec3, ChunkMesh)>>,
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

/// Terrain generation streaming state: which chunks were requested and the
/// channel carrying generated cell arrays back to the main world.
#[derive(Resource)]
pub struct TerrainStream {
    pub config: TerrainConfig,
    pub radius: i32,
    generated: HashSet<IVec3>,
    tx: mpsc::Sender<(IVec3, Vec<CellData>)>,
    rx: Mutex<mpsc::Receiver<(IVec3, Vec<CellData>)>>,
}

/// Installs the world-sync pipeline for `world`. When `terrain` is given,
/// chunks are also streamed in around [`StreamingCenter`] on the compute pool,
/// out to `lod0_radius` chunks (the full-detail core of the LOD rings).
pub fn build(
    app: &mut App,
    world: VoxelWorld,
    terrain: Option<TerrainConfig>,
    lod0_radius: i32,
) {
    material::build(app);
    app.insert_resource(SharedWorld(Arc::new(Mutex::new(world))))
        .init_resource::<MeshChannel>()
        .init_resource::<ChunkEntities>()
        .add_systems(Startup, setup_block_assets)
        .add_systems(Update, (queue_dirty_chunks, receive_meshes).chain());
    if let Some(config) = terrain {
        let (tx, rx) = mpsc::channel();
        app.insert_resource(StreamingCenter(IVec3::ZERO)).insert_resource(TerrainStream {
            config,
            radius: lod0_radius.max(1),
            generated: HashSet::new(),
            tx,
            rx: Mutex::new(rx),
        });
        app.add_systems(Update, (stream_terrain, receive_terrain).chain());
    }
}

fn setup_block_assets(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    let atlas = images.add(textures::block_texture_array());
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
        block_atlas: atlas,
    });
    commands.insert_resource(BlockAssets { material });
}

/// Requests terrain generation for every unloaded chunk within the circular
/// Lod0 stream disk around [`StreamingCenter`].
fn stream_terrain(
    world: Res<SharedWorld>,
    center: Res<StreamingCenter>,
    mut stream: ResMut<TerrainStream>,
) {
    let (radius, center) = (stream.radius, center.0);
    let world = world.0.lock().unwrap();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let coord = center + IVec3::new(dx, 0, dz);
            if !voxel_core::lod::in_lod_disk(center, coord, radius) {
                continue;
            }
            if stream.generated.contains(&coord) || world.is_loaded(coord) {
                continue;
            }
            stream.generated.insert(coord);
            let config = stream.config.clone();
            let tx = stream.tx.clone();
            AsyncComputeTaskPool::get()
                .spawn(async move {
                    let cells = config.generate_chunk_cells(coord);
                    let _ = tx.send((coord, cells));
                })
                .detach();
        }
    }
}

/// Inserts generated chunks into the world (marks them dirty for meshing).
/// Already-meshed horizontal neighbors are re-dirtied too: a chunk meshed
/// while a neighbor was missing emitted its boundary faces against the air
/// halo, and once the neighbor lands those faces sit buried in solid ground,
/// poking out as dark seam lines. Re-meshing the neighbor pair culls them.
fn receive_terrain(world: Res<SharedWorld>, stream: Res<TerrainStream>) {
    let mut world = world.0.lock().unwrap();
    while let Ok((coord, cells)) = stream.rx.lock().unwrap().try_recv() {
        world.insert_chunk(Chunk::with_cells(coord, cells));
        let neighbors: Vec<IVec3> = [
            coord + IVec3::new(1, 0, 0),
            coord + IVec3::new(-1, 0, 0),
            coord + IVec3::new(0, 0, 1),
            coord + IVec3::new(0, 0, -1),
        ]
        .into_iter()
        .filter(|&n| world.is_loaded(n))
        .collect();
        world.mark_dirty(&neighbors);
    }
}

impl TerrainStream {
    /// Forgets that `coord` was generated so it can be streamed again after the
    /// LOD manager released its Lod0 memory.
    pub fn forget(&mut self, coord: IVec3) {
        self.generated.remove(&coord);
    }
}

/// Snapshots every dirty chunk and spawns a background meshing task for it.
/// Dirty flags clear at snapshot time; later edits re-dirty and re-mesh.
fn queue_dirty_chunks(world: Res<SharedWorld>, channel: ResMut<MeshChannel>) {
    let mut world = world.0.lock().unwrap();
    for coord in world.dirty_chunk_coords() {
        let padded = Arc::new(PaddedChunk::from_world(&world, coord));
        world.clear_dirty(coord);
        let tx = channel.tx.clone();
        AsyncComputeTaskPool::get()
            .spawn(async move {
                let mesh = mesher::mesh_padded(&padded);
                let _ = tx.send((coord, mesh));
            })
            .detach();
    }
}

/// Applies finished meshes to chunk entities (spawn on first sight, replace
/// the `Mesh3d` handle on updates). `pub` so the LOD manager can chain its
/// ring transitions after this frame's Lod0 mesh arrivals.
pub fn receive_meshes(
    channel: ResMut<MeshChannel>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<BlockAssets>,
    mut entities: ResMut<ChunkEntities>,
) {
    while let Ok((coord, chunk_mesh)) = channel.rx.lock().unwrap().try_recv() {
        let handle = meshes.add(to_bevy_mesh(&chunk_mesh));
        let origin = IVec3::new(
            coord.x * voxel_core::types::CHUNK_SIZE as i32,
            coord.y * voxel_core::types::CHUNK_SIZE as i32,
            coord.z * voxel_core::types::CHUNK_SIZE as i32,
        )
        .as_vec3();
        match entities.map.get(&coord).copied() {
            Some(entity) => {
                commands.entity(entity).insert(Mesh3d(handle));
            }
            None => {
                let entity = commands
                    .spawn((
                        Mesh3d(handle),
                        MeshMaterial3d(assets.material.clone()),
                        Transform::from_translation(origin),
                    ))
                    .id();
                entities.map.insert(coord, entity);
            }
        }
    }
}

/// Converts the core's pure mesh into a Bevy `Mesh`.
///
/// `ATTRIBUTE_COLOR` carries light (not material color): `r` skylight * ao,
/// `g` blocklight * ao, `b` raw face shade, `a` raw ao (`0.45..=1.0`). Block
/// identity moves to the custom float attribute the material uses as a
/// texture-array layer index. Normals are dropped: the shader is unlit.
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
    mesh.insert_indices(bevy::mesh::Indices::U32(cm.indices.clone()));
    mesh
}
