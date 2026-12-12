//! Concentric LOD ring streaming.
//!
//! [`LodWorldManager`] assigns every chunk column within `lod3_radius` of the
//! [`StreamingCenter`] a target [`LodLevel`] by Chebyshev distance
//! (`0..=6` Lod0, `7..=14` Lod1, `15..=30` Lod2, `31..=48` Lod3) and keeps the
//! rendered set converged onto that plan:
//!
//! * Coarse (Lod1–Lod3) grids are generated and meshed on the
//!   `AsyncComputeTaskPool` under a per-frame task budget, prioritized by
//!   distance to the center. Sources, in order: the [`ChunkOverrideMap`]
//!   (player edits), a still-loaded Lod0 chunk (about to leave the Lod0
//!   radius), or direct procedural sampling.
//! * Swaps are atomic per frame: a coarse chunk gets its new `Mesh3d` on the
//!   same entity the moment the replacement arrives, the Lod0 entity is
//!   despawned on the exact frame its full-detail mesh is inserted, and Lod0
//!   raw 32³ memory is only released once the coarse replacement is on screen
//!   (caching a Lod1 override first when the chunk was player-modified).
//! * Boundary sides facing a finer ring mesh with crack-sealing skirts
//!   ([`voxel_core::mesher::mesh_lod`]).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::chunk::Chunk;
use voxel_core::lod::{ChunkOverrideMap, LodChunk, LodLevel};
use voxel_core::mesher::{self, ChunkMesh, LodMeshOptions, PaddedLodGrid};
use voxel_core::terrain::TerrainConfig;
use voxel_core::types::CHUNK_SIZE;

use crate::material::VoxelLightMaterial;
use crate::player::SKY_COLOR;
use crate::world_sync::{BlockAssets, ChunkEntities, SharedWorld, StreamingCenter, TerrainStream};

/// Ring radii in chunks (Chebyshev distance from the streaming center).
#[derive(Resource, Clone, Debug)]
pub struct LodConfig {
    pub lod0_radius: i32,
    pub lod1_radius: i32,
    pub lod2_radius: i32,
    pub lod3_radius: i32,
}

impl Default for LodConfig {
    fn default() -> Self {
        Self { lod0_radius: 6, lod1_radius: 14, lod2_radius: 30, lod3_radius: 48 }
    }
}

impl LodConfig {
    /// Target level for a chunk column at Chebyshev distance `d`; `None`
    /// beyond the outer ring (everything there is unloaded).
    pub fn level_at(&self, d: i32) -> Option<LodLevel> {
        if d <= self.lod0_radius {
            Some(LodLevel::Lod0)
        } else if d <= self.lod1_radius {
            Some(LodLevel::Lod1)
        } else if d <= self.lod2_radius {
            Some(LodLevel::Lod2)
        } else if d <= self.lod3_radius {
            Some(LodLevel::Lod3)
        } else {
            None
        }
    }
}

/// Max concurrent background coarse (Lod1..Lod3) meshing tasks.
const COARSE_TASK_BUDGET: usize = 16;

/// Horizontal neighbor offsets in [`LOD_SIDES`] order (`+X, -X, +Z, -Z`).
const SIDE_DELTAS: [IVec3; 4] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// Boundary signature that fully determines a coarse chunk's mesh for a given
/// `LodChunk` grid: when `StreamingCenter` moves, a chunk that stays at the
/// same `LodLevel` can move onto or off a ring boundary, changing which sides
/// cull against same-level neighbors and which sides emit skirts/nudges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LodMeshSig {
    level: LodLevel,
    /// Bit `i` (in `SIDE_DELTAS` order) is set when neighbor `i` targets `level`.
    same_mask: u8,
    /// Bit `i` (in `SIDE_DELTAS` order) is set when neighbor `i` targets a finer level.
    skirt_mask: u8,
}

impl LodMeshSig {
    fn for_coord(cfg: &LodConfig, center: IVec3, coord: IVec3, level: LodLevel) -> Self {
        let mut same_mask = 0u8;
        let mut skirt_mask = 0u8;
        for (i, &delta) in SIDE_DELTAS.iter().enumerate() {
            if let Some(nlevel) = cfg.level_at(ring_distance(center, coord + delta)) {
                if nlevel == level {
                    same_mask |= 1 << i;
                } else if (nlevel as u8) < (level as u8) {
                    skirt_mask |= 1 << i;
                }
            }
        }
        Self { level, same_mask, skirt_mask }
    }

    fn skirts(self) -> [bool; 4] {
        std::array::from_fn(|i| (self.skirt_mask & (1 << i)) != 0)
    }

    fn same_level(self, i: usize) -> bool {
        (self.same_mask & (1 << i)) != 0
    }
}

/// One finished coarse chunk: signature, grid (for neighbor halos), and mesh.
type LodDone = (IVec3, LodMeshSig, LodChunk, ChunkMesh);

/// Drives the concentric LOD rings around the streaming center.
#[derive(Resource)]
pub struct LodWorldManager {
    pub config: LodConfig,
    pub terrain: TerrainConfig,
    /// Persistent player-edit coarse representations (shared with tasks).
    overrides: Arc<Mutex<ChunkOverrideMap>>,
    /// Coarse chunks currently on screen: coord -> rendered level.
    pub rendered: HashMap<IVec3, LodLevel>,
    /// Boundary signature each currently rendered coarse mesh was built with.
    rendered_sig: HashMap<IVec3, LodMeshSig>,
    /// One render entity per coarse coord; its `Mesh3d` is swapped on level
    /// changes so transitions never show a hole.
    entities: HashMap<IVec3, Entity>,
    /// Built coarse grids, kept for same-level neighbor halos.
    cache: HashMap<IVec3, LodChunk>,
    /// Coords with a task in flight.
    pending: HashSet<IVec3>,
    inflight: Arc<AtomicUsize>,
    tx: mpsc::Sender<LodDone>,
    rx: Mutex<mpsc::Receiver<LodDone>>,
}

/// Installs the LOD ring pipeline. Requires `world_sync::build` with terrain
/// streaming (Lod0 is streamed by the existing terrain pipeline at
/// `config.lod0_radius`).
pub fn build(app: &mut App, config: LodConfig, terrain: TerrainConfig) {
    let (tx, rx) = mpsc::channel();
    app.insert_resource(LodWorldManager {
        config,
        terrain,
        overrides: Arc::new(Mutex::new(ChunkOverrideMap::new())),
        rendered: HashMap::new(),
        rendered_sig: HashMap::new(),
        entities: HashMap::new(),
        cache: HashMap::new(),
        pending: HashSet::new(),
        inflight: Arc::new(AtomicUsize::new(0)),
        tx,
        rx: Mutex::new(rx),
    });
    app.add_systems(
        Update,
        (plan_lod_transitions, receive_lod_meshes, unload_far_lod0, sync_lod_fog)
            .chain()
            // Coarse retirements must observe this frame's Lod0 mesh arrivals.
            .after(crate::world_sync::receive_meshes),
    );
}

/// Chebyshev distance of `coord` from `center` in the chunk XZ plane.
fn ring_distance(center: IVec3, coord: IVec3) -> i32 {
    (coord.x - center.x).abs().max((coord.z - center.z).abs())
}

/// Recomputes the ring plan around [`StreamingCenter`] and converges onto it:
/// retire coarse chunks whose Lod0 mesh just arrived, drop chunks outside all
/// rings, and queue level changes / new chunks within the task budget.
fn plan_lod_transitions(
    center: Res<StreamingCenter>,
    mut mgr: ResMut<LodWorldManager>,
    world: Res<SharedWorld>,
    chunk_entities: Res<ChunkEntities>,
    mut commands: Commands,
) {
    let center = center.0;
    let cfg = mgr.config.clone();

    // 1. Coarse -> Lod0 promotion: the full-detail mesh entity is on screen,
    //    so retire the coarse stand-in on this exact frame.
    let promote: Vec<IVec3> = mgr
        .rendered
        .keys()
        .copied()
        .filter(|&coord| {
            cfg.level_at(ring_distance(center, coord)) == Some(LodLevel::Lod0)
                && chunk_entities.map.contains_key(&coord)
        })
        .collect();
    for coord in promote {
        if let Some(entity) = mgr.entities.remove(&coord) {
            commands.entity(entity).despawn();
        }
        mgr.rendered.remove(&coord);
        mgr.rendered_sig.remove(&coord);
        mgr.cache.remove(&coord);
    }

    // 2. Outside every ring: drop the coarse representation entirely.
    let outside: Vec<IVec3> = mgr
        .rendered
        .keys()
        .copied()
        .filter(|&c| cfg.level_at(ring_distance(center, c)).is_none())
        .collect();
    for coord in outside {
        if let Some(entity) = mgr.entities.remove(&coord) {
            commands.entity(entity).despawn();
        }
        mgr.rendered.remove(&coord);
        mgr.rendered_sig.remove(&coord);
        mgr.cache.remove(&coord);
    }

    // 3. Coarse ring: queue builds for new coords, level changes, AND boundary
    //    signature changes (a chunk staying at the same level whose neighbor
    //    ring shifted needs its halos/skirts rebuilt or it will leave missing
    //    side walls along the new seam), closest first, within the task budget.
    let mut queue: Vec<(i32, IVec3, LodMeshSig)> = Vec::new();
    for dz in -cfg.lod3_radius..=cfg.lod3_radius {
        for dx in -cfg.lod3_radius..=cfg.lod3_radius {
            let coord = center + IVec3::new(dx, 0, dz);
            let d = dx.abs().max(dz.abs());
            let Some(level) = cfg.level_at(d) else { continue };
            if level == LodLevel::Lod0 {
                continue; // Lod0 is terrain-streamed; step 1 retires its stand-in
            }
            if mgr.pending.contains(&coord) {
                continue;
            }
            let sig = LodMeshSig::for_coord(&cfg, center, coord, level);
            if mgr.rendered_sig.get(&coord) == Some(&sig) {
                continue;
            }
            queue.push((d, coord, sig));
        }
    }
    queue.sort_by_key(|(d, _, _)| *d);
    let budget = COARSE_TASK_BUDGET.saturating_sub(mgr.inflight.load(Ordering::Relaxed));
    for (_, coord, sig) in queue.into_iter().take(budget) {
        queue_coarse_build(&mut mgr, &world, coord, sig);
    }
}

/// Spawns one background generate+mesh task for `coord` with boundary signature
/// `sig`.
fn queue_coarse_build(
    mgr: &mut LodWorldManager,
    world: &Res<SharedWorld>,
    coord: IVec3,
    sig: LodMeshSig,
) {
    let level = sig.level;
    mgr.pending.insert(coord);
    mgr.inflight.fetch_add(1, Ordering::Relaxed);

    // Reuse the cached grid when only the boundary signature changed at the
    // same level; otherwise source priority is cached override (player edits)
    // > live modified Lod0 chunk leaving Lod0 > procedural coarse sampling.
    let cached = if mgr.rendered.get(&coord) == Some(&level) {
        mgr.cache.get(&coord).cloned()
    } else {
        None
    }
    .or_else(|| mgr.overrides.lock().unwrap().cached(coord, level));
    let live: Option<Chunk> = if cached.is_none() {
        world.0.lock().unwrap().chunk(coord).filter(|c| c.modified).cloned()
    } else {
        None
    };

    // Only reuse cached neighbor grids whose target level in the CURRENT plan
    // equals `level` (`sig.same_level(i)`) AND whose cached grid is already at
    // `level`. Any missing same-level neighbor is fetched from overrides or
    // generated inside the async task so culling never depends on build order
    // and never leaks a stale grid from a neighbor transitioning to another ring.
    let neighbor_cache: [Option<LodChunk>; 4] = std::array::from_fn(|i| {
        if !sig.same_level(i) {
            return None;
        }
        let n = coord + SIDE_DELTAS[i];
        if mgr.rendered.get(&n) == Some(&level) {
            mgr.cache.get(&n).cloned()
        } else {
            None
        }
    });
    let skirts = sig.skirts();

    let terrain = mgr.terrain.clone();
    let overrides = mgr.overrides.clone();
    let inflight = mgr.inflight.clone();
    let tx = mgr.tx.clone();
    AsyncComputeTaskPool::get()
        .spawn(async move {
            let chunk = match (cached, live) {
                (Some(c), _) => c,
                (None, Some(chunk)) => {
                    // Downsample the player-modified chunk while it is still
                    // loaded, and keep a Lod1 copy so the structure survives
                    // after the Lod0 memory is released.
                    let mut map = overrides.lock().unwrap();
                    if level != LodLevel::Lod1 {
                        let lod1 = LodChunk::from_chunk(&chunk, LodLevel::Lod1);
                        map.insert(coord, lod1);
                    }
                    let lod = LodChunk::from_chunk(&chunk, level);
                    map.insert(coord, lod.clone());
                    lod
                }
                (None, None) => terrain.generate_lod_chunk(coord, level),
            };
            let neighbors: [Option<LodChunk>; 4] = std::array::from_fn(|i| {
                if !sig.same_level(i) {
                    return None;
                }
                if let Some(c) = neighbor_cache[i].clone() {
                    return Some(c);
                }
                let n = coord + SIDE_DELTAS[i];
                overrides
                    .lock()
                    .unwrap()
                    .cached(n, level)
                    .or_else(|| Some(terrain.generate_lod_chunk(n, level)))
            });
            let grid = PaddedLodGrid::from_chunk(
                &chunk,
                [
                    neighbors[0].as_ref(),
                    neighbors[1].as_ref(),
                    neighbors[2].as_ref(),
                    neighbors[3].as_ref(),
                ],
            );
            let mesh = mesher::mesh_lod(
                &grid,
                &LodMeshOptions { scale: level.step() as f32, skirts },
            );
            inflight.fetch_sub(1, Ordering::Relaxed);
            let _ = tx.send((coord, sig, chunk, mesh));
        })
        .detach();
}

/// Applies finished coarse meshes: one entity per coord, `Mesh3d` replaced in
/// place on level or boundary-signature changes (the old mesh stays visible
/// until this frame).
fn receive_lod_meshes(
    center: Res<StreamingCenter>,
    chunk_entities: Res<ChunkEntities>,
    mut mgr: ResMut<LodWorldManager>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<BlockAssets>,
) {
    // Drain under the lock, then apply with `mgr` free for mutation.
    let drained: Vec<LodDone> = {
        let rx = mgr.rx.lock().unwrap();
        let mut drained = Vec::new();
        while let Ok(item) = rx.try_recv() {
            drained.push(item);
        }
        drained
    };
    let center = center.0;
    for (coord, sig, chunk, chunk_mesh) in drained {
        mgr.pending.remove(&coord);
        // Discard completions that became irrelevant while in flight (moved
        // outside all rings, or already covered by a live Lod0 mesh).
        match mgr.config.level_at(ring_distance(center, coord)) {
            None => continue,
            Some(LodLevel::Lod0) if chunk_entities.map.contains_key(&coord) => continue,
            _ => {}
        }
        let handle = meshes.add(crate::world_sync::to_bevy_mesh(&chunk_mesh));
        mgr.cache.insert(coord, chunk);
        match mgr.entities.get(&coord).copied() {
            Some(entity) => {
                commands.entity(entity).insert(Mesh3d(handle));
            }
            None => {
                let origin = (coord * CHUNK_SIZE as i32).as_vec3();
                let entity = commands
                    .spawn((
                        Mesh3d(handle),
                        MeshMaterial3d(assets.material.clone()),
                        Transform::from_translation(origin),
                    ))
                    .id();
                mgr.entities.insert(coord, entity);
            }
        }
        mgr.rendered.insert(coord, sig.level);
        mgr.rendered_sig.insert(coord, sig);
    }
}

/// Releases Lod0 raw 32³ memory once a chunk has left the Lod0 radius *and*
/// its coarse replacement is on screen (caching a Lod1 override first when
/// the chunk was player-modified), and despawns the Lod0 mesh entity on the
/// exact frame the coarse one takes over.
fn unload_far_lod0(
    world: Res<SharedWorld>,
    center: Res<StreamingCenter>,
    mgr: Res<LodWorldManager>,
    mut stream: ResMut<TerrainStream>,
    mut chunk_entities: ResMut<ChunkEntities>,
    mut commands: Commands,
) {
    let center = center.0;
    let r = mgr.config.lod0_radius;
    let mut world = world.0.lock().unwrap();
    for coord in world.chunk_coords() {
        let d = ring_distance(center, coord);
        if d <= r {
            continue;
        }
        let coarse_ready = mgr.rendered.contains_key(&coord);
        let outside_all = mgr.config.level_at(d).is_none();
        if !coarse_ready && !outside_all {
            continue; // keep Lod0 until plan_lod_transitions puts coarse up
        }
        if world.chunk(coord).is_some_and(|c| c.modified) {
            if let Some(chunk) = world.chunk(coord) {
                let lod1 = LodChunk::from_chunk(chunk, LodLevel::Lod1);
                mgr.overrides.lock().unwrap().insert(coord, lod1);
            }
        }
        world.remove_chunk(coord);
        // Re-dirty surviving Lod0 horizontal neighbors: they culled their
        // boundary faces while `coord` was loaded, so without a re-mesh they
        // sit on the new Lod0/Lod1 seam with missing cliff walls.
        let neighbors: Vec<IVec3> = SIDE_DELTAS
            .iter()
            .map(|&d| coord + d)
            .filter(|&n| world.is_loaded(n))
            .collect();
        world.mark_dirty(&neighbors);
        stream.forget(coord);
        if let Some(entity) = chunk_entities.map.remove(&coord) {
            commands.entity(entity).despawn();
        }
    }
}

/// Pushes the outer-ring distance fog and the Lod0 micro-shading fade band
/// into the block material so Lod0 AO/riser contrast reaches the coarse-LOD
/// curve strictly inside the Lod0 boundary and distant rings disappear into the
/// sky color.
fn sync_lod_fog(
    mgr: Res<LodWorldManager>,
    assets: Res<BlockAssets>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    let Some(mut mat) = materials.get_mut(&assets.material) else { return };
    let chunk = CHUNK_SIZE as f32;
    let lod0_edge = mgr.config.lod0_radius as f32 * chunk;
    let detail_start = lod0_edge * 0.22;
    let detail_end = (lod0_edge - chunk).max(detail_start + 1.0);
    let edge = mgr.config.lod3_radius as f32 * chunk;
    let (start, end) = (edge * 0.55, edge * 0.98);
    let color = SKY_COLOR.to_linear();
    if mat.fog_start != start
        || mat.fog_end != end
        || mat.fog_color != color
        || mat.detail_fade_start != detail_start
        || mat.detail_fade_end != detail_end
    {
        mat.fog_start = start;
        mat.fog_end = end;
        mat.fog_color = color;
        mat.detail_fade_start = detail_start;
        mat.detail_fade_end = detail_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_sig_changes_when_streaming_center_shifts_boundary() {
        let cfg = LodConfig::default();
        // At center (0, 0), (-16, 0) is interior Lod2 (d=16, +X neighbor (-15, 0) is d=15 Lod2).
        let coord = IVec3::new(-16, 0, 0);
        let before = LodMeshSig::for_coord(&cfg, IVec3::ZERO, coord, LodLevel::Lod2);
        assert!(before.same_level(0), "+X neighbor (-15,0) is same-level Lod2 at center (0,0)");
        assert!(!before.skirts()[0], "no +X skirt while interior");

        // Moving center to (-1, 0) promotes (-15, 0) to Lod1 (d=14) while (-16, 0)
        // stays Lod2 (d=15): signature MUST change so (-16, 0) rebuilds with an
        // exposed, skirted +X wall instead of keeping its culled interior mesh.
        let after = LodMeshSig::for_coord(&cfg, IVec3::new(-1, 0, 0), coord, LodLevel::Lod2);
        assert_ne!(before, after);
        assert!(!after.same_level(0), "+X neighbor (-15,0) is no longer Lod2");
        assert!(after.skirts()[0], "+X side now faces finer Lod1 ring and needs skirt");
    }

    #[test]
    fn mesh_sig_same_level_and_skirt_masks_are_disjoint() {
        let cfg = LodConfig::default();
        let center = IVec3::new(-2, 0, 3);
        for dz in -cfg.lod3_radius..=cfg.lod3_radius {
            for dx in -cfg.lod3_radius..=cfg.lod3_radius {
                let coord = center + IVec3::new(dx, 0, dz);
                let Some(level) = cfg.level_at(ring_distance(center, coord)) else { continue };
                if level == LodLevel::Lod0 {
                    continue;
                }
                let sig = LodMeshSig::for_coord(&cfg, center, coord, level);
                assert_eq!(
                    sig.same_mask & sig.skirt_mask,
                    0,
                    "side cannot simultaneously cull as same-level and emit a skirt at {coord:?}"
                );
            }
        }
    }
}
