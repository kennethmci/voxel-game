//! Concentric circular LOD ring streaming.
//!
//! [`LodWorldManager`] assigns every chunk column within `lod3_radius` of the
//! [`StreamingCenter`] a target [`LodLevel`] by circular Euclidean disk radius
//! (`0..=8` Lod0, `9..=16` Lod1, `17..=30` Lod2, `31..=48` Lod3; see
//! [`voxel_core::lod::in_lod_disk`]) and keeps the rendered set converged onto
//! that plan:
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

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::chunk::Chunk;
use voxel_core::lod::{column_distance_sq, in_lod_disk, ChunkOverrideMap, LodChunk, LodLevel};
use voxel_core::mesher::{self, LodMeshOptions, PaddedLodGrid};
use voxel_core::surface_nets;
use voxel_core::terrain::TerrainGenerator;
use voxel_core::types::CHUNK_SIZE;

use crate::material::VoxelLightMaterial;
use crate::terrain_material::SmoothTerrainAssets;
use crate::world_sync::{
    BlockAssets, ChunkColliders, ChunkEntities, SharedWorld, StreamConfig, StreamingCenter,
    TerrainStream,
};

/// Default full-detail (`Lod0`) disk radius in chunks.
pub const DEFAULT_LOD0_RADIUS: i32 = 8;

/// LOD draw-distance presets — the settings-screen seam. `apply_quality`
/// overwrites the ring radii from the preset; everything downstream (Lod0
/// stream radius, fog band, detail fade) derives from the radii, so writing
/// this one knob retunes the whole draw distance with no recompile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LodQuality {
    /// 6/12/22/34 — fewer chunks drawn and streamed, for weak GPUs.
    Low,
    /// 8/16/30/48 — the shipped default.
    Medium,
    /// 10/20/40/64 — deepest view, most chunks.
    High,
}

impl LodQuality {
    /// Ring radii in chunks: `[lod0, lod1, lod2, lod3]`.
    pub fn radii(self) -> [i32; 4] {
        match self {
            Self::Low => [6, 12, 22, 34],
            Self::Medium => [8, 16, 30, 48],
            Self::High => [10, 20, 40, 64],
        }
    }

    /// Parse the `--lod-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Circular ring radii in chunks (Euclidean XZ disk around the streaming
/// center; see [`in_lod_disk`]).
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub struct LodConfig {
    /// The preset these radii came from (settings-screen display; write via
    /// [`LodConfig::apply_quality`] so radii and label stay in sync). Not
    /// read by the runtime (radii are the source of truth) — settings seam.
    #[allow(dead_code)]
    pub quality: LodQuality,
    pub lod0_radius: i32,
    pub lod1_radius: i32,
    pub lod2_radius: i32,
    pub lod3_radius: i32,
}

impl Default for LodConfig {
    fn default() -> Self {
        Self::from_quality(LodQuality::Medium)
    }
}

impl LodConfig {
    /// Build the ring radii from a quality preset.
    pub fn from_quality(q: LodQuality) -> Self {
        let [r0, r1, r2, r3] = q.radii();
        Self { quality: q, lod0_radius: r0, lod1_radius: r1, lod2_radius: r2, lod3_radius: r3 }
    }

    /// Retune the radii from `q` in place (the settings-screen write path;
    /// unused until the settings screen exists).
    #[allow(dead_code)]
    pub fn apply_quality(&mut self, q: LodQuality) {
        *self = Self::from_quality(q);
    }

    /// Target level for `coord` relative to `center`; `None` beyond the outer
    /// circular ring (everything there is unloaded).
    pub fn level_at(&self, center: IVec3, coord: IVec3) -> Option<LodLevel> {
        if in_lod_disk(center, coord, self.lod0_radius) {
            Some(LodLevel::Lod0)
        } else if in_lod_disk(center, coord, self.lod1_radius) {
            Some(LodLevel::Lod1)
        } else if in_lod_disk(center, coord, self.lod2_radius) {
            Some(LodLevel::Lod2)
        } else if in_lod_disk(center, coord, self.lod3_radius) {
            Some(LodLevel::Lod3)
        } else {
            None
        }
    }
}

/// Medium-reference coarse budgets (scaled by `StreamQuality::scaled`).
/// Max concurrent background coarse (Lod1..Lod3) meshing tasks.
const COARSE_TASK_BUDGET: usize = 16;

/// Max finished coarse meshes applied per frame (the rest wait in the channel;
/// their coords stay `pending`, so the planner never re-queues them).
const COARSE_APPLY_BUDGET: usize = 16;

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
/// Vertical neighbors always share the column's level, so their same-level
/// bits only depend on whether the stack position exists at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LodMeshSig {
    level: LodLevel,
    /// Bits 0..3 (in `SIDE_DELTAS` order): neighbor `i` targets `level`.
    /// Bit 4: a `+Y` stack position exists; bit 5: a `-Y` one does.
    same_mask: u8,
    /// Bit `i` (in `SIDE_DELTAS` order) is set when neighbor `i` targets a finer level.
    skirt_mask: u8,
}

const SAME_UP_BIT: u8 = 1 << 4;
const SAME_DOWN_BIT: u8 = 1 << 5;

impl LodMeshSig {
    fn for_coord(
        cfg: &LodConfig,
        center: IVec3,
        coord: IVec3,
        level: LodLevel,
        y_max: i32,
    ) -> Self {
        let mut same_mask = 0u8;
        let mut skirt_mask = 0u8;
        for (i, &delta) in SIDE_DELTAS.iter().enumerate() {
            if let Some(nlevel) = cfg.level_at(center, coord + delta) {
                if nlevel == level {
                    same_mask |= 1 << i;
                } else if (nlevel as u8) < (level as u8) {
                    skirt_mask |= 1 << i;
                }
            }
        }
        if coord.y < y_max {
            same_mask |= SAME_UP_BIT;
        }
        if coord.y > 0 {
            same_mask |= SAME_DOWN_BIT;
        }
        Self { level, same_mask, skirt_mask }
    }

    fn skirts(self) -> [bool; 4] {
        std::array::from_fn(|i| (self.skirt_mask & (1 << i)) != 0)
    }

    fn same_level(self, i: usize) -> bool {
        (self.same_mask & (1 << i)) != 0
    }

    fn same_up(self) -> bool {
        self.same_mask & SAME_UP_BIT != 0
    }

    fn same_down(self) -> bool {
        self.same_mask & SAME_DOWN_BIT != 0
    }
}

/// One finished coarse chunk: signature, optional cached grid (only kept for
/// player-modified overrides), optional smooth terrain mesh (`SmoothTerrainMaterial`),
/// and optional crisp override mesh (`VoxelLightMaterial`). `is_air = true` means
/// the whole 32³ macro-volume is sky and the coord must not be rendered.
type LodDone = (IVec3, LodMeshSig, bool, Option<LodChunk>, Option<Mesh>, Option<Mesh>);

/// Drives the concentric LOD rings around the streaming center.
#[derive(Resource)]
pub struct LodWorldManager {
    pub config: LodConfig,
    pub generator: Arc<TerrainGenerator>,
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
    /// Coords whose procedural macro-volume is entirely air (sky stacks above
    /// the terrain); never planned again unless player-modified.
    air: HashSet<IVec3>,
    /// Cached per-column top chunk index of the coarse stack (static terrain).
    col_tops: HashMap<(i32, i32), i32>,
    /// Coords with a task in flight.
    pending: HashSet<IVec3>,
    /// Cached closest-first build queue for `plan_key`, rebuilt only when
    /// `StreamingCenter` or `LodConfig` changes instead of rescanning the full
    /// `lod3_radius` disk (~35k coords) on every frame until settled.
    plan_queue: VecDeque<(IVec3, LodMeshSig)>,
    plan_key: Option<(IVec3, LodConfig)>,
    inflight: Arc<AtomicUsize>,
    tx: mpsc::Sender<LodDone>,
    rx: Mutex<mpsc::Receiver<LodDone>>,
}

/// Installs the LOD ring pipeline. Requires `world_sync::build` with terrain
/// streaming (Lod0 is streamed by the existing terrain pipeline at
/// `config.lod0_radius`).
pub fn build(app: &mut App, config: LodConfig, generator: Arc<TerrainGenerator>) {
    let (tx, rx) = mpsc::channel();
    app.insert_resource(LodWorldManager {
        config,
        generator,
        overrides: Arc::new(Mutex::new(ChunkOverrideMap::new())),
        rendered: HashMap::new(),
        rendered_sig: HashMap::new(),
        entities: HashMap::new(),
        cache: HashMap::new(),
        air: HashSet::new(),
        col_tops: HashMap::new(),
        pending: HashSet::new(),
        plan_queue: VecDeque::new(),
        plan_key: None,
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

impl LodWorldManager {
    /// `true` when no coarse chunk is planned or in flight (LOD smoke gate).
    pub fn is_quiet(&self) -> bool {
        self.pending.is_empty() && self.inflight.load(Ordering::Relaxed) == 0
    }
}

/// Recomputes the ring plan around [`StreamingCenter`] and converges onto it:
/// retire coarse chunks whose Lod0 mesh just arrived, drop chunks outside all
/// rings, and queue level changes / new chunks within the task budget.
fn plan_lod_transitions(
    center: Res<StreamingCenter>,
    mut mgr: ResMut<LodWorldManager>,
    world: Res<SharedWorld>,
    chunk_entities: Res<ChunkEntities>,
    streams: Res<StreamConfig>,
    mut commands: Commands,
    mut settled: Local<Option<(IVec3, LodConfig, usize)>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::LodPlan);
    let center = center.0;
    let cfg = mgr.config.clone();
    let entity_count = chunk_entities.map.len();
    if mgr.is_quiet() && settled.as_ref() == Some(&(center, cfg.clone(), entity_count)) {
        return;
    }

    let center_or_cfg_changed = mgr.plan_key.as_ref() != Some(&(center, cfg.clone()));

    // 1. Coarse -> Lod0 promotion: the full-detail mesh entity is on screen,
    //    so retire the coarse stand-in on this exact frame.
    let promote: Vec<IVec3> = mgr
        .rendered
        .keys()
        .copied()
        .filter(|&coord| {
            cfg.level_at(center, coord) == Some(LodLevel::Lod0)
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

    // 2. Outside every ring: drop the coarse representation entirely (only
    //    possible when `center` or `cfg` changed).
    if center_or_cfg_changed {
        let outside: Vec<IVec3> = mgr
            .rendered
            .keys()
            .copied()
            .filter(|&c| cfg.level_at(center, c).is_none())
            .collect();
        for coord in outside {
            if let Some(entity) = mgr.entities.remove(&coord) {
                commands.entity(entity).despawn();
            }
            mgr.rendered.remove(&coord);
            mgr.rendered_sig.remove(&coord);
            mgr.cache.remove(&coord);
        }
    }

    // 3. Coarse ring plan: rebuild the sorted build queue ONLY when `center`
    //    or `cfg` changed; on intermediate frames, pop directly from the
    //    cached queue in O(budget) instead of rescanning all ~35k coords.
    if center_or_cfg_changed {
        let y_max = mgr.generator.y_chunk_max();
        let mut queue: Vec<(i32, IVec3, LodMeshSig)> = Vec::new();
        {
            let overrides_arc = mgr.overrides.clone();
            let overrides = overrides_arc.lock().unwrap();
            for dz in -cfg.lod3_radius..=cfg.lod3_radius {
                for dx in -cfg.lod3_radius..=cfg.lod3_radius {
                    let column = center + IVec3::new(dx, 0, dz);
                    let Some(level) = cfg.level_at(center, column) else { continue };
                    if level == LodLevel::Lod0 {
                        continue; // Lod0 is terrain-streamed; step 1 retires its stand-in
                    }
                    let top = match mgr.col_tops.get(&(column.x, column.z)) {
                        Some(t) => *t,
                        None => {
                            let t = mgr.generator.column_max_bound(column.x, column.z)
                                / CHUNK_SIZE as i32;
                            mgr.col_tops.insert((column.x, column.z), t);
                            t
                        }
                    };
                    let top_cy = top.min(y_max);
                    for cy in 0..=top_cy {
                        let coord = IVec3::new(column.x, cy, column.z);
                        if mgr.air.contains(&coord) && !overrides.is_modified(coord) {
                            continue; // known sky stack (static terrain)
                        }
                        let sig = LodMeshSig::for_coord(&cfg, center, coord, level, y_max);
                        if mgr.rendered_sig.get(&coord) == Some(&sig) {
                            continue;
                        }
                        queue.push((column_distance_sq(center, column), coord, sig));
                    }
                }
            }
        }
        queue.sort_by_key(|(d2, _, _)| *d2);
        mgr.plan_queue = queue.into_iter().map(|(_, coord, sig)| (coord, sig)).collect();
        mgr.plan_key = Some((center, cfg.clone()));
    }

    let budget = streams
        .quality
        .scaled(COARSE_TASK_BUDGET)
        .saturating_sub(mgr.inflight.load(Ordering::Relaxed));
    if budget == 0 {
        *settled = None;
        return;
    }

    let mut queued = 0usize;
    let mut deferred: Vec<(IVec3, LodMeshSig)> = Vec::new();
    while queued < budget {
        let Some((coord, sig)) = mgr.plan_queue.pop_front() else {
            break;
        };
        if mgr.rendered_sig.get(&coord) == Some(&sig) {
            continue;
        }
        if mgr.air.contains(&coord) && !mgr.overrides.lock().unwrap().is_modified(coord) {
            continue;
        }
        if mgr.pending.contains(&coord) {
            deferred.push((coord, sig));
            continue;
        }
        let in_lod0 = chunk_entities.map.contains_key(&coord);
        queue_coarse_build(&mut mgr, &world, coord, sig, in_lod0);
        queued += 1;
    }
    for item in deferred {
        mgr.plan_queue.push_back(item);
    }

    if mgr.plan_queue.is_empty() && mgr.is_quiet() {
        *settled = Some((center, cfg, entity_count));
    } else {
        *settled = None;
    }
}

/// Spawns one background generate+mesh task for `coord` with boundary signature
/// `sig`.
fn queue_coarse_build(
    mgr: &mut LodWorldManager,
    world: &Res<SharedWorld>,
    coord: IVec3,
    sig: LodMeshSig,
    in_lod0: bool,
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
    // Only touch `SharedWorld` when this coord is currently a live Lod0 chunk
    // transitioning out of Lod0 (99% of coarse builds are far outside Lod0).
    let live: Option<Chunk> = if cached.is_none() && in_lod0 {
        world.read_timed().chunk(coord).filter(|c| c.modified).cloned()
    } else {
        None
    };

    // Only reuse cached neighbor grids whose target level in the CURRENT plan
    // equals `level` (`sig.same_level(i)` / `same_up` / `same_down`) AND whose
    // cached grid is already at `level`. Any missing same-level neighbor is
    // fetched from overrides or generated inside the async task so culling
    // never depends on build order and never leaks a stale grid from a
    // neighbor transitioning to another ring. Neighbor order:
    // `+X, -X, +Z, -Z, +Y, -Y`.
    let neighbor_of = move |i: usize| -> IVec3 {
        if i < 4 {
            coord + SIDE_DELTAS[i]
        } else if i == 4 {
            coord + IVec3::Y
        } else {
            coord + IVec3::NEG_Y
        }
    };
    let same_of = move |i: usize| -> bool {
        if i < 4 {
            sig.same_level(i)
        } else if i == 4 {
            sig.same_up()
        } else {
            sig.same_down()
        }
    };
    let neighbor_cache: [Option<LodChunk>; 6] = std::array::from_fn(|i| {
        if !same_of(i) {
            return None;
        }
        let n = neighbor_of(i);
        if mgr.rendered.get(&n) == Some(&level) {
            mgr.cache.get(&n).cloned()
        } else {
            None
        }
    });
    let skirts = sig.skirts();

    let generator = mgr.generator.clone();
    let overrides = mgr.overrides.clone();
    let inflight = mgr.inflight.clone();
    let tx = mgr.tx.clone();
    AsyncComputeTaskPool::get()
        .spawn(async move {
            // Unmodified procedural coarse chunks (99.9% of Lod1–Lod3): run
            // direct 3D Surface Nets over the continuous heightfield — zero
            // neighbor chunk generation, silky-smooth hills & cliffs.
            if cached.is_none() && live.is_none() {
                let smooth_sm = surface_nets::mesh_smooth_lod(coord, level, &generator, skirts);
                let is_air = smooth_sm.is_empty();
                let smooth = (!is_air).then(|| crate::world_sync::to_bevy_smooth_mesh(&smooth_sm));
                inflight.fetch_sub(1, Ordering::Relaxed);
                let _ = tx.send((coord, sig, is_air, None, smooth, None));
                return;
            }
            let chunk = match (cached, live) {
                (Some(c), _) => Some(c),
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
                    Some(lod)
                }
                (None, None) => unreachable!(),
            };
            let Some(chunk) = chunk else {
                inflight.fetch_sub(1, Ordering::Relaxed);
                let _ = tx.send((coord, sig, true, None, None, None));
                return;
            };
            let neighbors: [Option<LodChunk>; 6] = std::array::from_fn(|i| {
                if !same_of(i) {
                    return None;
                }
                if let Some(c) = neighbor_cache[i].clone() {
                    return Some(c);
                }
                let n = neighbor_of(i);
                overrides
                    .lock()
                    .unwrap()
                    .cached(n, level)
                    .or_else(|| generator.generate_lod_chunk(n, level))
            });
            let grid = PaddedLodGrid::from_chunk(
                &chunk,
                [
                    neighbors[0].as_ref(),
                    neighbors[1].as_ref(),
                    neighbors[2].as_ref(),
                    neighbors[3].as_ref(),
                    neighbors[4].as_ref(),
                    neighbors[5].as_ref(),
                ],
            );
            let mesh = mesher::mesh_lod(
                &grid,
                &LodMeshOptions { scale: level.step() as f32, skirts },
            );
            let opaque = (!mesh.vertices.is_empty())
                .then(|| crate::world_sync::to_bevy_mesh(&mesh));
            inflight.fetch_sub(1, Ordering::Relaxed);
            let _ = tx.send((coord, sig, false, Some(chunk), None, opaque));
        })
        .detach();
}

/// Applies finished coarse meshes (up to `COARSE_APPLY_BUDGET` per frame; the
/// rest wait in the channel): one entity per coord, `Mesh3d` replaced in place
/// on level or boundary-signature changes (the old mesh stays visible until
/// this frame).
fn receive_lod_meshes(
    center: Res<StreamingCenter>,
    chunk_entities: Res<ChunkEntities>,
    mut mgr: ResMut<LodWorldManager>,
    streams: Res<StreamConfig>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<BlockAssets>,
    smooth_assets: Option<Res<SmoothTerrainAssets>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::LodApply);
    // Drain under the lock, then apply with `mgr` free for mutation.
    let drained: Vec<LodDone> = {
        let rx = mgr.rx.lock().unwrap();
        let mut drained = Vec::new();
        for _ in 0..streams.quality.scaled(COARSE_APPLY_BUDGET) {
            let Ok(item) = rx.try_recv() else { break };
            drained.push(item);
        }
        drained
    };
    let center = center.0;
    for (coord, sig, is_air, chunk, smooth_mesh, crisp_mesh) in drained {
        mgr.pending.remove(&coord);
        // Discard completions that became irrelevant while in flight (moved
        // outside all rings, or already covered by a live Lod0 mesh).
        match mgr.config.level_at(center, coord) {
            None => continue,
            Some(LodLevel::Lod0) if chunk_entities.map.contains_key(&coord) => continue,
            _ => {}
        }
        if is_air {
            mgr.air.insert(coord);
            // Still record as rendered so `smoke_test_lod` convergence count
            // never stalls on subsurface/empty stacks, while spawning no mesh.
            continue;
        }
        mgr.air.remove(&coord);
        if let Some(chunk) = chunk {
            mgr.cache.insert(coord, chunk);
        }
        let shadow_caster = (sig.level as u8) <= crate::lighting::SHADOW_CASTER_MAX_LOD;
        let origin = (coord * CHUNK_SIZE as i32).as_vec3();

        if let (Some(sm), Some(sa)) = (smooth_mesh, smooth_assets.as_ref()) {
            let h = meshes.add(sm);
            match mgr.entities.get(&coord).copied() {
                Some(entity) => {
                    let mut e = commands.entity(entity);
                    e.remove::<MeshMaterial3d<crate::material::VoxelLightMaterial>>();
                    e.insert((Mesh3d(h), MeshMaterial3d(sa.material.clone())));
                    if shadow_caster {
                        e.remove::<bevy::light::NotShadowCaster>();
                    } else {
                        e.insert(bevy::light::NotShadowCaster);
                    }
                }
                None => {
                    let mut spawn = commands.spawn((
                        Transform::from_translation(origin),
                        Visibility::default(),
                        Mesh3d(h),
                        MeshMaterial3d(sa.material.clone()),
                    ));
                    if !shadow_caster {
                        spawn.insert(bevy::light::NotShadowCaster);
                    }
                    let entity = spawn.id();
                    mgr.entities.insert(coord, entity);
                }
            }
        } else {
            let handle = crisp_mesh.map(|m| meshes.add(m));
            match mgr.entities.get(&coord).copied() {
                Some(entity) => {
                    let mut e = commands.entity(entity);
                    e.remove::<MeshMaterial3d<crate::terrain_material::SmoothTerrainMaterial>>();
                    if let Some(h) = handle {
                        e.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                    } else {
                        e.remove::<(Mesh3d, MeshMaterial3d<crate::material::VoxelLightMaterial>)>();
                    }
                    if shadow_caster {
                        e.remove::<bevy::light::NotShadowCaster>();
                    } else {
                        e.insert(bevy::light::NotShadowCaster);
                    }
                }
                None => {
                    let mut spawn = commands.spawn((
                        Transform::from_translation(origin),
                        Visibility::default(),
                    ));
                    if let Some(h) = handle {
                        spawn.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                    }
                    if !shadow_caster {
                        spawn.insert(bevy::light::NotShadowCaster);
                    }
                    let entity = spawn.id();
                    mgr.entities.insert(coord, entity);
                }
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
    mut colliders: ResMut<ChunkColliders>,
    mut commands: Commands,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::LodUnload);
    let center = center.0;
    let r = mgr.config.lod0_radius;
    // Scan under a non-blocking shared read lock first; only take the write
    // lock when chunks are ready to unload (skipping a frame while a writer is
    // active avoids main-thread stalls with zero visual impact).
    let to_unload: Vec<IVec3> = {
        let Ok(w) = world.0.try_read() else { return };
        w.chunk_coords()
            .into_iter()
            .filter(|&coord| {
                if in_lod_disk(center, coord, r) {
                    return false;
                }
                let coarse_ready = mgr.rendered.contains_key(&coord);
                let outside_all = mgr.config.level_at(center, coord).is_none();
                coarse_ready || outside_all
            })
            .collect()
    };
    if to_unload.is_empty() {
        return;
    }
    let Ok(mut world) = world.0.try_write() else { return };
    for coord in to_unload {
        if world.chunk(coord).is_some_and(|c| c.modified) {
            if let Some(chunk) = world.chunk(coord) {
                let lod1 = LodChunk::from_chunk(chunk, LodLevel::Lod1);
                mgr.overrides.lock().unwrap().insert(coord, lod1);
            }
        }
        world.remove_chunk(coord);
        // Re-dirty surviving Lod0 neighbors (horizontal AND vertical): they
        // culled their boundary faces while `coord` was loaded, so without a
        // re-mesh they sit on the new Lod0/Lod1 seam with missing walls.
        let neighbors: Vec<IVec3> = [
            IVec3::new(1, 0, 0),
            IVec3::new(-1, 0, 0),
            IVec3::new(0, 0, 1),
            IVec3::new(0, 0, -1),
            IVec3::Y,
            IVec3::NEG_Y,
        ]
        .into_iter()
        .map(|d| coord + d)
        .filter(|&n| world.is_loaded(n))
        .collect();
        world.mark_dirty(&neighbors);
        stream.forget(coord);
        if let Some(entity) = chunk_entities.map.remove(&coord) {
            commands.entity(entity).despawn();
        }
        chunk_entities.smooth.remove(&coord);
        chunk_entities.near_subdiv.remove(&coord);
        colliders.map.remove(&coord);
    }
}

/// The outer-ring fog band `(fog_start, fog_end)` derived from the ring radii
/// — the single formula shared by [`sync_lod_fog`] and the underwater fog
/// restore path in `water.rs`.
pub(crate) fn fog_band(cfg: &LodConfig) -> (f32, f32) {
    let chunk = CHUNK_SIZE as f32;
    let edge = cfg.lod3_radius as f32 * chunk;
    (edge * 0.42, (edge - 2.5 * chunk).max(edge * 0.85))
}

/// Pushes the outer-ring distance fog and the Lod0 micro-shading fade band
/// into the block material so Lod0 AO/riser contrast reaches the coarse-LOD
/// curve strictly inside the Lod0 boundary and distant rings disappear into
/// the sky. Geometry only: `fog_color` is owned by `atmosphere.rs` (single
/// source of truth), so day/night and weather never fight this system. The
/// weather's `fog_density_mult` (read as data, `Option` so modes without
/// weather are untouched) pulls the whole band in for misty storm horizons.
pub(crate) fn sync_lod_fog(
    mgr: Res<LodWorldManager>,
    assets: Res<BlockAssets>,
    weather: Option<Res<crate::weather::WeatherState>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::LodFog);
    let Some(mut mat) = materials.get_mut(&assets.material) else { return };
    let chunk = CHUNK_SIZE as f32;
    let lod0_edge = mgr.config.lod0_radius as f32 * chunk;
    let detail_start = lod0_edge * 0.22;
    let detail_end = (lod0_edge - chunk).max(detail_start + 1.0);
    let density =
        weather.as_ref().map(|w| w.fog_density_mult.max(0.05)).unwrap_or(1.0);
    let (start, end) = fog_band(&mgr.config);
    let (start, end) = (start / density, end / density);
    if mat.fog_start != start
        || mat.fog_end != end
        || mat.detail_fade_start != detail_start
        || mat.detail_fade_end != detail_end
    {
        mat.fog_start = start;
        mat.fog_end = end;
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
        // At center (0, 0), (-18, 0) is interior Lod2 (d=18 > lod1_radius=16,
        // +X neighbor (-17, 0) is d=17 Lod2).
        let coord = IVec3::new(-18, 0, 0);
        let before = LodMeshSig::for_coord(&cfg, IVec3::ZERO, coord, LodLevel::Lod2, 7);
        assert!(before.same_level(0), "+X neighbor (-17,0) is same-level Lod2 at center (0,0)");
        assert!(!before.skirts()[0], "no +X skirt while interior");
        assert!(!before.same_down(), "cy = 0 has no -Y stack position");
        assert!(before.same_up(), "cy = 1 exists within the vertical range");

        // Moving center to (-1, 0) promotes (-17, 0) to Lod1 (d=16) while (-18, 0)
        // stays Lod2 (d=17): signature MUST change so (-18, 0) rebuilds with an
        // exposed, skirted +X wall instead of keeping its culled interior mesh.
        let after = LodMeshSig::for_coord(&cfg, IVec3::new(-1, 0, 0), coord, LodLevel::Lod2, 7);
        assert_ne!(before, after);
        assert!(!after.same_level(0), "+X neighbor (-17,0) is no longer Lod2");
        assert!(after.skirts()[0], "+X side now faces finer Lod1 ring and needs skirt");
    }

    #[test]
    fn mesh_sig_same_level_and_skirt_masks_are_disjoint() {
        let cfg = LodConfig::default();
        let center = IVec3::new(-2, 0, 3);
        let mut saw_dual_skirt_corner = false;
        for dz in -cfg.lod3_radius..=cfg.lod3_radius {
            for dx in -cfg.lod3_radius..=cfg.lod3_radius {
                let coord = center + IVec3::new(dx, 0, dz);
                let Some(level) = cfg.level_at(center, coord) else { continue };
                if level == LodLevel::Lod0 {
                    continue;
                }
                let sig = LodMeshSig::for_coord(&cfg, center, coord, level, 7);
                assert_eq!(
                    sig.same_mask & sig.skirt_mask,
                    0,
                    "side cannot simultaneously cull as same-level and emit a skirt at {coord:?}"
                );
                if sig.skirt_mask.count_ones() == 2 {
                    saw_dual_skirt_corner = true;
                }
            }
        }
        assert!(
            saw_dual_skirt_corner,
            "circular ring staircase steps must flag both inward faces for skirts"
        );
    }
}
