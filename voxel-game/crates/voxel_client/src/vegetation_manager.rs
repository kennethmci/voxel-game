//! Dedicated vegetation LOD streaming — the client half of the micro-voxel
//! plan, mirroring [`crate::lod_manager`]'s proven async pattern on its own
//! radii and its own entity set.
//!
//! Every chunk *column* within `lod2_radius` of the [`StreamingCenter`] gets
//! one render entity whose `Mesh3d` is atomically swapped as the column
//! crosses the VegLod0/1/2 disk boundaries (one draw call per column per
//! level — never one entity per grass blade). The heavy work (deterministic
//! placement + template stamping) runs on the `AsyncComputeTaskPool` under a
//! per-frame budget, closest-first.
//!
//! Terrain-edit sync: when a loaded Lod0 chunk first reports `modified`
//! (player mined or placed a block), its column is re-meshed with a `cleared`
//! set derived from the live world — mining the grass under a tree or paving
//! over a tuft removes that instance cleanly, and chopping a trunk cell
//! collapses its micro-voxel canopy.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};

use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;

use voxel_core::lod::column_distance_sq;
use voxel_core::terrain::TerrainGenerator;
use voxel_core::types::CHUNK_SIZE;
use voxel_core::vegetation::{self, TreeCollider, VegArchetypeLibrary, VegLodConfig, VegLodLevel};
use voxel_core::world::VoxelWorld;

use crate::vegetation::{VegetationMaterial, ATTRIBUTE_VEG_TINT};
use crate::world_sync::{SharedWorld, StreamingCenter, StreamConfig};

/// Medium-reference budget: max concurrent background vegetation meshing
/// tasks per frame (scaled by `StreamQuality::scaled`).
const VEG_TASK_BUDGET: usize = 12;

/// Max finished vegetation meshes applied per frame.
const VEG_APPLY_BUDGET: usize = 16;

/// The shared vegetation material handle (created once at startup).
#[derive(Resource)]
pub struct VegAssets {
    pub material: Handle<VegetationMaterial>,
}

/// Side length (in chunks) of one far-forest 2D billboard super-chunk
/// (`4×4` chunks = `128×128 m` per draw call → ~420 draw calls cover a 1.5 km
/// radius mountain forest of 40,000+ trees).
const FAR_SUPER_SIZE: i32 = 4;

/// Medium-reference budget: max concurrent background far super-chunk builds.
const FAR_TASK_BUDGET: usize = 6;

/// Max finished 4×4 far-forest super-chunk meshes uploaded to the GPU per frame
/// (keeps frame-time spikes low while still filling a 1.5 km forest in <1 s).
const FAR_APPLY_BUDGET: usize = 4;

/// One finished chunk column: level it was meshed at + the Bevy mesh (`None`
/// when the column holds no vegetation at that level) + optional trunk
/// colliders (populated for `VegLod0` columns near the player).
type VegDone = ((i32, i32), VegLodLevel, Option<Mesh>, Option<Vec<TreeCollider>>);

/// One finished 4×4 far-forest super-chunk: `(super_key, sub_column_mask, mesh)`.
type FarVegDone = ((i32, i32), u16, Option<Mesh>);

/// Drives the concentric vegetation disks around the streaming center.
#[derive(Resource)]
pub struct VegLodManager {
    pub config: VegLodConfig,
    generator: Arc<TerrainGenerator>,
    archetypes: Arc<VegArchetypeLibrary>,
    world: Arc<RwLock<VoxelWorld>>,
    /// Near/mid (`VegLod0`/`VegLod1`) columns currently on screen.
    pub rendered: HashMap<(i32, i32), VegLodLevel>,
    /// One render entity per near/mid column; its `Mesh3d` is swapped on level
    /// changes so transitions never show a hole.
    entities: HashMap<(i32, i32), Entity>,
    /// Solid tree trunk colliders for near (`VegLod0`) columns.
    tree_colliders: HashMap<(i32, i32), Vec<TreeCollider>>,
    /// Near/mid columns with a task in flight.
    pending: HashSet<(i32, i32)>,
    /// Lod0 chunk coords whose `modified` flag has already triggered a veg
    /// rebuild (each fresh edit re-appears here once per edit burst).
    edited_seen: HashSet<IVec3>,
    inflight: Arc<AtomicUsize>,
    tx: mpsc::Sender<VegDone>,
    rx: Mutex<mpsc::Receiver<VegDone>>,
    /// Far-forest (`VegLod2`) 4×4 super-chunks rendered on screen: key -> 16-bit
    /// mask of active `VegLod2` sub-columns.
    far_rendered: HashMap<(i32, i32), u16>,
    far_entities: HashMap<(i32, i32), Entity>,
    far_pending: HashSet<(i32, i32)>,
    far_plan_queue: VecDeque<((i32, i32), u16)>,
    far_plan_key: Option<(IVec3, VegLodConfig)>,
    far_inflight: Arc<AtomicUsize>,
    far_tx: mpsc::Sender<FarVegDone>,
    far_rx: Mutex<mpsc::Receiver<FarVegDone>>,
}

/// Installs the vegetation pipeline. Requires `world_sync::build` (for
/// [`StreamingCenter`] + [`SharedWorld`]) and runs alongside the terrain LOD
/// manager with fully independent radii.
pub fn build(
    app: &mut App,
    config: VegLodConfig,
    generator: Arc<TerrainGenerator>,
    world: Arc<RwLock<VoxelWorld>>,
) {
    crate::vegetation::build(app);
    let (tx, rx) = mpsc::channel();
    let (far_tx, far_rx) = mpsc::channel();
    app.insert_resource(VegLodManager {
        config,
        generator,
        archetypes: Arc::new(VegArchetypeLibrary::new()),
        world,
        rendered: HashMap::new(),
        entities: HashMap::new(),
        tree_colliders: HashMap::new(),
        pending: HashSet::new(),
        edited_seen: HashSet::new(),
        inflight: Arc::new(AtomicUsize::new(0)),
        tx,
        rx: Mutex::new(rx),
        far_rendered: HashMap::new(),
        far_entities: HashMap::new(),
        far_pending: HashSet::new(),
        far_plan_queue: VecDeque::new(),
        far_plan_key: None,
        far_inflight: Arc::new(AtomicUsize::new(0)),
        far_tx,
        far_rx: Mutex::new(far_rx),
    });
    app.add_systems(Startup, setup_veg_assets)
        .add_systems(
            Update,
            (plan_veg_lod, receive_veg_meshes)
                .chain()
                .after(crate::world_sync::receive_meshes),
        )
        .add_systems(
            Update,
            crate::vegetation::sync_vegetation_material
                .after(crate::atmosphere::sync_voxel_material),
        );
}

/// Creates the shared vegetation material. Neutral defaults; every field is
/// overwritten by `sync_vegetation_material` on the first frame.
fn setup_veg_assets(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<VegetationMaterial>>,
) {
    let sprites = images.add(crate::textures::veg_sprite_texture_array());
    let material = materials.add(VegetationMaterial {
        sun_color: LinearRgba::WHITE,
        torch_color: LinearRgba::WHITE,
        fog_color: LinearRgba::WHITE,
        sun_dir: Vec4::Y,
        params0: Vec4::new(0.1, 1e9, 1e9 + 1.0, 0.0),
        wind: Vec4::new(1.0, 0.0, 0.15, 0.0),
        sky_zenith: Vec4::new(0.2, 0.2, 0.25, 1.0),
        ground_bounce: Vec4::new(0.05, 0.045, 0.04, 1.0),
        fog_params: Vec4::ZERO,
        sprites,
    });
    commands.insert_resource(VegAssets { material });
}

impl VegLodManager {
    /// World distance at which grass fully shrinks into the turf (VegLod0 edge).
    pub fn grass_fade_end(&self) -> f32 {
        self.config.lod0_radius as f32 * CHUNK_SIZE as f32
    }

    /// `true` when no vegetation task is planned or in flight (LOD smoke gate).
    pub fn is_quiet(&self) -> bool {
        self.pending.is_empty()
            && self.inflight.load(Ordering::Relaxed) == 0
            && self.far_pending.is_empty()
            && self.far_plan_queue.is_empty()
            && self.far_inflight.load(Ordering::Relaxed) == 0
    }

    /// True if an axis-aligned player box `[min, max]` overlaps any loaded
    /// tree trunk collider in the overlapping chunk columns.
    pub fn collides_player(&self, min: Vec3, max: Vec3) -> bool {
        let cs = CHUNK_SIZE as i32;
        let cx0 = (min.x - 1.5).floor() as i32;
        let cx1 = (max.x + 1.5).floor() as i32;
        let cz0 = (min.z - 1.5).floor() as i32;
        let cz1 = (max.z + 1.5).floor() as i32;
        let min_a = [min.x, min.y, min.z];
        let max_a = [max.x, max.y, max.z];
        for cz in cz0.div_euclid(cs)..=cz1.div_euclid(cs) {
            for cx in cx0.div_euclid(cs)..=cx1.div_euclid(cs) {
                if let Some(cols) = self.tree_colliders.get(&(cx, cz)) {
                    if vegetation::aabb_collides_trees(min_a, max_a, cols) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Collects tree trunk colliders within `radius_chunks` of `center` (used
    /// by `ambient_fx` to anchor canopy-edge rain drips and drifting leaves).
    pub fn nearby_trees(&self, center: IVec3, radius_chunks: i32) -> Vec<TreeCollider> {
        let mut out = Vec::new();
        for dz in -radius_chunks..=radius_chunks {
            for dx in -radius_chunks..=radius_chunks {
                if let Some(cols) = self.tree_colliders.get(&(center.x + dx, center.z + dz)) {
                    out.extend_from_slice(cols);
                }
            }
        }
        out
    }
}

/// Recomputes the vegetation disk plan around [`StreamingCenter`]: retire
/// columns outside all disks, rebuild columns whose level changed, and
/// rebuild columns whose Lod0 chunk was just player-edited — closest-first,
/// within the per-frame task budget.
fn plan_veg_lod(
    center: Res<StreamingCenter>,
    world: Res<SharedWorld>,
    streams: Res<StreamConfig>,
    lod_cfg: Option<Res<crate::lod_manager::LodConfig>>,
    mut mgr: ResMut<VegLodManager>,
    mut commands: Commands,
    mut settled: Local<Option<(IVec3, VegLodConfig)>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::VegPlan);
    let center = center.0;
    let mut cfg = mgr.config;
    if let Some(lod) = lod_cfg.as_deref() {
        // Never spawn distant forest cards beyond the outer terrain LOD ring.
        cfg.lod2_radius = cfg.lod2_radius.min(lod.lod3_radius.saturating_sub(2));
    }

    // 1. Near/mid (`VegLod0`/`VegLod1`) outside `lod1_radius`: drop entity
    //    (far `VegLod2` is owned by the 4×4 super-chunk ring below).
    let outside: Vec<(i32, i32)> = mgr
        .rendered
        .keys()
        .copied()
        .filter(|&(x, z)| {
            !matches!(
                cfg.level_at(center, IVec3::new(x, 0, z)),
                Some(VegLodLevel::VegLod0 | VegLodLevel::VegLod1)
            )
        })
        .collect();
    for key in outside {
        if let Some(entity) = mgr.entities.remove(&key) {
            commands.entity(entity).despawn();
        }
        mgr.rendered.remove(&key);
        mgr.tree_colliders.remove(&key);
    }

    // 2. Player edits: a loaded Lod0 chunk that just turned `modified` dirties
    //    its column's vegetation (mined surface / buried tuft / chopped trunk).
    let mut edited_cols: HashSet<(i32, i32)> = HashSet::new();
    if let Ok(world) = world.0.try_read() {
        for coord in world.chunk_coords() {
            if !voxel_core::lod::in_lod_disk(center, coord, cfg.lod1_radius) {
                continue;
            }
            if !world.chunk(coord).is_some_and(|c| c.modified) {
                continue;
            }
            if mgr.edited_seen.insert(coord) {
                edited_cols.insert((coord.x, coord.z));
            }
        }
    }

    // 3. Far-forest (`VegLod2`) 4×4 super-chunk ring: rebuild cached queue
    //    only when `(center, cfg)` changes, retire super-chunks with mask == 0,
    //    and spawn up to `FAR_TASK_BUDGET` super-chunk builds per frame.
    let center_or_cfg_changed = mgr.far_plan_key != Some((center, cfg));
    if center_or_cfg_changed {
        let super_mask = |sx: i32, sz: i32| -> u16 {
            let mut m = 0u16;
            for dz in 0..FAR_SUPER_SIZE {
                for dx in 0..FAR_SUPER_SIZE {
                    let col = IVec3::new(sx * FAR_SUPER_SIZE + dx, 0, sz * FAR_SUPER_SIZE + dz);
                    if cfg.level_at(center, col) == Some(VegLodLevel::VegLod2) {
                        m |= 1u16 << (dz * FAR_SUPER_SIZE + dx);
                    }
                }
            }
            m
        };
        let retire_far: Vec<(i32, i32)> = mgr
            .far_rendered
            .keys()
            .copied()
            .filter(|&(sx, sz)| super_mask(sx, sz) == 0)
            .collect();
        for skey in retire_far {
            if let Some(e) = mgr.far_entities.remove(&skey) {
                commands.entity(e).despawn();
            }
            mgr.far_rendered.remove(&skey);
        }

        let r2 = cfg.lod2_radius;
        let sx0 = (center.x - r2).div_euclid(FAR_SUPER_SIZE);
        let sx1 = (center.x + r2).div_euclid(FAR_SUPER_SIZE);
        let sz0 = (center.z - r2).div_euclid(FAR_SUPER_SIZE);
        let sz1 = (center.z + r2).div_euclid(FAR_SUPER_SIZE);
        let mut far_q: Vec<(i32, (i32, i32), u16)> = Vec::new();
        for sz in sz0..=sz1 {
            for sx in sx0..=sx1 {
                let m = super_mask(sx, sz);
                if m == 0 || mgr.far_rendered.get(&(sx, sz)) == Some(&m) {
                    continue;
                }
                let mid = IVec3::new(sx * FAR_SUPER_SIZE + 2, 0, sz * FAR_SUPER_SIZE + 2);
                far_q.push((column_distance_sq(center, mid), (sx, sz), m));
            }
        }
        far_q.sort_by_key(|(d2, _, _)| *d2);
        mgr.far_plan_queue = far_q.into_iter().map(|(_, k, m)| (k, m)).collect();
        mgr.far_plan_key = Some((center, cfg));
    }

    let far_budget = streams
        .quality
        .scaled(FAR_TASK_BUDGET)
        .saturating_sub(mgr.far_inflight.load(Ordering::Relaxed));
    let mut far_queued = 0usize;
    let mut far_deferred = Vec::new();
    while far_queued < far_budget {
        let Some((skey, mask)) = mgr.far_plan_queue.pop_front() else {
            break;
        };
        if mgr.far_rendered.get(&skey) == Some(&mask) {
            continue;
        }
        if mgr.far_pending.contains(&skey) {
            far_deferred.push((skey, mask));
            continue;
        }
        queue_far_veg_build(&mut mgr, skey, mask);
        far_queued += 1;
    }
    for item in far_deferred {
        mgr.far_plan_queue.push_back(item);
    }

    if edited_cols.is_empty() && mgr.is_quiet() && *settled == Some((center, cfg)) {
        return;
    }

    let budget = streams
        .quality
        .scaled(VEG_TASK_BUDGET)
        .saturating_sub(mgr.inflight.load(Ordering::Relaxed));
    if budget == 0 {
        *settled = None;
        return;
    }

    // 4. Queue near/mid (`VegLod0`/`VegLod1`) columns, closest-first.
    let r = cfg.lod1_radius;
    let mut queue: Vec<(i32, (i32, i32), VegLodLevel)> = Vec::new();
    for dz in -r..=r {
        for dx in -r..=r {
            let column = center + IVec3::new(dx, 0, dz);
            let Some(level) = cfg.level_at(center, column) else { continue };
            if level == VegLodLevel::VegLod2 {
                continue;
            }
            let key = (column.x, column.z);
            if mgr.pending.contains(&key) {
                continue;
            }
            let edited = edited_cols.contains(&key);
            if !edited && mgr.rendered.get(&key) == Some(&level) {
                continue;
            }
            queue.push((column_distance_sq(center, column), key, level));
        }
    }
    if queue.is_empty() && mgr.is_quiet() {
        *settled = Some((center, cfg));
        return;
    }
    *settled = None;
    queue.sort_by_key(|(d2, _, _)| *d2);
    for (_, key, level) in queue.into_iter().take(budget) {
        let edited = edited_cols.contains(&key);
        queue_veg_build(&mut mgr, key, level, edited);
    }
}

/// Spawns one background 4×4 super-chunk far-forest build (2D crossed tree
/// billboard cards only — 16× faster than full vegetation sampling, 1 draw
/// call per 128×128 m).
fn queue_far_veg_build(mgr: &mut VegLodManager, skey: (i32, i32), mask: u16) {
    mgr.far_pending.insert(skey);
    mgr.far_inflight.fetch_add(1, Ordering::Relaxed);
    let generator = mgr.generator.clone();
    let inflight = mgr.far_inflight.clone();
    let tx = mgr.far_tx.clone();
    AsyncComputeTaskPool::get()
        .spawn(async move {
            let origin = IVec3::new(
                skey.0 * FAR_SUPER_SIZE * CHUNK_SIZE as i32,
                0,
                skey.1 * FAR_SUPER_SIZE * CHUNK_SIZE as i32,
            );
            let mut all_trees = Vec::new();
            for dz in 0..FAR_SUPER_SIZE {
                for dx in 0..FAR_SUPER_SIZE {
                    if (mask & (1u16 << (dz * FAR_SUPER_SIZE + dx))) == 0 {
                        continue;
                    }
                    let col = IVec3::new(skey.0 * FAR_SUPER_SIZE + dx, 0, skey.1 * FAR_SUPER_SIZE + dz);
                    all_trees.extend(vegetation::sample_chunk_trees_only(&generator, col));
                }
            }
            let veg = vegetation::mesh_far_tree_cards(origin, &all_trees);
            let mesh = (!veg.is_empty()).then(|| to_bevy_veg_mesh(&veg));
            inflight.fetch_sub(1, Ordering::Relaxed);
            let _ = tx.send((skey, mask, mesh));
        })
        .detach();
}

/// Spawns one background placement + stamping task for column `key`.
fn queue_veg_build(mgr: &mut VegLodManager, key: (i32, i32), level: VegLodLevel, edited: bool) {
    mgr.pending.insert(key);
    mgr.inflight.fetch_add(1, Ordering::Relaxed);

    let generator = mgr.generator.clone();
    let archetypes = mgr.archetypes.clone();
    let world = mgr.world.clone();
    let inflight = mgr.inflight.clone();
    let tx = mgr.tx.clone();
    AsyncComputeTaskPool::get()
        .spawn(async move {
            let origin = IVec3::new(
                key.0 * CHUNK_SIZE as i32,
                0,
                key.1 * CHUNK_SIZE as i32,
            );
            let column = IVec3::new(key.0, 0, key.1);
            let cleared = if edited {
                let world = world.read().unwrap();
                compute_cleared(&world, &generator, key)
            } else {
                HashSet::new()
            };
            let instances = vegetation::sample_chunk_vegetation(&generator, column, &cleared);
            let colliders = (level == VegLodLevel::VegLod0).then(|| {
                instances
                    .iter()
                    .filter_map(vegetation::tree_collider)
                    .collect::<Vec<_>>()
            });
            let veg = if level == VegLodLevel::VegLod0 {
                // Pre-sample world light under a brief shared read lock, then
                // release the lock BEFORE running `mesh_chunk_vegetation` so
                // heavy vegetation stamping never blocks writers (which would
                // in turn stall main-thread readers on write-preferring RwLocks).
                let light_cache: HashMap<IVec3, (u8, u8)> = {
                    let mut map = HashMap::with_capacity(instances.len() * 2);
                    let world = world.read().unwrap();
                    let sample = |cell: IVec3| match world.get_light(cell) {
                        Some(l) => (l.skylight(), l.blocklight()),
                        None => (voxel_core::chunk::MAX_LIGHT, 0),
                    };
                    for inst in &instances {
                        if !level.keeps(inst.kind) {
                            continue;
                        }
                        let wx = inst.x.floor() as i32;
                        let wz = inst.z.floor() as i32;
                        let base = IVec3::new(wx, inst.y, wz);
                        map.entry(base).or_insert_with(|| sample(base));
                        if !inst.kind.is_ground_cover() {
                            let tpl = archetypes.template(inst.kind, inst.variant, level);
                            if !tpl.is_empty() {
                                let crown = IVec3::new(wx, inst.y + tpl.height.max(0.001) as i32, wz);
                                map.entry(crown).or_insert_with(|| sample(crown));
                            }
                        }
                    }
                    map
                };
                vegetation::mesh_chunk_vegetation(
                    origin,
                    &instances,
                    level,
                    &archetypes,
                    &|cell| {
                        light_cache
                            .get(&cell)
                            .copied()
                            .unwrap_or((voxel_core::chunk::MAX_LIGHT, 0))
                    },
                )
            } else {
                // Distant vegetation rings sit outside loaded Lod0 chunks;
                // skip locking the world mutex altogether.
                vegetation::mesh_chunk_vegetation(
                    origin,
                    &instances,
                    level,
                    &archetypes,
                    &|_| (voxel_core::chunk::MAX_LIGHT, 0),
                )
            };
            let mesh = (!veg.is_empty()).then(|| to_bevy_veg_mesh(&veg));
            inflight.fetch_sub(1, Ordering::Relaxed);
            let _ = tx.send((key, level, mesh, colliders));
        })
        .detach();
}

/// Derives the `cleared` set for an edited column from the live world: a
/// column whose heightmap surface cell is now air (mined) or covered by a
/// solid cell (built on) suppresses its vegetation. Unloaded columns are
/// treated as intact (edits only happen near the player, inside Lod0).
fn compute_cleared(
    world: &VoxelWorld,
    generator: &TerrainGenerator,
    key: (i32, i32),
) -> HashSet<IVec3> {
    let mut cleared = HashSet::new();
    let origin_x = key.0 * CHUNK_SIZE as i32;
    let origin_z = key.1 * CHUNK_SIZE as i32;
    for lz in 0..CHUNK_SIZE as i32 {
        for lx in 0..CHUNK_SIZE as i32 {
            let wx = origin_x + lx;
            let wz = origin_z + lz;
            let h = generator.surface_height(wx, wz);
            // Unloaded column: assume intact (edits only happen near the
            // player, whose chunks are loaded at Lod0).
            let Some(surface) = world.get_cell(IVec3::new(wx, h, wz)) else {
                continue;
            };
            if surface.is_air() {
                cleared.insert(IVec3::new(wx, h, wz));
                continue;
            }
            if world
                .get_cell(IVec3::new(wx, h + 1, wz))
                .is_some_and(|c| !c.is_air())
            {
                cleared.insert(IVec3::new(wx, h, wz));
            }
        }
    }
    cleared
}

/// Applies finished vegetation meshes (budgeted): one entity per column,
/// `Mesh3d` replaced in place on level changes (the old mesh stays visible
/// until this frame). Completions whose target level changed in flight are
/// discarded; the planner re-queues them next frame.
fn receive_veg_meshes(
    center: Res<StreamingCenter>,
    streams: Res<StreamConfig>,
    assets: Res<VegAssets>,
    mut mgr: ResMut<VegLodManager>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::VegApply);
    let drained: Vec<VegDone> = {
        let rx = mgr.rx.lock().unwrap();
        let mut drained = Vec::new();
        for _ in 0..streams.quality.scaled(VEG_APPLY_BUDGET) {
            let Ok(item) = rx.try_recv() else { break };
            drained.push(item);
        }
        drained
    };
    let center = center.0;
    for (key, level, mesh, colliders) in drained {
        mgr.pending.remove(&key);
        let column = IVec3::new(key.0, 0, key.1);
        if mgr.config.level_at(center, column) != Some(level) {
            continue; // became stale in flight
        }
        if let Some(cols) = colliders {
            if cols.is_empty() {
                mgr.tree_colliders.remove(&key);
            } else {
                mgr.tree_colliders.insert(key, cols);
            }
        } else {
            mgr.tree_colliders.remove(&key);
        }
        // Only the near disk casts into the shadow map; coarse rings are pure
        // receivers (same budget discipline as the terrain rings).
        let shadow_caster = level == VegLodLevel::VegLod0;
        let has_mesh = mesh.is_some();
        match (mesh, mgr.entities.get(&key).copied()) {
            (Some(m), Some(entity)) => {
                let h = meshes.add(m);
                let mut e = commands.entity(entity);
                e.insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
                if shadow_caster {
                    e.remove::<bevy::light::NotShadowCaster>();
                } else {
                    e.insert(bevy::light::NotShadowCaster);
                }
            }
            (Some(m), None) => {
                let h = meshes.add(m);
                let origin = (column * CHUNK_SIZE as i32).as_vec3();
                let mut spawn = commands.spawn((
                    Transform::from_translation(origin),
                    Visibility::default(),
                    Mesh3d(h),
                    MeshMaterial3d(assets.material.clone()),
                ));
                if !shadow_caster {
                    spawn.insert(bevy::light::NotShadowCaster);
                }
                let entity = spawn.id();
                mgr.entities.insert(key, entity);
            }
            (None, Some(entity)) => {
                commands.entity(entity).despawn();
                mgr.entities.remove(&key);
                mgr.rendered.remove(&key);
            }
            (None, None) => {}
        }
        if has_mesh {
            mgr.rendered.insert(key, level);
        }
    }

    // Apply finished 4×4 far-forest billboard super-chunks (budgeted).
    let far_drained: Vec<FarVegDone> = {
        let rx = mgr.far_rx.lock().unwrap();
        let mut out = Vec::new();
        for _ in 0..streams.quality.scaled(FAR_APPLY_BUDGET) {
            let Ok(item) = rx.try_recv() else { break };
            out.push(item);
        }
        out
    };
    for (skey, mask, mesh) in far_drained {
        mgr.far_pending.remove(&skey);
        let has_mesh = mesh.is_some();
        match (mesh, mgr.far_entities.get(&skey).copied()) {
            (Some(m), Some(entity)) => {
                let h = meshes.add(m);
                commands
                    .entity(entity)
                    .insert((Mesh3d(h), MeshMaterial3d(assets.material.clone())));
            }
            (Some(m), None) => {
                let h = meshes.add(m);
                let origin = Vec3::new(
                    (skey.0 * FAR_SUPER_SIZE * CHUNK_SIZE as i32) as f32,
                    0.0,
                    (skey.1 * FAR_SUPER_SIZE * CHUNK_SIZE as i32) as f32,
                );
                let entity = commands
                    .spawn((
                        Transform::from_translation(origin),
                        Visibility::default(),
                        Mesh3d(h),
                        MeshMaterial3d(assets.material.clone()),
                        bevy::light::NotShadowCaster,
                    ))
                    .id();
                mgr.far_entities.insert(skey, entity);
            }
            (None, Some(entity)) => {
                commands.entity(entity).despawn();
                mgr.far_entities.remove(&skey);
            }
            (None, None) => {}
        }
        // Record `mask` even when `mesh` is `None` (e.g. pure ocean super-chunk)
        // so the planner doesn't re-queue empty ocean super-chunks.
        let _ = has_mesh;
        mgr.far_rendered.insert(skey, mask);
    }
}

/// Converts the core's batched vegetation mesh into a Bevy `Mesh`. `COLOR`
/// carries `[sky*ao, block*ao, sway_weight, grass_flag]` (lighting + wind
/// channels, not material color); the custom `VegTint` attribute carries the
/// baked albedo + height-above-base the wind shader needs.
pub fn to_bevy_veg_mesh(vm: &vegetation::VegMesh) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vm.vertices.iter().map(|v| v.position).collect::<Vec<[f32; 3]>>(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vm.vertices.iter().map(|v| v.normal).collect::<Vec<[f32; 3]>>(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vm.vertices.iter().map(|v| v.color).collect::<Vec<[f32; 4]>>(),
    );
    mesh.insert_attribute(
        ATTRIBUTE_VEG_TINT,
        vm.vertices.iter().map(|v| v.tint).collect::<Vec<[f32; 4]>>(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vm.vertices.iter().map(|v| v.uv).collect::<Vec<[f32; 2]>>(),
    );
    mesh.insert_indices(Indices::U32(vm.indices.clone()));
    mesh
}
