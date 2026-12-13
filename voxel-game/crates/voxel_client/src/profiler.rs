//! Lightweight per-feature CPU profiler + deterministic 20-second path
//! performance benchmark (`--perf-test`).
//!
//! When disabled (default), [`scope`] performs a single relaxed atomic load
//! (~0.5 ns) and does not alter Bevy system scheduling or resource borrows.
//! When enabled via `--perf-test` (or `--profile`), every instrumented system
//! accumulates nanoseconds into lock-free per-feature atomics that are flushed
//! once per frame in `Last`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use bevy::prelude::*;

use crate::player::Player;
use crate::world_sync::StreamingCenter;

/// Tracked engine features/subsystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Feature {
    TerrainStream = 0,
    TerrainReceive = 1,
    MeshQueue = 2,
    MeshApply = 3,
    LodPlan = 4,
    LodApply = 5,
    LodUnload = 6,
    LodFog = 7,
    VegPlan = 8,
    VegApply = 9,
    Player = 10,
    Atmosphere = 11,
    Sky = 12,
    Water = 13,
    Weather = 14,
    AmbientFx = 15,
    Lighting = 16,
    Hud = 17,
    WorldLockWait = 18,
}

impl Feature {
    pub const COUNT: usize = 19;

    pub const ALL: [Feature; Self::COUNT] = [
        Self::TerrainStream,
        Self::TerrainReceive,
        Self::MeshQueue,
        Self::MeshApply,
        Self::LodPlan,
        Self::LodApply,
        Self::LodUnload,
        Self::LodFog,
        Self::VegPlan,
        Self::VegApply,
        Self::Player,
        Self::Atmosphere,
        Self::Sky,
        Self::Water,
        Self::Weather,
        Self::AmbientFx,
        Self::Lighting,
        Self::Hud,
        Self::WorldLockWait,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::TerrainStream => "terrain_stream",
            Self::TerrainReceive => "terrain_receive",
            Self::MeshQueue => "mesh_queue",
            Self::MeshApply => "mesh_apply",
            Self::LodPlan => "lod_plan",
            Self::LodApply => "lod_apply",
            Self::LodUnload => "lod_unload",
            Self::LodFog => "lod_fog",
            Self::VegPlan => "veg_plan",
            Self::VegApply => "veg_apply",
            Self::Player => "player",
            Self::Atmosphere => "atmosphere",
            Self::Sky => "sky",
            Self::Water => "water",
            Self::Weather => "weather",
            Self::AmbientFx => "ambient_fx",
            Self::Lighting => "lighting",
            Self::Hud => "hud",
            Self::WorldLockWait => "world_lock_wait",
        }
    }
}

static ENABLED: AtomicBool = AtomicBool::new(false);

// Zero-initialized array of per-feature nanosecond accumulators for the active frame.
static FRAME_NS: [AtomicU64; Feature::COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Enables lock-free per-feature timing collection.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

/// Returns true if profiling is active.
#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// RAII timer guard that adds its elapsed nanoseconds to `feature` on drop.
pub struct ScopeGuard {
    feature: Feature,
    start: Option<Instant>,
}

/// Starts a per-feature timing scope (no-op when profiling is disabled).
#[inline]
pub fn scope(feature: Feature) -> ScopeGuard {
    let start = if ENABLED.load(Ordering::Relaxed) {
        Some(Instant::now())
    } else {
        None
    };
    ScopeGuard { feature, start }
}

impl Drop for ScopeGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let ns = start.elapsed().as_nanos() as u64;
            FRAME_NS[self.feature as usize].fetch_add(ns, Ordering::Relaxed);
        }
    }
}

/// Records an explicit duration (in nanoseconds) for `feature`.
#[inline]
pub fn record_ns(feature: Feature, ns: u64) {
    if ENABLED.load(Ordering::Relaxed) {
        FRAME_NS[feature as usize].fetch_add(ns, Ordering::Relaxed);
    }
}

/// Drains and resets all per-feature accumulators for the completed frame.
fn take_frame_ms() -> [f64; Feature::COUNT] {
    let mut out = [0.0f64; Feature::COUNT];
    for (i, slot) in FRAME_NS.iter().enumerate() {
        let ns = slot.swap(0, Ordering::Relaxed);
        out[i] = ns as f64 / 1_000_000.0;
    }
    out
}

// -- 20-second deterministic path benchmark ------------------------------------

/// Warmup duration (seconds) before starting the 20s path measurement so
/// one-time Vulkan pipeline compilation and initial spawn don't skew traversal.
const WARMUP_SECS: f32 = 3.0;

/// Duration of the pre-determined player path in seconds.
const PATH_DURATION_SECS: f32 = 20.0;

#[derive(Clone)]
struct FrameSample {
    t_secs: f32,
    frame_ms: f64,
    feature_ms: [f64; Feature::COUNT],
    chunk: IVec3,
}

#[derive(Resource)]
struct PerfTestState {
    started_at: Option<Instant>,
    path_start_at: Option<Instant>,
    last_frame_at: Option<Instant>,
    samples: Vec<FrameSample>,
    finished: bool,
    base_y: f32,
}

impl Default for PerfTestState {
    fn default() -> Self {
        Self {
            started_at: None,
            path_start_at: None,
            last_frame_at: None,
            samples: Vec::with_capacity(3000),
            finished: false,
            base_y: 88.0,
        }
    }
}

/// Installs the `--perf-test` 20-second deterministic path benchmark on top of
/// an interactive app.
pub fn build_perf_test(app: &mut App, sea_level: f32) {
    enable();
    app.insert_resource(PerfTestState {
        base_y: (sea_level + 38.0).max(82.0),
        ..default()
    })
    .add_systems(Update, drive_perf_path.before(crate::player::apply_movement))
    .add_systems(Last, collect_perf_frame);
}

/// Moves the player along a deterministic 20-second scenic flight path:
/// starts near `(0, base_y, 0)`, sweeps ~640 blocks across varied terrain
/// (hills, lakes, forests, chunk & LOD ring boundaries) with gentle turns and
/// camera pitch/yaw sweeps, exercising streaming, LOD transitions, vegetation,
/// water reflections, shadows, and weather.
fn drive_perf_path(
    mut state: ResMut<PerfTestState>,
    mut players: Query<(&mut Transform, &mut Player)>,
    mut commands: Commands,
) {
    if state.finished {
        return;
    }
    let now = Instant::now();
    let started = *state.started_at.get_or_insert(now);
    let wall = started.elapsed().as_secs_f32();

    let Ok((mut transform, mut player)) = players.single_mut() else {
        return;
    };
    player.flying = true;
    player.velocity = Vec3::ZERO;

    if wall < WARMUP_SECS {
        // Hold at the starting overlook during warmup while pipelines compile.
        transform.translation = Vec3::new(0.0, state.base_y, 0.0);
        player.yaw = -0.45;
        player.pitch = -0.22;
        return;
    }

    let path_start = *state.path_start_at.get_or_insert(now);
    let t = path_start.elapsed().as_secs_f32();

    if t >= PATH_DURATION_SECS {
        state.finished = true;
        print_report(&state);
        commands.write_message(AppExit::Success);
        return;
    }

    // Smooth curved flight path (~32 blocks/sec = ~640 blocks over 20s = ~20 chunks).
    let frac = t / PATH_DURATION_SECS;
    let x = t * 28.0 + (frac * std::f32::consts::TAU).sin() * 48.0;
    let z = t * 18.0 + (frac * std::f32::consts::TAU * 1.5).cos() * 64.0 - 64.0;
    let y = state.base_y + (frac * std::f32::consts::TAU * 2.0).sin() * 14.0;

    // Velocity tangent for natural forward-looking yaw + gentle look-around.
    let vx = 28.0
        + (frac * std::f32::consts::TAU).cos() * 48.0 * (std::f32::consts::TAU / PATH_DURATION_SECS);
    let vz = 18.0
        - (frac * std::f32::consts::TAU * 1.5).sin()
            * 64.0
            * (std::f32::consts::TAU * 1.5 / PATH_DURATION_SECS);
    let heading = (-vx).atan2(-vz);
    let look_sweep = (t * 0.45).sin() * 0.25;

    transform.translation = Vec3::new(x, y, z);
    player.yaw = heading + look_sweep;
    player.pitch = -0.20 + (t * 0.35).sin() * 0.12;
}

/// Flushes per-feature nanosecond counters once per frame in `Last` and records
/// frame samples during the 20-second path window.
fn collect_perf_frame(
    mut state: ResMut<PerfTestState>,
    center: Option<Res<StreamingCenter>>,
) {
    let feature_ms = take_frame_ms();
    if state.finished {
        return;
    }
    let now = Instant::now();
    let prev = state.last_frame_at.replace(now);
    let Some(path_start) = state.path_start_at else {
        return; // still in warmup
    };
    let Some(prev) = prev else {
        return;
    };
    let frame_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
    let t_secs = path_start.elapsed().as_secs_f32();
    let chunk = center.map(|c| c.0).unwrap_or(IVec3::ZERO);

    state.samples.push(FrameSample {
        t_secs,
        frame_ms,
        feature_ms,
        chunk,
    });
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_report(state: &PerfTestState) {
    let n = state.samples.len();
    if n == 0 {
        println!("PERF_REPORT: no samples recorded");
        return;
    }

    let mut frames: Vec<f64> = state.samples.iter().map(|s| s.frame_ms).collect();
    frames.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let total_ms: f64 = frames.iter().sum();
    let avg_ms = total_ms / n as f64;
    let avg_fps = 1000.0 / avg_ms.max(1e-6);
    let p50 = percentile(&frames, 0.50);
    let p95 = percentile(&frames, 0.95);
    let p99 = percentile(&frames, 0.99);
    let max_ms = *frames.last().unwrap_or(&0.0);

    let gt_16 = frames.iter().filter(|&&m| m > 16.67).count();
    let gt_25 = frames.iter().filter(|&&m| m > 25.0).count();
    let gt_50 = frames.iter().filter(|&&m| m > 50.0).count();
    let gt_100 = frames.iter().filter(|&&m| m > 100.0).count();

    println!("\n==================== 20s PATH PERF REPORT ====================");
    println!(
        "Frames: {n} | Avg: {avg_ms:.2} ms ({avg_fps:.1} FPS) | p50: {p50:.2} ms | p95: {p95:.2} ms | p99: {p99:.2} ms | Max: {max_ms:.2} ms"
    );
    println!(
        "Spikes: >16.7ms: {gt_16} ({:.1}%) | >25ms: {gt_25} ({:.1}%) | >50ms: {gt_50} ({:.1}%) | >100ms: {gt_100}",
        100.0 * gt_16 as f64 / n as f64,
        100.0 * gt_25 as f64 / n as f64,
        100.0 * gt_50 as f64 / n as f64,
    );

    println!("\n--- Per-Feature CPU Breakdown (ms/frame) ---");
    println!(
        "{:<18} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Feature", "Avg", "p50", "p95", "p99", "Max"
    );

    // Exclude WorldLockWait from the sum of exclusive feature times because
    // lock wait is nested inside the calling feature's scope.
    let mut rows: Vec<(&'static str, f64, f64, f64, f64, f64)> = Vec::new();
    for f in Feature::ALL {
        let mut vals: Vec<f64> = state
            .samples
            .iter()
            .map(|s| s.feature_ms[f as usize])
            .collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = vals.iter().sum::<f64>() / n as f64;
        rows.push((
            f.name(),
            avg,
            percentile(&vals, 0.50),
            percentile(&vals, 0.95),
            percentile(&vals, 0.99),
            *vals.last().unwrap_or(&0.0),
        ));
    }
    // Also compute "other_ecs_and_gpu" = frame_ms - sum(non-nested features).
    let mut other_vals: Vec<f64> = state
        .samples
        .iter()
        .map(|s| {
            let measured: f64 = Feature::ALL
                .iter()
                .filter(|&&f| f != Feature::WorldLockWait)
                .map(|&f| s.feature_ms[f as usize])
                .sum();
            (s.frame_ms - measured).max(0.0)
        })
        .collect();
    other_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let other_avg = other_vals.iter().sum::<f64>() / n as f64;
    rows.push((
        "other_ecs+gpu",
        other_avg,
        percentile(&other_vals, 0.50),
        percentile(&other_vals, 0.95),
        percentile(&other_vals, 0.99),
        *other_vals.last().unwrap_or(&0.0),
    ));

    rows.sort_by(|a, b| b.5.partial_cmp(&a.5).unwrap());
    for (name, avg, p50, p95, p99, max) in rows {
        println!("{name:<18} {avg:>8.3} {p50:>8.3} {p95:>8.3} {p99:>8.3} {max:>8.3}");
    }

    println!("\n--- Top 15 Frame Spikes ---");
    let mut indexed: Vec<(usize, &FrameSample)> = state.samples.iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.frame_ms.partial_cmp(&a.1.frame_ms).unwrap());
    for (frame_idx, s) in indexed.into_iter().take(15) {
        let mut contribs: Vec<(&'static str, f64)> = Feature::ALL
            .iter()
            .filter(|&&f| f != Feature::WorldLockWait)
            .map(|&f| (f.name(), s.feature_ms[f as usize]))
            .collect();
        let measured: f64 = contribs.iter().map(|(_, v)| *v).sum();
        let other = (s.frame_ms - measured).max(0.0);
        contribs.push(("other_ecs+gpu", other));
        contribs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let lock_w = s.feature_ms[Feature::WorldLockWait as usize];
        println!(
            "frame {:>4} @ {:>5.2}s chunk=({:>3},{:>3}) total={:>6.2}ms | lock_wait={:>5.2}ms | top: {}={:.2}ms, {}={:.2}ms, {}={:.2}ms",
            frame_idx,
            s.t_secs,
            s.chunk.x,
            s.chunk.z,
            s.frame_ms,
            lock_w,
            contribs[0].0,
            contribs[0].1,
            contribs[1].0,
            contribs[1].1,
            contribs[2].0,
            contribs[2].1,
        );
    }
    println!("==============================================================\n");
}
