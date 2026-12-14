//! Dynamic weather: state machine, voxel-column rain occlusion, and GPU precipitation.
//!
//! [`WeatherState`] is the single source of truth for the current weather mix.
//! [`advance`] interpolates the live parameters toward the target
//! [`WeatherProfile`] (smooth, no pop-in), tracks `wetness` (wets fast, dries
//! slow), and fires lightning flashes during storms. Every frame the live
//! values are written into `atmosphere::WeatherAtmosphereModifiers` (clouds,
//! sun dimming, fog density, lightning sky flash), the block material's
//! `params0.z` wetness hook, and the water material's `params0.w` rain-ripple
//! hook — consumers never read `WeatherState` directly except through those.
//!
//! Precipitation is 100% GPU-driven (interactive mode only, `build_visuals`):
//! * **Rain streaks** (`assets/shaders/rain.wesl`): one static mesh of
//!   camera-anchored streak quads wrapped modulo a 48×32×48 box around the
//!   camera in the vertex shader — zero per-particle CPU work.
//! * **Ground splashes** (`assets/shaders/splash.wesl`): pooled horizontal
//!   quads snapped to the topmost surface, animating expanding rings.
//! * **Roof occlusion**: a 64×64 `R32Float` heightmap around the camera stores
//!   the highest opaque cell `Y` per column (exact, from the loaded Lod0
//!   chunks). Both shaders `textureLoad` it in the vertex stage and collapse
//!   any particle below the surface — rain never falls through roofs, caves,
//!   or cliff overhangs. The map is rebuilt only when the camera crosses a
//!   cell boundary or a chunk is dirty (player edits / streaming).

use bevy::{
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, SpecializedMeshPipelineError,
        TextureDimension, TextureFormat,
    },
};
use voxel_core::types::CHUNK_SIZE;
use voxel_core::world::VoxelWorld;

use crate::atmosphere::{AtmosphereState, WeatherAtmosphereModifiers};
use crate::material::VoxelLightMaterial;
use crate::world_sync::{BlockAssets, SharedWorld};

// -- Kinds & profiles ---------------------------------------------------------

/// The four weather regimes the state machine cycles between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherKind {
    Clear,
    Overcast,
    Rain,
    Storm,
}

impl WeatherKind {
    pub const ALL: [WeatherKind; 4] = [
        WeatherKind::Clear,
        WeatherKind::Overcast,
        WeatherKind::Rain,
        WeatherKind::Storm,
    ];

    /// The next kind in the debug-cycle order (`F6`).
    pub fn next(self) -> Self {
        match self {
            Self::Clear => Self::Overcast,
            Self::Overcast => Self::Rain,
            Self::Rain => Self::Storm,
            Self::Storm => Self::Clear,
        }
    }

    /// Parse the `--weather clear|overcast|rain|storm` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "clear" => Some(Self::Clear),
            "overcast" => Some(Self::Overcast),
            "rain" => Some(Self::Rain),
            "storm" => Some(Self::Storm),
            _ => None,
        }
    }

    /// Lowercase display name (HUD + docs).
    pub fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Overcast => "overcast",
            Self::Rain => "rain",
            Self::Storm => "storm",
        }
    }
}

/// Data-driven parameter set for one [`WeatherKind`]. `cloud_coverage` is a
/// *multiplier* on `atmosphere::BASE_CLOUD_COVERAGE`; `Clear` is the neutral
/// identity so the smoke-test baselines (which always run Clear) stay
/// pixel-identical to a weatherless build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherProfile {
    /// Precipitation density 0..1 (also drives splashes + wetness).
    pub rain_intensity: f32,
    pub cloud_coverage: f32,
    pub cloud_darkness: f32,
    /// >1 pulls the fog/cloud fade in closer (misty storm horizon).
    pub fog_density_mult: f32,
    /// Sun/moon light multiplier (storms mute the sun).
    pub sun_dimming: f32,
    /// 0..1 wind strength (rain slant, future vegetation sway).
    pub wind_strength: f32,
    /// Expected lightning strikes per second (0 = never).
    pub lightning_rate: f32,
}

/// Profile table indexed by `WeatherKind as usize` order of `ALL`.
const PROFILES: [WeatherProfile; 4] = [
    // Clear: neutral identity (matches a weatherless build exactly).
    WeatherProfile {
        rain_intensity: 0.0,
        cloud_coverage: 1.0,
        cloud_darkness: 0.0,
        fog_density_mult: 1.0,
        sun_dimming: 1.0,
        wind_strength: 0.15,
        lightning_rate: 0.0,
    },
    // Overcast: grey sky, drifting clouds, no rain yet.
    WeatherProfile {
        rain_intensity: 0.0,
        cloud_coverage: 1.7,
        cloud_darkness: 0.25,
        fog_density_mult: 1.15,
        sun_dimming: 0.72,
        wind_strength: 0.35,
        lightning_rate: 0.0,
    },
    // Rain: steady downpour, wet ground, misty horizon.
    WeatherProfile {
        rain_intensity: 0.7,
        cloud_coverage: 1.9,
        cloud_darkness: 0.45,
        fog_density_mult: 1.5,
        sun_dimming: 0.55,
        wind_strength: 0.6,
        lightning_rate: 0.0,
    },
    // Storm: torrential rain, near-total cloud, dim sun, lightning.
    WeatherProfile {
        rain_intensity: 1.0,
        cloud_coverage: 2.2,
        cloud_darkness: 0.65,
        fog_density_mult: 2.2,
        sun_dimming: 0.35,
        wind_strength: 1.0,
        lightning_rate: 0.09,
    },
];

fn profile_of(kind: WeatherKind) -> WeatherProfile {
    PROFILES[WeatherKind::ALL.iter().position(|k| *k == kind).unwrap()]
}

// -- State --------------------------------------------------------------------

/// Live weather state. The `advance` system owns every field; everything else
/// is a read-only consumer (atmosphere modifiers, material syncs, shaders).
#[derive(Resource, Clone, Debug)]
pub struct WeatherState {
    /// The kind the live values currently describe once settled.
    pub current: WeatherKind,
    /// The kind the values are interpolating toward.
    pub target: WeatherKind,
    /// Auto-cycle regimes on a random dwell timer (interactive default; the
    /// smoke gates keep this `false` so screenshots stay deterministic).
    pub auto_cycle: bool,
    /// Seconds for a full transition between profiles.
    pub transition_secs: f32,

    // -- Live interpolated values (shaders + modifiers read these) --
    pub rain_intensity: f32,
    pub cloud_coverage: f32,
    pub cloud_darkness: f32,
    pub fog_density_mult: f32,
    pub sun_dimming: f32,
    pub wind_strength: f32,
    /// 0..1 surface wetness: rises at `+0.08/s * rain_intensity`, decays at
    /// `-0.025/s` when dry (so ground stays damp long after the rain stops).
    pub wetness: f32,
    /// 0..1 rain puddle fill: builds while raining and shrinks linearly to 0
    /// over 20 seconds once rain stops.
    pub puddle_level: f32,
    /// Unit XZ wind direction (slowly drifting).
    pub wind_dir: Vec2,
    /// Decaying lightning spike 0..1 (multi-flicker envelope, see `advance`).
    pub lightning_flash: f32,

    // -- Internal machine state --
    from: WeatherProfile,
    to: WeatherProfile,
    /// Transition progress 0..=1 (`from` -> `to`).
    t: f32,
    /// Seconds until the auto-cycle picks a new target.
    cycle_timer: f32,
    /// Deterministic xorshift RNG (auto-cycle picks, wind drift, strikes).
    rng: u32,
    wind_angle: f32,
    /// Seconds since the current lightning strike began (`>0.4` = no strike).
    lightning_age: f32,
    /// Seconds until the next strike fires (storm only).
    next_strike: f32,
}

impl Default for WeatherState {
    fn default() -> Self {
        let p = profile_of(WeatherKind::Clear);
        Self {
            current: WeatherKind::Clear,
            target: WeatherKind::Clear,
            auto_cycle: false,
            transition_secs: 12.0,
            rain_intensity: p.rain_intensity,
            cloud_coverage: p.cloud_coverage,
            cloud_darkness: p.cloud_darkness,
            fog_density_mult: p.fog_density_mult,
            sun_dimming: p.sun_dimming,
            wind_strength: p.wind_strength,
            wetness: 0.0,
            puddle_level: 0.0,
            wind_dir: Vec2::new(1.0, 0.35).normalize(),
            lightning_flash: 0.0,
            from: p,
            to: p,
            t: 1.0,
            cycle_timer: 45.0,
            rng: 0x5EED_1234,
            wind_angle: 0.33,
            lightning_age: 10.0,
            next_strike: f32::INFINITY,
        }
    }
}

impl WeatherState {
    /// Smoothly retarget to `kind` over `transition_secs`.
    pub fn set_target(&mut self, kind: WeatherKind) {
        if kind == self.target && self.t >= 1.0 {
            return;
        }
        self.from = self.live_profile();
        self.to = profile_of(kind);
        self.t = 0.0;
        self.target = kind;
        if self.to.lightning_rate > 0.0 {
            self.next_strike = self.exp_rand(1.0 / self.to.lightning_rate);
        } else {
            self.next_strike = f32::INFINITY;
        }
    }

    /// Jump to `kind` immediately (CLI override: no transition, deterministic
    /// for `VOXEL_SHOT` verification shots).
    pub fn snap_to(&mut self, kind: WeatherKind) {
        let p = profile_of(kind);
        self.current = kind;
        self.target = kind;
        self.from = p;
        self.to = p;
        self.t = 1.0;
        self.apply_profile(&p);
        // Keep puddle_level in sync for instant snaps (e.g. CLI --weather rain),
        // while leaving smooth Clear transitions to shrink over 20 seconds.
        if p.rain_intensity > 0.0 {
            self.wetness = self.wetness.max(p.rain_intensity);
            self.puddle_level = self.puddle_level.max(p.rain_intensity);
        }
        self.next_strike = f32::INFINITY;
    }

    fn live_profile(&self) -> WeatherProfile {
        WeatherProfile {
            rain_intensity: self.rain_intensity,
            cloud_coverage: self.cloud_coverage,
            cloud_darkness: self.cloud_darkness,
            fog_density_mult: self.fog_density_mult,
            sun_dimming: self.sun_dimming,
            wind_strength: self.wind_strength,
            lightning_rate: self.to.lightning_rate,
        }
    }

    fn apply_profile(&mut self, p: &WeatherProfile) {
        self.rain_intensity = p.rain_intensity;
        self.cloud_coverage = p.cloud_coverage;
        self.cloud_darkness = p.cloud_darkness;
        self.fog_density_mult = p.fog_density_mult;
        self.sun_dimming = p.sun_dimming;
        self.wind_strength = p.wind_strength;
    }

    /// xorshift32 — deterministic so unit tests and replays match.
    fn rand(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Exponential random with mean `mean` (Poisson inter-arrival times).
    fn exp_rand(&mut self, mean: f32) -> f32 {
        let u = 1.0 - self.rand();
        -mean * if u > 1e-6 { u.ln() } else { 14.0 }
    }
}

/// Advance the weather machine by `dt` seconds (pure — unit-testable).
///
/// Interpolates every profile parameter with a smoothstep over
/// `transition_secs`, updates wetness (fast wet / slow dry), drifts the wind,
/// runs the auto-cycle timer, and shapes the lightning flash envelope.
pub fn advance(state: &mut WeatherState, dt: f32) {
    if dt <= 0.0 {
        return;
    }
    // -- profile interpolation --
    if state.t < 1.0 {
        state.t = (state.t + dt / state.transition_secs.max(0.001)).min(1.0);
        let e = smoothstep(0.0, 1.0, state.t);
        let (a, b) = (state.from, state.to);
        let lerp = |x: f32, y: f32| x + (y - x) * e;
        state.rain_intensity = lerp(a.rain_intensity, b.rain_intensity);
        state.cloud_coverage = lerp(a.cloud_coverage, b.cloud_coverage);
        state.cloud_darkness = lerp(a.cloud_darkness, b.cloud_darkness);
        state.fog_density_mult = lerp(a.fog_density_mult, b.fog_density_mult);
        state.sun_dimming = lerp(a.sun_dimming, b.sun_dimming);
        state.wind_strength = lerp(a.wind_strength, b.wind_strength);
        if state.t >= 1.0 {
            state.current = state.target;
        }
    }

    // -- wetness: rises with rain, dries slowly --
    if state.rain_intensity > 0.0 {
        state.wetness = (state.wetness + 0.08 * state.rain_intensity * dt).min(1.0);
    } else {
        state.wetness = (state.wetness - 0.025 * dt).max(0.0);
    }

    // -- rain puddles: form during rain, shrink to 0 over 20 seconds once dry --
    const PUDDLE_SHRINK_SECS: f32 = 20.0;
    if state.rain_intensity > 0.05 {
        state.puddle_level =
            (state.puddle_level + 0.08 * state.rain_intensity * dt).min(1.0);
    } else {
        state.puddle_level = (state.puddle_level - dt / PUDDLE_SHRINK_SECS).max(0.0);
    }

    // -- wind: direction wanders slowly, strength follows the profile --
    state.wind_angle += (state.rand() - 0.5) * dt * 0.35;
    state.wind_dir = Vec2::from_angle(state.wind_angle);

    // -- auto-cycle --
    if state.auto_cycle {
        state.cycle_timer -= dt;
        if state.cycle_timer <= 0.0 {
            let r = state.rand();
            let kind = if r < 0.40 {
                WeatherKind::Clear
            } else if r < 0.65 {
                WeatherKind::Overcast
            } else if r < 0.85 {
                WeatherKind::Rain
            } else {
                WeatherKind::Storm
            };
            state.set_target(kind);
            state.cycle_timer = 35.0 + state.rand() * 55.0;
        }
    }

    // -- lightning --
    let rate = if state.t >= 1.0 {
        state.to.lightning_rate
    } else {
        state.to.lightning_rate * smoothstep(0.0, 1.0, state.t)
    };
    if rate > 0.0 {
        if state.next_strike == f32::INFINITY {
            state.next_strike = state.exp_rand(1.0 / rate);
        }
        state.next_strike -= dt;
        if state.next_strike <= 0.0 {
            state.lightning_age = 0.0;
            state.next_strike = state.exp_rand(1.0 / rate);
        }
    } else {
        state.next_strike = f32::INFINITY;
    }
    if state.lightning_age < 0.4 {
        state.lightning_age += dt;
        if state.lightning_age >= 0.4 {
            state.lightning_flash = 0.0;
        } else {
            // Sharp rise, multi-flicker exponential decay over ~0.35 s.
            let rise = (state.lightning_age * 30.0).min(1.0);
            let decay = (-state.lightning_age * 8.0).exp();
            let flick = 0.7 + 0.3 * (state.lightning_age * 40.0).sin();
            state.lightning_flash = (rise * decay * flick * 1.3).clamp(0.0, 1.0);
        }
    } else {
        state.lightning_flash = 0.0;
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// -- Voxel-column occlusion map -------------------------------------------------

/// Edge length (cells) of the rain-occlusion heightmap around the camera.
pub const OCCLUSION_SIZE: i32 = 64;

/// Highest opaque or fluid surface `Y` for every `(x, z)` column in the window
/// `[origin.x, origin.x + size) × [origin.y, origin.y + size)` (row-major,
/// `v * size + u`). Scans the loaded chunks top-down per chunk with linear
/// (cache-friendly) cell order, resolving each column at its first opaque cell
/// (top `y + 1`) or fluid cell (recessed meniscus `y + 1 - WATER_TOP_RECESS`);
/// columns with nothing loaded above the floor report `min_y`.
///
/// Exact by construction (this *is* the same top-surface the skylight column
/// rule encodes), and cheap: only the ≤ 3×3 chunk columns and ≤ 8 vertical
/// chunks overlapping the window are touched, and chunks below the resolved
/// surface are skipped entirely.
#[cfg_attr(not(test), allow(dead_code))]
pub fn compute_occlusion_heights(world: &VoxelWorld, origin: IVec2, size: i32) -> Vec<f32> {
    compute_occlusion_heights_with_terrain(world, None, origin, size)
}

/// Computes the rain occlusion heightmap from the GPU terrain heightmap (if
/// present) overlaid with any sparse player-placed voxel roofs in `world`.
pub fn compute_occlusion_heights_with_terrain(
    world: &VoxelWorld,
    terrain: Option<&voxel_core::heightmap::TerrainHeightmap>,
    origin: IVec2,
    size: i32,
) -> Vec<f32> {
    let mut heights = vec![world.min_y as f32; (size * size) as usize];
    if let Some(hm) = terrain {
        let sea_y = hm.sea_level + 1.0 - voxel_core::mesher::WATER_TOP_RECESS;
        for v in 0..size {
            let wz = (origin.y + v) as f32 + 0.5;
            let row = (v * size) as usize;
            for u in 0..size {
                let wx = (origin.x + u) as f32 + 0.5;
                heights[row + u as usize] = hm.height_at(wx, wz).max(sea_y);
            }
        }
    }
    let mut resolved = vec![false; (size * size) as usize];
    let cs = CHUNK_SIZE as i32;
    let cx0 = origin.x.div_euclid(cs);
    let cx1 = (origin.x + size - 1).div_euclid(cs);
    let cz0 = origin.y.div_euclid(cs);
    let cz1 = (origin.y + size - 1).div_euclid(cs);
    let cy_top = (world.max_y - 1).div_euclid(cs);
    let cy_bot = world.min_y.div_euclid(cs);
    let mut unresolved = size * size;
    'chunks: for cz in cz0..=cz1 {
        for cx in cx0..=cx1 {
            for cy in (cy_bot..=cy_top).rev() {
                let Some(chunk) = world.chunk(IVec3::new(cx, cy, cz)) else {
                    continue;
                };
                let bx = cx * cs - origin.x;
                let bz = cz * cs - origin.y;
                let u0 = bx.max(0);
                let u1 = (bx + cs).min(size);
                let v0 = bz.max(0);
                let v1 = (bz + cs).min(size);
                if u0 >= u1 || v0 >= v1 {
                    continue;
                }
                for ly in (0..cs).rev() {
                    for v in v0..v1 {
                        let row = (v * size) as usize;
                        for u in u0..u1 {
                            let idx = row + u as usize;
                            if resolved[idx] {
                                continue;
                            }
                            let lx = u - bx;
                            let cell = chunk.get(IVec3::new(lx, ly, v - bz));
                            if voxel_core::blocks::is_opaque(cell.block_id) {
                                resolved[idx] = true;
                                heights[idx] = heights[idx].max((cy * cs + ly + 1) as f32);
                                unresolved -= 1;
                            } else if voxel_core::blocks::is_fluid(cell.block_id) {
                                resolved[idx] = true;
                                heights[idx] = heights[idx].max(
                                    (cy * cs + ly + 1) as f32 - voxel_core::mesher::WATER_TOP_RECESS,
                                );
                                unresolved -= 1;
                            }
                        }
                    }
                    if unresolved == 0 {
                        break 'chunks;
                    }
                }
            }
        }
    }
    heights
}

/// `true` when any chunk overlapping the occlusion window is dirty (player
/// edited a block, or streaming just inserted chunks) — the trigger to
/// rebuild the heightmap besides camera-cell changes.
fn window_chunks_dirty(world: &VoxelWorld, origin: IVec2, size: i32) -> bool {
    let cs = CHUNK_SIZE as i32;
    for cz in origin.y.div_euclid(cs)..=(origin.y + size - 1).div_euclid(cs) {
        for cx in origin.x.div_euclid(cs)..=(origin.x + size - 1).div_euclid(cs) {
            for cy in world.min_y.div_euclid(cs)..=(world.max_y - 1).div_euclid(cs) {
                if world.chunk(IVec3::new(cx, cy, cz)).is_some_and(|c| c.dirty) {
                    return true;
                }
            }
        }
    }
    false
}

// -- Quality presets (settings-screen seam) -------------------------------------

/// Precipitation quality presets — the settings-screen seam. Counts ship as
/// *data* into the static meshes (a level switch rebuilds the two meshes once,
/// no recompile); Medium reproduces the shipped look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherQuality {
    /// 2,500 streaks, 700 splashes.
    Low,
    /// 6,000 streaks, 1,750 splashes (shipped default).
    Medium,
    /// 8,000 streaks, 3,500 splashes.
    High,
}

impl WeatherQuality {
    /// Rain streak quads in the camera box.
    pub fn streaks(self) -> usize {
        match self {
            Self::Low => 2_500,
            Self::Medium => 6_000,
            Self::High => 8_000,
        }
    }

    /// Ground splash quads around the camera.
    pub fn splashes(self) -> usize {
        match self {
            Self::Low => 700,
            Self::Medium => 1_750,
            Self::High => 3_500,
        }
    }

    /// Parse the `--weather-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Holds the precipitation quality; written by the CLI now, settings later.
#[derive(Resource, Clone, Debug)]
pub struct WeatherConfig {
    pub quality: WeatherQuality,
    /// World Y where rain morphs into drifting snowflakes (terrain snow line).
    pub snow_line_y: f32,
    /// Sea plane in world Y (`TerrainConfig::sea_level`; 0 = no water surface).
    /// Water is not opaque, so the roof-height map stops at the seabed — the
    /// splash shader lifts surfaces up to this plane so rings ride the water.
    pub sea_level: f32,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self { quality: WeatherQuality::Medium, snow_line_y: 176.0, sea_level: 0.0 }
    }
}

// -- Materials ------------------------------------------------------------------

/// Rain streak uniforms (all at binding 0; WGSL struct order must match).
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct RainMaterial {
    /// xyz = camera world position, w = elapsed seconds (fall phase).
    #[uniform(0)]
    pub cam_wind: Vec4,
    /// xy = wind velocity (world XZ), z = fall speed, w = rain intensity 0..1.
    #[uniform(0)]
    pub wind_fall: Vec4,
    /// xyz = streak box min corner (world), w = streak length (world units).
    #[uniform(0)]
    pub box_min: Vec4,
    /// xyz = streak box size, w = snow blend 0..1 (camera altitude).
    #[uniform(0)]
    pub box_size: Vec4,
    /// xy = occlusion map origin (cell coords), z = map edge (64), w unused.
    #[uniform(0)]
    pub occ_origin: Vec4,
    /// xyz = camera right axis (world, horizontal), w unused.
    #[uniform(0)]
    pub cam_right: Vec4,
    /// Streak color (fog/sun mix + lightning flash, HDR).
    #[uniform(0)]
    pub tint: LinearRgba,
    /// 64×64 `R32Float` roof-height map around the camera (`textureLoad`ed in
    /// the vertex shader — `R32Float` is non-filterable, so no sampler).
    #[texture(1)]
    pub occlusion: Handle<Image>,
}

impl Material for RainMaterial {
    fn vertex_shader() -> bevy::shader::ShaderRef {
        "shaders/rain.wesl".into()
    }
    fn fragment_shader() -> bevy::shader::ShaderRef {
        "shaders/rain.wesl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // POSITION carries the per-particle seed, UV_0 the quad corner.
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        // Streaks are billboards stretched along the velocity vector — visible
        // from either side, and never write depth.
        descriptor.primitive.cull_mode = None;
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = Some(false);
        }
        Ok(())
    }
}

/// Ground splash uniforms.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct SplashMaterial {
    /// xyz = camera world position, w = elapsed seconds (ring phase).
    #[uniform(0)]
    pub cam_wind: Vec4,
    /// x = splash box half-size, y = rain intensity 0..1, z = ring rate
    /// (cycles/s), w = skip roofs more than this far above the camera.
    #[uniform(0)]
    pub params: Vec4,
    /// xy = cell-snapped splash box min corner (world XZ), z = sea plane
    /// (water-surface lift), w unused.
    #[uniform(0)]
    pub box_min: Vec4,
    /// xy = occlusion map origin (cell coords), z = map edge (64), w unused.
    #[uniform(0)]
    pub occ_origin: Vec4,
    /// Ring color (fog/sun mix + lightning flash, HDR).
    #[uniform(0)]
    pub tint: LinearRgba,
    /// Shared roof-height map (same texture as [`RainMaterial::occlusion`]).
    #[texture(1)]
    pub occlusion: Handle<Image>,
}

impl Material for SplashMaterial {
    fn vertex_shader() -> bevy::shader::ShaderRef {
        "shaders/splash.wesl".into()
    }
    fn fragment_shader() -> bevy::shader::ShaderRef {
        "shaders/splash.wesl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = Some(false);
        }
        Ok(())
    }
}

// -- Meshes ----------------------------------------------------------------------

/// Deterministic xorshift for mesh seeding (stable across runs/platforms).
struct SeedRng(u32);

impl SeedRng {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Builds one static precipitation mesh: `count` quads whose POSITION carries
/// the particle's deterministic seed `(rx, ry, rz) ∈ [0,1)³` and whose UV_0
/// carries the quad corner `(-0.5..0.5)²`. The vertex shader does everything
/// else (wrap, occlusion, billboard), so this mesh never changes again.
fn build_precip_mesh(count: usize, seed: u32) -> Mesh {
    let mut rng = SeedRng(seed);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(count * 4);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(count * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(count * 6);
    for _ in 0..count {
        let s = [rng.next_f32(), rng.next_f32(), rng.next_f32()];
        let base = positions.len() as u32;
        for (u, v) in [(-0.5f32, -0.5f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            positions.push(s);
            uvs.push([u, v]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(bevy::mesh::Indices::U32(indices));
    mesh
}

// -- Visual wiring (interactive mode only) ----------------------------------------

/// Marker for the rain streak entity.
#[derive(Component)]
struct RainFx;
/// Marker for the ground splash entity.
#[derive(Component)]
struct SplashFx;

/// Handles for the precipitation effects (meshes are swapped in place when the
/// quality preset changes, so only the material/texture handles persist).
#[derive(Resource)]
struct RainAssets {
    rain_mat: Handle<RainMaterial>,
    splash_mat: Handle<SplashMaterial>,
    occlusion: Handle<Image>,
}

/// Occlusion map bookkeeping: the cell origin the uploaded texture describes
/// (`i32::MIN` sentinel = never uploaded).
#[derive(Resource)]
struct RainOcclusion {
    origin: IVec2,
}

/// Streak box size (world units): 48 × 32 × 48 around the camera.
const RAIN_BOX: Vec3 = Vec3::new(48.0, 32.0, 48.0);
/// Streak fall speed (world units/s) at full rain.
const RAIN_FALL_SPEED: f32 = 15.0;
/// Streak length at full rain (world units).
const RAIN_STREAK_LEN: f32 = 1.1;
/// Splash box half-size (48 × 48 XZ around the camera, inside the 64×64 heightmap).
const SPLASH_HALF: f32 = 24.0;
/// Splash ring cycles per second.
const SPLASH_RATE: f32 = 2.8;

fn spawn_rain(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<RainMaterial>>,
    mut splash_mats: ResMut<Assets<SplashMaterial>>,
    mut images: ResMut<Assets<Image>>,
    config: Res<WeatherConfig>,
) {
    let quality = config.quality;
    let rain_mesh = meshes.add(build_precip_mesh(quality.streaks(), 0xB105_1234));
    let splash_mesh = meshes.add(build_precip_mesh(quality.splashes(), 0x5F12_7AB5));
    let mut occlusion = Image::new_fill(
        Extent3d {
            width: OCCLUSION_SIZE as u32,
            height: OCCLUSION_SIZE as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::R32Float,
        default(),
    );
    occlusion.data = Some(vec![0u8; (OCCLUSION_SIZE * OCCLUSION_SIZE * 4) as usize]);
    let occlusion = images.add(occlusion);

    let rain_mat = materials.add(RainMaterial {
        cam_wind: Vec4::ZERO,
        wind_fall: Vec4::ZERO,
        box_min: Vec4::ZERO,
        box_size: RAIN_BOX.extend(1.0),
        occ_origin: Vec4::ZERO,
        cam_right: Vec4::X,
        tint: LinearRgba::WHITE,
        occlusion: occlusion.clone(),
    });
    let splash_mat = splash_mats.add(SplashMaterial {
        cam_wind: Vec4::ZERO,
        params: Vec4::new(SPLASH_HALF, 0.0, SPLASH_RATE, 12.0),
        box_min: Vec4::ZERO,
        occ_origin: Vec4::ZERO,
        tint: LinearRgba::WHITE,
        occlusion: occlusion.clone(),
    });

    commands.insert_resource(RainAssets {
        rain_mat: rain_mat.clone(),
        splash_mat: splash_mat.clone(),
        occlusion: occlusion.clone(),
    });
    commands.insert_resource(RainOcclusion {
        origin: IVec2::splat(i32::MIN),
    });

    // The meshes wrap around the camera in the vertex shader, so their CPU-side
    // AABB is a tiny [0,1]³ at the origin. `NoFrustumCulling` keeps Bevy from
    // culling them, and `follow_rain` also drags the transforms onto the camera
    // every frame so the visibility-range check can never drop them either.
    commands.spawn((
        Mesh3d(rain_mesh),
        MeshMaterial3d(rain_mat),
        RainFx,
        bevy::camera::visibility::NoFrustumCulling,
        Transform::default(),
    ));
    commands.spawn((
        Mesh3d(splash_mesh),
        MeshMaterial3d(splash_mat),
        SplashFx,
        bevy::camera::visibility::NoFrustumCulling,
        Transform::default(),
    ));
}

/// Rebuilds the 64×64 occlusion texture when the camera crosses a cell
/// boundary or a chunk in the window is dirty. While it is dry the system
/// never even locks the world (idle frames do zero work).
fn update_rain_heightmap(
    world: Res<SharedWorld>,
    terrain: Option<Res<crate::terrain_gpu::TerrainWorld>>,
    cams: Query<&GlobalTransform, With<Camera3d>>,
    weather: Res<WeatherState>,
    assets: Res<RainAssets>,
    mut occ: ResMut<RainOcclusion>,
    mut images: ResMut<Assets<Image>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Weather);
    if weather.rain_intensity <= 0.0 {
        return;
    }
    let Ok(cam) = cams.single() else { return };
    let pos = cam.translation();
    let cell = IVec2::new(pos.x.floor() as i32, pos.z.floor() as i32);
    let origin = cell - IVec2::splat(OCCLUSION_SIZE / 2);
    let hm_ref = terrain.as_deref().map(|t| t.heightmap.as_ref());
    let heights = {
        let world = world.read_timed();
        if occ.origin == origin && !window_chunks_dirty(&world, origin, OCCLUSION_SIZE) {
            return;
        }
        compute_occlusion_heights_with_terrain(&world, hm_ref, origin, OCCLUSION_SIZE)
    };
    let mut bytes = Vec::with_capacity(heights.len() * 4);
    for h in heights {
        bytes.extend_from_slice(&h.to_le_bytes());
    }
    if let Some(mut img) = images.get_mut(&assets.occlusion) {
        img.data = Some(bytes);
    }
    occ.origin = origin;
}

/// Per-frame: drag the fx transforms onto the camera (visibility insurance),
/// swap the meshes in if the quality changed, and push every uniform.
fn sync_rain_fx(
    cams: Query<&GlobalTransform, With<Camera3d>>,
    weather: Res<WeatherState>,
    state: Res<AtmosphereState>,
    time: Res<Time>,
    config: Res<WeatherConfig>,
    occ: Res<RainOcclusion>,
    assets: Res<RainAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut rain_mats: ResMut<Assets<RainMaterial>>,
    mut splash_mats: ResMut<Assets<SplashMaterial>>,
    mut rain_meshes: Query<&mut Mesh3d, (With<RainFx>, Without<SplashFx>)>,
    mut splash_meshes: Query<&mut Mesh3d, (With<SplashFx>, Without<RainFx>)>,
    mut applied_quality: Local<Option<WeatherQuality>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Weather);
    let Ok(cam) = cams.single() else { return };
    let pos = cam.translation();

    // Quality switch: rebuild the two static meshes once (no recompile).
    if *applied_quality != Some(config.quality) {
        *applied_quality = Some(config.quality);
        let q = config.quality;
        let rain = meshes.add(build_precip_mesh(q.streaks(), 0xB105_1234));
        for mut m in &mut rain_meshes {
            m.0 = rain.clone();
        }
        let splash = meshes.add(build_precip_mesh(q.splashes(), 0x5F12_7AB5));
        for mut m in &mut splash_meshes {
            m.0 = splash.clone();
        }
    }

    let t = time.elapsed_secs().min(100_000.0);
    let intensity = weather.rain_intensity;
    let snow = smoothstep(
        config.snow_line_y - 16.0,
        config.snow_line_y + 16.0,
        pos.y,
    );
    // Wind velocity scales with strength; the shader slants + stretches streaks
    // along it. Snow drifts at a fraction of the wind (handled in-shader).
    let wind_v = weather.wind_dir * (1.5 + 13.0 * weather.wind_strength);
    // Streaks read as bright threads against the fog, lit by the sun/moon,
    // and lightning punches the whole sky brighter for one frame-burst.
    let flash = weather.lightning_flash;
    let tint = mix_rgba(state.fog_color, state.sun_light_color, 0.35)
        + LinearRgba::new(flash * 1.6, flash * 1.6, flash * 1.7, 1.0);
    // Splash rings read as bright droplet crowns: lift them toward sky-white so
    // they pop against dark wet ground and stay visible through the water.
    let splash_tint = mix_rgba(tint, LinearRgba::new(1.25, 1.3, 1.4, 1.0), 0.55);
    let occ_uv = Vec4::new(
        occ.origin.x as f32,
        occ.origin.y as f32,
        OCCLUSION_SIZE as f32,
        0.0,
    );
    // Camera right axis, flattened to the horizontal plane (yaw-only camera).
    let right = cam.right();
    let right = Vec3::new(right.x, 0.0, right.z).try_normalize().unwrap_or(Vec3::X);

    if let Some(mut mat) = rain_mats.get_mut(&assets.rain_mat) {
        let want = RainMaterial {
            cam_wind: Vec4::new(pos.x, pos.y, pos.z, t),
            wind_fall: Vec4::new(wind_v.x, wind_v.y, RAIN_FALL_SPEED, intensity),
            box_min: Vec4::new(
                pos.x - RAIN_BOX.x * 0.5,
                pos.y - RAIN_BOX.y * 0.75,
                pos.z - RAIN_BOX.z * 0.5,
                RAIN_STREAK_LEN,
            ),
            box_size: RAIN_BOX.extend(snow),
            occ_origin: occ_uv,
            cam_right: right.extend(0.0),
            tint,
            occlusion: mat.occlusion.clone(),
        };
        if *mat != want {
            *mat = want;
        }
    }
    if let Some(mut mat) = splash_mats.get_mut(&assets.splash_mat) {
        let want = SplashMaterial {
            cam_wind: Vec4::new(pos.x, pos.y, pos.z, t),
            params: Vec4::new(SPLASH_HALF, intensity, SPLASH_RATE, 12.0),
            box_min: Vec4::new(
                pos.x.floor() - SPLASH_HALF,
                pos.z.floor() - SPLASH_HALF,
                config.sea_level,
                0.0,
            ),
            occ_origin: occ_uv,
            tint: splash_tint,
            occlusion: mat.occlusion.clone(),
        };
        if *mat != want {
            *mat = want;
        }
    }
}

/// Keeps the fx entity transforms on the camera so their (tiny, stale) AABBs
/// can never drift out of the camera's visibility range.
fn follow_rain(
    cams: Query<&GlobalTransform, With<Camera3d>>,
    mut fx: Query<&mut Transform, (Or<(With<RainFx>, With<SplashFx>)>, Without<Camera3d>)>,
) {
    let Ok(cam) = cams.single() else { return };
    let pos = cam.translation();
    for mut t in &mut fx {
        t.translation = pos;
    }
}

fn mix_rgba(a: LinearRgba, b: LinearRgba, t: f32) -> LinearRgba {
    LinearRgba::new(
        a.red + (b.red - a.red) * t,
        a.green + (b.green - a.green) * t,
        a.blue + (b.blue - a.blue) * t,
        1.0,
    )
}

// -- Systems: state -> modifiers/materials (every mode) ---------------------------

fn advance_weather_system(time: Res<Time>, mut weather: ResMut<WeatherState>) {
    advance(&mut weather, time.delta_secs().min(0.1));
}

/// Publishes the live weather into the atmosphere's modifier resource. Runs
/// before `evaluate_atmosphere` so the whole sky pipeline sees this frame's
/// values (clouds thicken, sun dims, fog tightens, lightning flashes).
fn sync_weather_modifiers(
    weather: Res<WeatherState>,
    mut modifiers: ResMut<WeatherAtmosphereModifiers>,
) {
    let want = WeatherAtmosphereModifiers {
        cloud_coverage: weather.cloud_coverage,
        cloud_darkness: weather.cloud_darkness,
        fog_density_mult: weather.fog_density_mult,
        sun_dimming: weather.sun_dimming,
        lightning: weather.lightning_flash,
    };
    if *modifiers != want {
        *modifiers = want;
    }
}

/// Writes `wetness` into the block material (`params0.z`, darkens + slicks
/// sky-exposed faces). This is the writer the cinematic-lighting plan left a
/// hook for. The water-side twin (`params0.w` rain ripples) lives in
/// [`sync_water_rain`] because the water material only exists in modes that
/// build it.
fn sync_wetness(
    weather: Res<WeatherState>,
    block: Option<Res<BlockAssets>>,
    mut block_mats: ResMut<Assets<VoxelLightMaterial>>,
) {
    let Some(assets) = block.as_ref() else { return };
    if let Some(mut mat) = block_mats.get_mut(&assets.material) {
        if mat.params0.z != weather.wetness {
            mat.params0.z = weather.wetness;
        }
        if mat.params2.x != weather.puddle_level {
            mat.params2.x = weather.puddle_level;
        }
    }
}

/// Writes `rain_intensity` into the water material's ripple hook (`params0.w`).
/// `water.rs` preserves this channel when it rewrites its own `params0` fields,
/// so the two systems never fight.
fn sync_water_rain(
    weather: Res<WeatherState>,
    water: Option<Res<crate::water::WaterAssets>>,
    mut water_mats: ResMut<Assets<crate::water::WaterMaterial>>,
) {
    let Some(assets) = water.as_ref() else { return };
    if let Some(mut mat) = water_mats.get_mut(&assets.material) {
        let want = weather.rain_intensity;
        if mat.params0.w != want {
            mat.params0.w = want;
        }
    }
}

/// Debug/testing surface: `F6` cycles the target smoothly; `Shift+1..4`
/// (or `Shift+Numpad1..4`) snaps straight to Clear/Overcast/Rain/Storm.
/// Taking manual control disables the auto-cycle. Plain `1..3` stay bound to
/// block size in `player.rs`, hence the Shift modifier.
fn weather_cycle_key(
    keys: Res<ButtonInput<KeyCode>>,
    mut weather: ResMut<WeatherState>,
) {
    if keys.just_pressed(KeyCode::F6) {
        weather.auto_cycle = false;
        let next = weather.target.next();
        weather.set_target(next);
        return;
    }
    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    if !shift {
        return;
    }
    let pick = [
        (KeyCode::Digit1, WeatherKind::Clear),
        (KeyCode::Digit2, WeatherKind::Overcast),
        (KeyCode::Digit3, WeatherKind::Rain),
        (KeyCode::Digit4, WeatherKind::Storm),
        (KeyCode::Numpad1, WeatherKind::Clear),
        (KeyCode::Numpad2, WeatherKind::Overcast),
        (KeyCode::Numpad3, WeatherKind::Rain),
        (KeyCode::Numpad4, WeatherKind::Storm),
    ]
    .into_iter()
    .find(|(k, _)| keys.just_pressed(*k))
    .map(|(_, kind)| kind);
    if let Some(kind) = pick {
        weather.auto_cycle = false;
        weather.snap_to(kind);
    }
}

// -- Plugin entry points -------------------------------------------------------------

/// Installs the weather machine + its material syncs. Called from
/// `world_sync::build` so every mode (interactive + both smoke gates) gets a
/// consistent, neutral-by-default `WeatherState`.
pub fn build(app: &mut App) {
    app.init_resource::<WeatherState>()
        .add_systems(
            Update,
            (advance_weather_system, sync_weather_modifiers)
                .chain()
                // Modifiers must land before the atmosphere evaluates them.
                .before(crate::atmosphere::evaluate_atmosphere),
        )
        .add_systems(Update, (sync_wetness, weather_cycle_key).chain());
}

/// Installs the GPU precipitation (interactive mode only). `snow_line_y` and
/// `sea_level` come from the terrain config so rain morphs to snow exactly
/// where the world starts wearing caps, and splash rings ride the water plane.
pub fn build_visuals(app: &mut App, snow_line_y: f32, sea_level: f32) {
    app.add_plugins(MaterialPlugin::<RainMaterial>::default())
        .add_plugins(MaterialPlugin::<SplashMaterial>::default())
        .insert_resource(WeatherConfig {
            quality: WeatherQuality::Medium,
            snow_line_y,
            sea_level,
        })
        .add_systems(Startup, spawn_rain.after(crate::world_sync::setup_block_assets))
        .add_systems(Update, sync_water_rain)
        .add_systems(
            Update,
            (update_rain_heightmap, follow_rain, sync_rain_fx)
                .chain()
                .after(crate::atmosphere::evaluate_atmosphere),
        );
}

// -- Tests -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn step(state: &mut WeatherState, secs: f32, dt: f32) {
        let mut t = 0.0;
        while t < secs {
            advance(state, dt);
            t += dt;
        }
    }

    #[test]
    fn transitions_interpolate_smoothly_and_settle() {
        let mut w = WeatherState::default();
        assert_eq!(w.rain_intensity, 0.0);
        w.set_target(WeatherKind::Rain);
        // Mid-transition: strictly between the endpoints, no pop.
        step(&mut w, 6.0, 1.0 / 60.0);
        assert!(w.rain_intensity > 0.0 && w.rain_intensity < 0.7);
        // Settled: exactly the Rain profile.
        step(&mut w, 8.0, 1.0 / 60.0);
        assert!((w.rain_intensity - 0.7).abs() < 1e-5);
        assert_eq!(w.current, WeatherKind::Rain);
        // Retarget mid-transition toward Storm: keeps moving, never jumps back.
        let before = w.rain_intensity;
        w.set_target(WeatherKind::Storm);
        step(&mut w, 1.0, 1.0 / 60.0);
        assert!(w.rain_intensity > before);
        step(&mut w, 12.0, 1.0 / 60.0);
        assert!((w.rain_intensity - 1.0).abs() < 1e-5);
        // Back to Clear: rain ends at exactly 0.
        w.set_target(WeatherKind::Clear);
        step(&mut w, 13.0, 1.0 / 60.0);
        assert_eq!(w.rain_intensity, 0.0);
        assert_eq!(w.current, WeatherKind::Clear);
    }

    #[test]
    fn wetness_rises_faster_than_it_dries() {
        let mut w = WeatherState::default();
        w.snap_to(WeatherKind::Rain);
        step(&mut w, 5.0, 1.0 / 60.0);
        let wet_after_rain = w.wetness;
        assert!(wet_after_rain > 0.25, "rain wets fast: {wet_after_rain}");
        w.snap_to(WeatherKind::Clear);
        step(&mut w, 5.0, 1.0 / 60.0);
        let dried = wet_after_rain - w.wetness;
        assert!(dried > 0.0, "dry air damps: {dried}");
        // 5 s of rain adds more than 5 s of drying removes.
        assert!(wet_after_rain > dried);
    }

    #[test]
    fn puddles_form_in_rain_and_shrink_over_20_seconds() {
        let mut w = WeatherState::default();
        w.snap_to(WeatherKind::Storm);
        step(&mut w, 2.0, 1.0 / 60.0);
        assert!((w.puddle_level - 1.0).abs() < 1e-4, "storm fills puddles: {}", w.puddle_level);
        w.snap_to(WeatherKind::Clear);
        // After 10 seconds dry, puddles are ~half shrunk.
        step(&mut w, 10.0, 1.0 / 60.0);
        assert!(
            (w.puddle_level - 0.5).abs() < 0.03,
            "after 10s dry puddles should be ~0.5, got {}",
            w.puddle_level
        );
        // After another 10.5 seconds (total >20s), puddles are completely gone.
        step(&mut w, 10.5, 1.0 / 60.0);
        assert_eq!(w.puddle_level, 0.0, "puddles must shrink to 0 over 20s");
    }

    #[test]
    fn lightning_flash_decays_to_zero() {
        let mut w = WeatherState::default();
        w.snap_to(WeatherKind::Storm);
        // Force a strike now and step the envelope.
        w.next_strike = 0.0;
        advance(&mut w, 1.0 / 60.0);
        assert!(w.lightning_flash > 0.0, "strike fires");
        step(&mut w, 0.5, 1.0 / 60.0);
        assert_eq!(w.lightning_flash, 0.0, "envelope fully decays past 0.4 s");
        // Clear weather never strikes.
        w.snap_to(WeatherKind::Clear);
        step(&mut w, 30.0, 1.0 / 60.0);
        assert_eq!(w.lightning_flash, 0.0);
    }

    #[test]
    fn clear_profile_is_the_neutral_identity() {
        let p = profile_of(WeatherKind::Clear);
        assert_eq!(
            p,
            WeatherProfile {
                rain_intensity: 0.0,
                cloud_coverage: 1.0,
                cloud_darkness: 0.0,
                fog_density_mult: 1.0,
                sun_dimming: 1.0,
                wind_strength: p.wind_strength,
                lightning_rate: 0.0,
            }
        );
    }

    #[test]
    fn occlusion_finds_roofs_not_floors() {
        // Flat floor y = 0..3 plus a cantilevered roof at y = 10 over cells
        // (5..8, 5..8). Columns under the roof must report the ROOF top (11),
        // every other column the floor top (4).
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        let dirt = voxel_core::types::CellData { block_id: 1, size: 1, anchor_offset: 0 };
        world.chunk_mut(IVec3::ZERO).unwrap().fill_box(
            IVec3::new(0, 0, 0),
            IVec3::new(31, 3, 31),
            dirt,
        );
        for z in 5..8 {
            for x in 5..8 {
                world.place_block(IVec3::new(x, 10, z), 1, voxel_core::types::BlockSize::S1).unwrap();
            }
        }
        let heights = compute_occlusion_heights(&world, IVec2::ZERO, 32);
        assert_eq!(heights[5 * 32 + 5], 11.0, "roof column reports roof top");
        assert_eq!(heights[7 * 32 + 7], 11.0, "roof corner too");
        assert_eq!(heights[2 * 32 + 2], 4.0, "open column reports floor top");
        assert_eq!(heights[31 * 32 + 31], 4.0, "far corner too");
        // A window offset past the loaded chunk falls back to min_y (rain
        // falls freely where nothing is loaded).
        let empty = compute_occlusion_heights(&world, IVec2::new(200, 200), 16);
        assert!(empty.iter().all(|h| *h == world.min_y as f32));
    }

    #[test]
    fn occlusion_resolves_water_at_meniscus_height() {
        let mut world = VoxelWorld::new();
        world.ensure_chunk(IVec3::ZERO);
        let dirt = voxel_core::types::CellData { block_id: 1, size: 1, anchor_offset: 0 };
        let water = voxel_core::types::CellData {
            block_id: voxel_core::blocks::WATER,
            size: 1,
            anchor_offset: 0,
        };
        world.chunk_mut(IVec3::ZERO).unwrap().fill_box(
            IVec3::new(0, 0, 0),
            IVec3::new(15, 2, 15),
            dirt,
        );
        // Water pool at y = 3..=6 over (2..10, 2..10); meniscus sits at 7 - WATER_TOP_RECESS.
        world.chunk_mut(IVec3::ZERO).unwrap().fill_box(
            IVec3::new(2, 3, 2),
            IVec3::new(9, 6, 9),
            water,
        );
        // Roof at y = 12 over (4, 4) still wins over the water below.
        world
            .place_block(IVec3::new(4, 12, 4), 1, voxel_core::types::BlockSize::S1)
            .unwrap();
        let heights = compute_occlusion_heights(&world, IVec2::ZERO, 16);
        let expected_water = 7.0 - voxel_core::mesher::WATER_TOP_RECESS;
        assert!((heights[5 * 16 + 5] - expected_water).abs() < 1e-5);
        assert_eq!(heights[4 * 16 + 4], 13.0, "roof above water wins");
        assert_eq!(heights[0], 3.0, "dry bank reports block top");
    }

    #[test]
    fn cli_parse_accepts_all_kinds() {
        assert_eq!(WeatherKind::parse("clear"), Some(WeatherKind::Clear));
        assert_eq!(WeatherKind::parse("STORM"), Some(WeatherKind::Storm));
        assert_eq!(WeatherKind::parse("overcast"), Some(WeatherKind::Overcast));
        assert_eq!(WeatherKind::parse("rain"), Some(WeatherKind::Rain));
        assert_eq!(WeatherKind::parse("hurricane"), None);
    }
}
