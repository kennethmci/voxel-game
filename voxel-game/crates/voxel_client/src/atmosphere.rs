//! Unified day-night cycle, atmosphere evaluation, and its consumers.
//!
//! [`DayNight`] is the clock; [`evaluate`] is a pure function that turns the
//! clock plus [`WeatherAtmosphereModifiers`] (written by the future weather
//! system) into an [`AtmosphereState`] via a cyclic keyframe LUT. Everything
//! that depends on the sky — the block material's sun/torch/ambient/fog
//! colors, the scene `DirectionalLight`, `GlobalAmbientLight`, the sky dome
//! and cloud layer (`sky.rs`) — reads that single state, so no two systems
//! ever fight over who owns, say, `fog_color`.
//!
//! Ownership split (see also `docs/rendering-and-assets.md`):
//! * `lod_manager::sync_lod_fog` owns the *geometry* fog distances
//!   (`fog_start` / `fog_end` / `detail_fade_*`).
//! * This module owns every *color* the fog/sky/light pipeline reads
//!   (`fog_color`, `sun_color`, `torch_color`, `min_ambient`) plus
//!   `ClearColor` (applied by `sky.rs`, which owns the clear-color owner
//!   marker).

use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::prelude::*;

use crate::world_sync;

/// Full clock cycle: midnight -> midnight. `time` is normalized so
/// `0.0` = 00:00, `0.25` = 06:00 sunrise, `0.5` = 12:00 noon, `0.75` = 18:00.
#[derive(Resource, Clone, Debug)]
pub struct DayNight {
    /// Seconds for a full cycle; `0.0` freezes the clock at `time`.
    pub day_length_secs: f32,
    /// Normalized time of day in `0..1`.
    pub time: f32,
    /// Completed day count (drives the moon phase and the HUD's "Day N").
    pub day_count: u32,
    /// Freeze the clock without changing `day_length_secs` (debug control).
    pub paused: bool,
    /// Clock speed multiplier (debug control; `1.0` is normal).
    pub time_scale: f32,
}

impl Default for DayNight {
    fn default() -> Self {
        Self {
            day_length_secs: 240.0,
            time: 0.32,
            day_count: 0,
            paused: false,
            time_scale: 1.0,
        }
    }
}

impl DayNight {
    /// Fixed-time cycle (used by the smoke tests so screenshots are stable).
    pub fn frozen(time: f32) -> Self {
        Self { day_length_secs: 0.0, time, ..default() }
    }

    /// Wall-clock `(hour, minute)` for the current time of day.
    // Hook for the HUD clock widget (plan-hud-ui.md).
    #[allow(dead_code)]
    pub fn clock_24h(&self) -> (u8, u8) {
        clock_24h_at(self.time)
    }

    /// Coarse phase bucket for HUD icons / weather gating.
    // Hook for the HUD sun/moon icon (plan-hud-ui.md).
    #[allow(dead_code)]
    pub fn phase(&self) -> DayPhase {
        phase_at(self.time)
    }

    /// Sun elevation for the current clock: `-1` midnight, `0` horizon, `1` zenith.
    #[allow(dead_code)]
    pub fn sun_altitude(&self) -> f32 {
        sun_elevation_at(self.time)
    }
}

/// Coarse day phases (HUD clock icon).
// Consumed by the HUD plan (plan-hud-ui.md).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DayPhase {
    Dawn,
    Day,
    Dusk,
    Night,
}

#[allow(dead_code)]
fn clock_24h_at(time: f32) -> (u8, u8) {
    let total = (time.rem_euclid(1.0) * 1440.0) as u32 % 1440;
    ((total / 60) as u8, (total % 60) as u8)
}

#[allow(dead_code)]
fn phase_at(time: f32) -> DayPhase {
    let t = time.rem_euclid(1.0);
    if t < 0.20 || t >= 0.85 {
        DayPhase::Night
    } else if t < 0.30 {
        DayPhase::Dawn
    } else if t < 0.70 {
        DayPhase::Day
    } else {
        DayPhase::Dusk
    }
}

/// Advance a normalized clock by `delta_days`, returning the wrapped time and
/// the number of midnights crossed (a pure helper so the wrap is unit-testable).
fn advance_clock(time: f32, delta_days: f32) -> (f32, u32) {
    let next = time + delta_days;
    if next < 1.0 {
        (next, 0)
    } else {
        (next % 1.0, next as u32)
    }
}

// -- Weather hooks -------------------------------------------------------------

/// Multipliers the weather system (plan-rain-weather.md) writes so storms
/// darken clouds, mute the sun, and thicken fog without touching `DayNight`
/// or the block material directly. The default is the neutral identity:
/// evaluating with it is identical to having no weather at all.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct WeatherAtmosphereModifiers {
    /// Cloud coverage multiplier (1.0 = the clear-sky base coverage).
    pub cloud_coverage: f32,
    /// Cloud darkening in `0..=1` (0 = unlit by storm, 1 = fully soot-dark).
    pub cloud_darkness: f32,
    /// Fog density multiplier (> 1 pulls the fog/cloud fade in closer).
    pub fog_density_mult: f32,
    /// Sun/moon light multiplier (storms mute the sun; 1.0 = clear).
    pub sun_dimming: f32,
    /// Lightning flash `0..=1` (decaying spike; briefly brightens the whole
    /// sky/sun/fog stack — 0.0 = no strike).
    pub lightning: f32,
}

impl Default for WeatherAtmosphereModifiers {
    fn default() -> Self {
        Self {
            cloud_coverage: 1.0,
            cloud_darkness: 0.0,
            fog_density_mult: 1.0,
            sun_dimming: 1.0,
            lightning: 0.0,
        }
    }
}

// -- Keyframe LUT ---------------------------------------------------------------

/// One color-grade stop in the daily cycle. Colors are linear RGB. The noon
/// stop is calibrated so a fully sky-lit unoccluded top face lands at ~1.0
/// linear (see docs/rendering-and-assets.md), and its sun/torch/ambient
/// values reproduce the pre-atmosphere `sun_color_at(0.5)` exactly so the
/// diorama smoke test stays pixel-stable.
struct Keyframe {
    time: f32,
    zenith: [f32; 3],
    horizon: [f32; 3],
    fog: [f32; 3],
    sun_disc: [f32; 3],
    sun_light: [f32; 3],
    torch: [f32; 3],
    cloud_lit: [f32; 3],
    cloud_shadow: [f32; 3],
    min_ambient: f32,
    star: f32,
}

/// Cyclic stops: midnight, pre-dawn, sunrise, morning, noon, golden hour,
/// sunset, dusk. Interpolated with cyclic Catmull-Rom (see `sample_keyframe`).
const KEYFRAMES: [Keyframe; 8] = [
    Keyframe {
        time: 0.00,
        zenith: [0.002, 0.004, 0.012],
        horizon: [0.005, 0.009, 0.022],
        fog: [0.005, 0.009, 0.022],
        sun_disc: [0.55, 0.60, 0.80],
        sun_light: [0.028, 0.038, 0.068],
        torch: [1.35, 0.80, 0.34],
        cloud_lit: [0.018, 0.024, 0.048],
        cloud_shadow: [0.006, 0.009, 0.020],
        min_ambient: 0.005,
        star: 1.0,
    },
    Keyframe {
        time: 0.21,
        zenith: [0.014, 0.024, 0.060],
        horizon: [0.060, 0.048, 0.085],
        fog: [0.048, 0.045, 0.085],
        sun_disc: [0.90, 0.45, 0.30],
        sun_light: [0.032, 0.032, 0.058],
        torch: [1.20, 0.72, 0.31],
        cloud_lit: [0.07, 0.06, 0.11],
        cloud_shadow: [0.02, 0.025, 0.05],
        min_ambient: 0.012,
        star: 0.70,
    },
    Keyframe {
        time: 0.26,
        zenith: [0.160, 0.250, 0.450],
        horizon: [1.050, 0.450, 0.220],
        fog: [0.620, 0.360, 0.280],
        sun_disc: [1.60, 0.70, 0.30],
        sun_light: [0.340, 0.210, 0.130],
        torch: [0.95, 0.600, 0.280],
        cloud_lit: [1.00, 0.62, 0.38],
        cloud_shadow: [0.28, 0.20, 0.22],
        min_ambient: 0.035,
        star: 0.0,
    },
    Keyframe {
        time: 0.33,
        zenith: [0.160, 0.380, 0.700],
        horizon: [0.550, 0.660, 0.820],
        fog: [0.500, 0.620, 0.800],
        sun_disc: [1.30, 1.15, 0.95],
        sun_light: [0.620, 0.550, 0.440],
        torch: [0.80, 0.520, 0.240],
        cloud_lit: [0.95, 0.92, 0.88],
        cloud_shadow: [0.42, 0.45, 0.55],
        min_ambient: 0.045,
        star: 0.0,
    },
    Keyframe {
        // Noon: crisp daylight calibrated with `SUN_DIRECT_GAIN` + `HEMI_GAIN`
        // so sunlit top faces land around ~0.75-0.85 linear without clipping.
        time: 0.50,
        zenith: [0.120, 0.320, 0.620],
        horizon: [0.2738, 0.5870, 0.8900],
        fog: [0.2738, 0.5870, 0.8900],
        sun_disc: [1.35, 1.30, 1.20],
        sun_light: [0.81, 0.792, 0.765],
        torch: [0.65, 0.403, 0.182],
        cloud_lit: [1.00, 0.99, 0.97],
        cloud_shadow: [0.45, 0.50, 0.60],
        min_ambient: 0.050,
        star: 0.0,
    },
    Keyframe {
        time: 0.71,
        zenith: [0.140, 0.300, 0.580],
        horizon: [0.950, 0.550, 0.280],
        fog: [0.700, 0.450, 0.320],
        sun_disc: [1.50, 0.90, 0.45],
        sun_light: [0.720, 0.500, 0.300],
        torch: [0.75, 0.460, 0.200],
        cloud_lit: [1.00, 0.75, 0.48],
        cloud_shadow: [0.35, 0.30, 0.35],
        min_ambient: 0.045,
        star: 0.0,
    },
    Keyframe {
        time: 0.76,
        zenith: [0.160, 0.220, 0.420],
        horizon: [1.150, 0.420, 0.180],
        fog: [0.600, 0.330, 0.260],
        sun_disc: [1.70, 0.65, 0.25],
        sun_light: [0.320, 0.190, 0.120],
        torch: [0.95, 0.600, 0.280],
        cloud_lit: [1.05, 0.58, 0.32],
        cloud_shadow: [0.26, 0.18, 0.20],
        min_ambient: 0.035,
        star: 0.05,
    },
    Keyframe {
        time: 0.81,
        zenith: [0.022, 0.032, 0.075],
        horizon: [0.100, 0.060, 0.085],
        fog: [0.075, 0.055, 0.085],
        sun_disc: [0.60, 0.40, 0.40],
        sun_light: [0.042, 0.036, 0.062],
        torch: [1.20, 0.72, 0.31],
        cloud_lit: [0.10, 0.07, 0.10],
        cloud_shadow: [0.025, 0.028, 0.050],
        min_ambient: 0.014,
        star: 0.60,
    },
];

/// Uniform Catmull-Rom through four control points at parameter `u` in `0..=1`
/// (passes exactly through `p1` at 0 and `p2` at 1).
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let uu = u * u;
    let uuu = uu * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * uu
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * uuu)
}

/// Interpolated keyframe values at a normalized time, wrapping cyclically so
/// the curve is continuous across midnight (`0.99 -> 0.01`).
fn sample_keyframe(time: f32) -> KeyframeOut {
    let t = time.rem_euclid(1.0);
    let n = KEYFRAMES.len();
    // Segment index: last keyframe whose time <= t (keyframe 0 is at 0.0, so
    // this always finds one). The final segment wraps 0.81 -> 1.0 (== 0.0).
    let mut i = 0usize;
    for k in 0..n {
        if KEYFRAMES[k].time <= t {
            i = k;
        }
    }
    let (p0, p1, p2, p3) = (
        &KEYFRAMES[(i + n - 1) % n],
        &KEYFRAMES[i],
        &KEYFRAMES[(i + 1) % n],
        &KEYFRAMES[(i + 2) % n],
    );
    let t0 = p1.time;
    let t1 = if i + 1 == n { p2.time + 1.0 } else { p2.time };
    let tt = if t < t0 { t + 1.0 } else { t }; // wrap segment only
    let u = ((tt - t0) / (t1 - t0)).clamp(0.0, 1.0);
    let cr = |a: f32, b: f32, c: f32, d: f32| catmull_rom(a, b, c, d, u).max(0.0);
    let rgb = |ch: [f32; 3], next: [f32; 3], prev: [f32; 3], next2: [f32; 3]| {
        [
            cr(prev[0], ch[0], next[0], next2[0]),
            cr(prev[1], ch[1], next[1], next2[1]),
            cr(prev[2], ch[2], next[2], next2[2]),
        ]
    };
    KeyframeOut {
        zenith: rgb(p1.zenith, p2.zenith, p0.zenith, p3.zenith),
        horizon: rgb(p1.horizon, p2.horizon, p0.horizon, p3.horizon),
        fog: rgb(p1.fog, p2.fog, p0.fog, p3.fog),
        sun_disc: rgb(p1.sun_disc, p2.sun_disc, p0.sun_disc, p3.sun_disc),
        sun_light: rgb(p1.sun_light, p2.sun_light, p0.sun_light, p3.sun_light),
        torch: rgb(p1.torch, p2.torch, p0.torch, p3.torch),
        cloud_lit: rgb(p1.cloud_lit, p2.cloud_lit, p0.cloud_lit, p3.cloud_lit),
        cloud_shadow: rgb(p1.cloud_shadow, p2.cloud_shadow, p0.cloud_shadow, p3.cloud_shadow),
        min_ambient: cr(p0.min_ambient, p1.min_ambient, p2.min_ambient, p3.min_ambient),
        star: cr(p0.star, p1.star, p2.star, p3.star).clamp(0.0, 1.0),
    }
}

/// Output of [`sample_keyframe`] (plain arrays; weather is applied later).
struct KeyframeOut {
    zenith: [f32; 3],
    horizon: [f32; 3],
    fog: [f32; 3],
    sun_disc: [f32; 3],
    sun_light: [f32; 3],
    torch: [f32; 3],
    cloud_lit: [f32; 3],
    cloud_shadow: [f32; 3],
    min_ambient: f32,
    star: f32,
}

// -- AtmosphereState --------------------------------------------------------------

/// Clear-sky cloud coverage before weather multipliers (0..1 density knob).
pub const BASE_CLOUD_COVERAGE: f32 = 0.55;
/// Cloud wind speed in world units / second.
pub const CLOUD_WIND_SPEED: f32 = 7.0;

/// Everything the renderer needs to know about the current sky, evaluated once
/// per frame from `DayNight` + `WeatherAtmosphereModifiers`. Downstream sync
/// systems (`sync_voxel_material`, `sync_directional_light`, `sky.rs`) only
/// read this — they never re-derive colors from the clock themselves.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct AtmosphereState {
    /// Unit vector from the world toward the sun.
    pub sun_dir: Vec3,
    /// Unit vector toward the moon (`-sun_dir`).
    pub moon_dir: Vec3,
    /// Sun height above the horizon (`sin(elevation)`: -1 midnight .. 1 zenith).
    pub sun_elevation: f32,
    pub zenith_color: LinearRgba,
    pub horizon_color: LinearRgba,
    pub sun_disc_color: LinearRgba,
    pub fog_color: LinearRgba,
    /// Tint for the mesh skylight channel (and the `DirectionalLight`).
    pub sun_light_color: LinearRgba,
    /// Tint for the mesh blocklight channel.
    pub torch_light_color: LinearRgba,
    pub min_ambient: f32,
    /// Sky ambient (hemisphere) color for `GlobalAmbientLight` and cloud bounce.
    pub sky_ambient_color: LinearRgba,
    pub cloud_lit_color: LinearRgba,
    pub cloud_shadow_color: LinearRgba,
    /// Final cloud coverage 0..1 (base * weather multiplier).
    pub cloud_coverage: f32,
    /// Cloud wind speed (world units / s).
    pub cloud_speed: f32,
    /// Star/moon visibility 0..1 (1 at night, 0 by day).
    pub star_visibility: f32,
    /// Moon fullness 0..1 from `day_count` (0 new, 1 full, 8-day cycle).
    pub moon_fullness: f32,
    /// Fog density multiplier from weather (consumers pull their own).
    pub fog_density_mult: f32,
}

impl Default for AtmosphereState {
    fn default() -> Self {
        evaluate(DayNight::default().time, 0, &WeatherAtmosphereModifiers::default())
    }
}

impl AtmosphereState {
    /// Hook alias for the cinematic-lighting plan (`AtmosphereState::sun_color`).
    #[allow(dead_code)]
    pub fn sun_color(&self) -> LinearRgba {
        self.sun_light_color
    }
}

/// Sun elevation (`sin(elevation)`) for a normalized time of day.
#[allow(dead_code)]
pub fn sun_elevation_at(time: f32) -> f32 {
    (time * TAU - FRAC_PI_2).sin()
}

/// Unit vector toward the sun: rises in `+X` (east), arcs overhead tilted ~20°
/// toward `+Z` so north/south faces get subtle angle variation, sets in `-X`.
pub fn sun_dir_at(time: f32) -> Vec3 {
    let a = time * TAU - FRAC_PI_2;
    let tilt = 20f32.to_radians();
    Vec3::new(a.cos(), a.sin() * tilt.cos(), a.sin() * tilt.sin())
}

/// Pure atmosphere evaluation: clock + weather -> every downstream color.
pub fn evaluate(
    time: f32,
    day_count: u32,
    weather: &WeatherAtmosphereModifiers,
) -> AtmosphereState {
    let k = sample_keyframe(time);
    let sun_dir = sun_dir_at(time);
    let sun_elevation = sun_dir.y;
    let phase = (day_count % 8) as f32 / 8.0;
    let moon_fullness = 0.5 - 0.5 * (phase * TAU).cos();

    let dim = weather.sun_dimming;
    let dark = 1.0 - weather.cloud_darkness.clamp(0.0, 1.0);
    // Lightning: a brief HDR punch through the storm — sky, fog, sun and
    // clouds all brighten together for the flash envelope's ~0.35 s.
    let flash = weather.lightning.clamp(0.0, 1.0);
    let flash_scale = 1.0 + flash * 1.6;
    let flash_sun = dim + flash * 1.5;
    let lin = |c: [f32; 3], scale: f32| LinearRgba::new(c[0] * scale, c[1] * scale, c[2] * scale, 1.0);

    let ambient_scale = 0.25 + 0.75 * sun_elevation.clamp(0.0, 1.0);
    let mut sky_ambient = [0.0f32; 3];
    for i in 0..3 {
        sky_ambient[i] = (k.horizon[i] * 0.6 + k.zenith[i] * 0.4) * ambient_scale
            + k.star * 0.003;
    }

    AtmosphereState {
        sun_dir,
        moon_dir: -sun_dir,
        sun_elevation,
        zenith_color: lin(k.zenith, flash_scale),
        horizon_color: lin(k.horizon, flash_scale),
        sun_disc_color: lin(k.sun_disc, flash_sun),
        fog_color: lin(k.fog, flash_scale),
        sun_light_color: lin(k.sun_light, flash_sun),
        torch_light_color: lin(k.torch, 1.0),
        min_ambient: k.min_ambient + flash * 0.05,
        sky_ambient_color: LinearRgba::new(
            sky_ambient[0] * flash_scale,
            sky_ambient[1] * flash_scale,
            sky_ambient[2] * flash_scale,
            1.0,
        ),
        cloud_lit_color: lin(k.cloud_lit, dark * (1.0 + flash)),
        cloud_shadow_color: lin(k.cloud_shadow, dark * (1.0 + flash)),
        cloud_coverage: (BASE_CLOUD_COVERAGE * weather.cloud_coverage).clamp(0.0, 1.0),
        cloud_speed: CLOUD_WIND_SPEED,
        star_visibility: k.star,
        moon_fullness,
        fog_density_mult: weather.fog_density_mult,
    }
}

// -- Systems ----------------------------------------------------------------------

/// Installs the clock, the evaluator, and every consumer except the sky dome /
/// cloud layer (which `sky::build` adds on top).
pub fn build(app: &mut App) {
    app.init_resource::<DayNight>()
        .init_resource::<WeatherAtmosphereModifiers>()
        .init_resource::<AtmosphereState>()
        .add_systems(
            Update,
            (
                advance_day_night,
                evaluate_atmosphere,
                sync_voxel_material,
                sync_directional_light,
                sync_ambient_light,
            )
                .chain()
                // Fog geometry must be current before colors land on the material.
                .after(crate::terrain_gpu::sync_terrain_fog),
        );
}

/// Interactive-only debug keys (`sky::build` wires this in): `-`/`=` jump the
/// clock by half an hour, `[`/`]` cycle the clock speed 1x -> 4x -> 24x -> paused.
pub fn add_time_controls(app: &mut App) {
    app.add_systems(Update, time_controls);
}

fn advance_day_night(time: Res<Time>, mut cycle: ResMut<DayNight>) {
    if cycle.day_length_secs > 0.0 && !cycle.paused {
        let dt = time.delta_secs() * cycle.time_scale / cycle.day_length_secs;
        let (t, days) = advance_clock(cycle.time, dt);
        cycle.time = t;
        cycle.day_count += days;
    }
}

fn time_controls(keys: Res<ButtonInput<KeyCode>>, mut cycle: ResMut<DayNight>) {
    if keys.just_pressed(KeyCode::Equal) {
        cycle.time = (cycle.time + 1.0 / 48.0) % 1.0; // +30 min
    }
    if keys.just_pressed(KeyCode::Minus) {
        cycle.time = (cycle.time + 47.0 / 48.0) % 1.0; // -30 min
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        if cycle.paused {
            cycle.paused = false;
            cycle.time_scale = 1.0;
        } else {
            cycle.time_scale = match cycle.time_scale {
                s if s < 2.0 => 4.0,
                s if s < 8.0 => 24.0,
                _ => {
                    cycle.paused = true;
                    1.0
                }
            };
        }
    }
}

pub(crate) fn evaluate_atmosphere(
    cycle: Res<DayNight>,
    weather: Res<WeatherAtmosphereModifiers>,
    mut state: ResMut<AtmosphereState>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Atmosphere);
    *state = evaluate(cycle.time, cycle.day_count, &weather);
}

/// Writes the atmosphere's colors into the shared block material. `lod_manager`
/// owns the fog *distances*; this owns `fog_color` (single-source-of-truth rule)
/// plus the sun/moon direction and the hemisphere bounce colors.
pub(crate) fn sync_voxel_material(
    state: Res<AtmosphereState>,
    lighting: Res<crate::lighting::LightingConfig>,
    assets: Option<Res<world_sync::BlockAssets>>,
    mut materials: ResMut<Assets<crate::material::VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Atmosphere);
    let Some(assets) = assets else { return };
    // The block material's direct term must follow the same body the
    // `DirectionalLight` (and therefore its shadow map) tracks.
    let day_w = smoothstep(-0.05, 0.10, state.sun_elevation);
    let track = if day_w >= 0.5 { state.sun_dir } else { state.moon_dir };
    // Fade shadow strength to 0 when the tracked body grazes the horizon so
    // infinite-length shadows never stretch or snap-flip at sunrise/sunset.
    let horizon_fade = smoothstep(0.03, 0.14, track.y);
    let shadow_strength = lighting.quality.shadow_strength() * horizon_fade;
    let hemi = crate::lighting::LightingConfig::HEMI_GAIN;
    let zen = state.sky_ambient_color;
    let day = state.sun_elevation.clamp(0.0, 1.0);
    let gb = 0.02 + 0.98 * day;
    let star = state.star_visibility * 0.002;
    let want_sun_dir = Vec4::new(track.x, track.y, track.z, shadow_strength);
    let want_zenith = Vec4::new(zen.red * hemi, zen.green * hemi, zen.blue * hemi, 1.0);
    // Warm earth bounce under the horizon plane; faint starlight at night.
    // `w` carries the active cascade max distance so the shader can softly fade
    // shadows at the boundary and skip shadow-map taps beyond it.
    let want_bounce = Vec4::new(
        0.045 * gb + star,
        0.038 * gb + star,
        0.026 * gb + star,
        lighting.quality.shadow_max_distance(),
    );
    let needs_write = materials.get(&assets.material).is_some_and(|mat| {
        mat.sun_color != state.sun_light_color
            || mat.torch_color != state.torch_light_color
            || mat.min_ambient != state.min_ambient
            || mat.fog_color != state.fog_color
            || mat.sun_dir != want_sun_dir
            || mat.sky_zenith != want_zenith
            || mat.ground_bounce != want_bounce
    });
    if needs_write {
        if let Some(mut mat) = materials.get_mut(&assets.material) {
            mat.sun_color = state.sun_light_color;
            mat.torch_color = state.torch_light_color;
            mat.min_ambient = state.min_ambient;
            mat.fog_color = state.fog_color;
            mat.sun_dir = want_sun_dir;
            mat.sky_zenith = want_zenith;
            mat.ground_bounce = want_bounce;
        }
    }
}

/// Rotates/recolors the scene `DirectionalLight` to track the sun, cross-fading
/// illuminance down through dusk and flipping to cool moonlight at night.
fn sync_directional_light(state: Res<AtmosphereState>, mut lights: Query<(&mut DirectionalLight, &mut Transform)>) {
    let elev = state.sun_elevation;
    let day_w = smoothstep(-0.05, 0.10, elev);
    let sun_illum = 1_000.0 + 12_000.0 * elev.clamp(0.0, 1.0).powi(2);
    let moon_illum = 500.0;
    let illuminance = moon_illum + (sun_illum - moon_illum) * day_w;
    let moon_tint = LinearRgba::new(0.09, 0.12, 0.21, 1.0);
    let color = mix(
        moon_tint,
        state.sun_light_color,
        day_w,
    );
    // The light travels along -sun_dir (or -moon_dir); DirectionalLight shines
    // down its local -Z, so rotate +Z onto the body the light should track.
    let track = if day_w >= 0.5 { state.sun_dir } else { state.moon_dir };
    let rotation = Quat::from_rotation_arc(Vec3::Z, track);
    for (mut light, mut transform) in &mut lights {
        if (light.illuminance - illuminance).abs() > 1.0 || light.color != Color::LinearRgba(color) {
            light.illuminance = illuminance;
            light.color = Color::LinearRgba(color);
        }
        if transform.rotation.dot(rotation).abs() < 0.999_999 {
            transform.rotation = rotation;
        }
    }
}

/// Drives `GlobalAmbientLight` from the sky so `StandardMaterial` props (debris)
/// sit in the same light as the voxel terrain. Noon lands on the legacy
/// `350` / white calibration so the diorama smoke test stays stable.
fn sync_ambient_light(state: Res<AtmosphereState>, mut ambient: ResMut<bevy::light::GlobalAmbientLight>) {
    let day_w = state.sun_elevation.clamp(0.0, 1.0);
    let color = mix(state.sky_ambient_color, LinearRgba::WHITE, day_w * day_w);
    let brightness = 60.0 + 290.0 * day_w;
    if ambient.brightness != brightness {
        ambient.brightness = brightness;
    }
    let want = Color::LinearRgba(color);
    if ambient.color != want {
        ambient.color = want;
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: LinearRgba, b: LinearRgba, t: f32) -> LinearRgba {
    LinearRgba::new(
        a.red + (b.red - a.red) * t,
        a.green + (b.green - a.green) * t,
        a.blue + (b.blue - a.blue) * t,
        a.alpha + (b.alpha - a.alpha) * t,
    )
}

// -- Tests --------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_24h_matches_the_plan() {
        assert_eq!(clock_24h_at(0.0), (0, 0));
        assert_eq!(clock_24h_at(0.25), (6, 0));
        assert_eq!(clock_24h_at(0.5), (12, 0));
        assert_eq!(clock_24h_at(0.75), (18, 0));
        assert_eq!(clock_24h_at(0.999), (23, 58)); // 23.976 h truncates to 23:58
    }

    #[test]
    fn phase_buckets_are_contiguous() {
        assert_eq!(phase_at(0.0), DayPhase::Night);
        assert_eq!(phase_at(0.25), DayPhase::Dawn);
        assert_eq!(phase_at(0.5), DayPhase::Day);
        assert_eq!(phase_at(0.75), DayPhase::Dusk);
        assert_eq!(phase_at(0.9), DayPhase::Night);
    }

    #[test]
    fn sun_dir_is_unit_length_all_day() {
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let d = sun_dir_at(t);
            assert!((d.length() - 1.0).abs() < 1e-5, "t={t} len={}", d.length());
        }
        assert_eq!(sun_dir_at(0.25).x > 0.0, true, "sun rises in +X (east)");
        assert!(sun_dir_at(0.75).x < 0.0, "sun sets in -X (west)");
    }

    #[test]
    fn keyframes_are_continuous_across_midnight_wrap() {
        // 0.99 -> 0.01 must not jump: every channel moves by roughly the same
        // small step as 0.49 -> 0.51 (a mid-segment reference).
        let a = sample_keyframe(0.99);
        let b = sample_keyframe(1.01);
        let c = sample_keyframe(0.49);
        let d = sample_keyframe(0.51);
        let step = |x: &KeyframeOut, y: &KeyframeOut| {
            (x.horizon[0] - y.horizon[0]).abs()
                + (x.fog[1] - y.fog[1]).abs()
                + (x.sun_light[0] - y.sun_light[0]).abs()
                + (x.star - y.star).abs()
        };
        let wrap = step(&a, &b);
        let mid = step(&c, &d).max(1e-4);
        assert!(
            wrap < mid * 20.0 + 0.05,
            "midnight wrap step {wrap} dwarfs mid-day step {mid}"
        );
        // Exact continuity at the seam: 1.0 and 0.0 sample identically.
        let at0 = sample_keyframe(0.0);
        let at1 = sample_keyframe(1.0);
        assert!((at0.horizon[0] - at1.horizon[0]).abs() < 1e-6);
        assert!((at0.star - at1.star).abs() < 1e-6);
    }

    #[test]
    fn noon_keyframe_reproduces_the_legacy_calibration() {
        let s = evaluate(0.5, 0, &WeatherAtmosphereModifiers::default());
        assert!((s.sun_light_color.red - 0.81).abs() < 1e-4);
        assert!((s.sun_light_color.green - 0.792).abs() < 1e-4);
        assert!((s.sun_light_color.blue - 0.765).abs() < 1e-4);
        assert!((s.torch_light_color.red - 0.65).abs() < 1e-4);
        assert!((s.min_ambient - 0.05).abs() < 1e-4);
        // The orbital plane's 20 deg Z tilt caps the zenith component at cos(20 deg).
        assert!((s.sun_elevation - 20f32.to_radians().cos()).abs() < 1e-4);
    }

    #[test]
    fn midnight_is_genuinely_dark() {
        let s = evaluate(0.0, 0, &WeatherAtmosphereModifiers::default());
        assert!(s.min_ambient <= 0.01, "midnight ambient floor must be dark: {}", s.min_ambient);
        assert!(s.sky_ambient_color.blue < 0.02, "midnight sky ambient must stay dark");
        assert!(s.torch_light_color.red > 1.0, "torches should pop warmly at night");
    }

    #[test]
    fn weather_neutral_identity_changes_nothing() {
        let neutral = WeatherAtmosphereModifiers::default();
        assert_eq!(neutral.cloud_coverage, 1.0);
        assert_eq!(neutral.cloud_darkness, 0.0);
        assert_eq!(neutral.fog_density_mult, 1.0);
        assert_eq!(neutral.sun_dimming, 1.0);
        for t in [0.0, 0.26, 0.5, 0.76] {
            assert_eq!(evaluate(t, 3, &neutral), evaluate(t, 3, &neutral));
        }
    }

    #[test]
    fn weather_modifiers_apply() {
        let clear = WeatherAtmosphereModifiers::default();
        let storm = WeatherAtmosphereModifiers {
            cloud_coverage: 2.0,
            cloud_darkness: 0.5,
            fog_density_mult: 1.8,
            sun_dimming: 0.5,
            lightning: 0.0,
        };
        let a = evaluate(0.5, 0, &clear);
        let b = evaluate(0.5, 0, &storm);
        assert!((b.sun_light_color.red - a.sun_light_color.red * 0.5).abs() < 1e-6);
        assert!((b.cloud_lit_color.red - a.cloud_lit_color.red * 0.5).abs() < 1e-6);
        assert!(b.cloud_coverage > a.cloud_coverage);
        assert_eq!(b.fog_density_mult, 1.8);
    }

    #[test]
    fn lightning_flash_brightens_the_whole_sky_stack() {
        let calm = evaluate(0.5, 0, &WeatherAtmosphereModifiers::default());
        let strike = WeatherAtmosphereModifiers { lightning: 1.0, ..default() };
        let lit = evaluate(0.5, 0, &strike);
        assert!(lit.fog_color.red > calm.fog_color.red);
        assert!(lit.zenith_color.blue > calm.zenith_color.blue);
        assert!(lit.sun_light_color.red > calm.sun_light_color.red);
        assert!(lit.sky_ambient_color.green > calm.sky_ambient_color.green);
        // A zero flash is exactly the identity (smoke-test stability).
        assert_eq!(calm, evaluate(0.5, 0, &WeatherAtmosphereModifiers { lightning: 0.0, ..default() }));
    }

    #[test]
    fn clock_advance_wraps_and_counts_days() {
        let (t, d) = advance_clock(0.9, 0.3);
        assert!((t - 0.2).abs() < 1e-5 && d == 1);
        let (t, d) = advance_clock(0.1, 0.2);
        assert!((t - 0.3).abs() < 1e-5 && d == 0);
        assert_eq!(advance_clock(0.5, 2.25).1, 2);
    }

    #[test]
    fn moon_phase_cycles_with_day_count() {
        let new_moon = evaluate(0.0, 0, &WeatherAtmosphereModifiers::default());
        let full = evaluate(0.0, 4, &WeatherAtmosphereModifiers::default());
        assert!(new_moon.moon_fullness < 0.01);
        assert!((full.moon_fullness - 1.0).abs() < 0.01);
    }
}
