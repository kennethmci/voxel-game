//! Cinematic lighting quality presets and their consumers — the settings-
//! screen seam for the whole post/shadow pipeline.
//!
//! [`LightingQuality`] carries every per-level knob (shadow cascades, shadow
//! map size, specular / micro-detail gains, bloom) as *data*; [`LightingConfig`]
//! holds the current level and the sync systems below push it into the scene as
//! plain components/uniforms, so switching a level at runtime needs no
//! recompile. `--lighting-quality low|medium|high` is the interim CLI surface.
//!
//! Ownership split (single-source-of-truth rule, see `atmosphere.rs`):
//! * this module owns the shadow *machinery* (`shadow_maps_enabled`,
//!   `CascadeShadowConfig`, shadow biases, `DirectionalLightShadowMap` size,
//!   the `Bloom` component) and the material's `params1` gain vector;
//! * `atmosphere.rs` keeps owning every *color* plus `sun_dir` (it reads
//!   [`LightingQuality::shadow_strength`] to fill `sun_dir.w`).

use bevy::light::{
    CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLightShadowMap,
};
use bevy::post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::prelude::*;

use crate::material::VoxelLightMaterial;
use crate::world_sync::BlockAssets;

/// Shadow-caster LOD cutoff: chunk rings at or above this `LodLevel` skip the
/// shadow map entirely (they still *receive* shadows and aerial perspective).
/// Including Lod2 (very low-poly 4x4 macro-cells) lets distant mountains cast
/// long sunrise/sunset shadows into the valley without cutting off at Lod1.
pub const SHADOW_CASTER_MAX_LOD: u8 = 2;

/// Lighting quality presets — the settings-screen seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightingQuality {
    /// No shadow maps, no bloom, no specular/micro-relief: the flat baked-GI
    /// look of earlier builds, cheapest possible fragment + shadow pass.
    Low,
    /// 3 cascades @ 2048, soft bloom, full specular and micro-relief.
    Medium,
    /// 4 cascades @ 2048, everything on (the reference look).
    High,
}

impl LightingQuality {
    /// Shadow cascades rendered per frame (0 disables the shadow machinery).
    pub fn shadow_cascades(self) -> usize {
        match self {
            Self::Low => 0,
            Self::Medium => 3,
            Self::High => 4,
        }
    }

    /// Directional shadow map atlas edge length in texels.
    pub fn shadow_map_size(self) -> usize {
        match self {
            Self::Low => 0,
            Self::Medium | Self::High => 2048,
        }
    }

    /// Far distance (world units) of the outermost shadow cascade. Extended so
    /// tall mountains cast long shadows across valleys without abrupt cutoffs.
    pub fn shadow_max_distance(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 450.0,
            Self::High => 750.0,
        }
    }

    /// Multiplier on the shadow-map sample (`0` = shader skips it entirely).
    pub fn shadow_strength(self) -> f32 {
        if self.shadow_cascades() == 0 {
            0.0
        } else {
            1.0
        }
    }

    /// GGX specular gain (`0` disables the highlight).
    pub fn specular(self) -> f32 {
        if self == Self::Low {
            0.0
        } else {
            1.0
        }
    }

    /// Normal-perturbation (micro-relief) gain (`0` keeps surfaces flat).
    pub fn micro_detail(self) -> f32 {
        if self == Self::Low {
            0.0
        } else {
            1.0
        }
    }

    /// Whether the HDR bloom post node is attached to cameras.
    pub fn bloom(self) -> bool {
        self != Self::Low
    }

    /// Subtle low-altitude ground fog density (`0` disables on Low).
    pub fn ground_fog_density(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.28,
            Self::High => 0.34,
        }
    }

    /// Volumetric shadow-map god-ray strength (`0` disables on Low).
    /// Encodes both on/off and quality tier (Medium = subtle 6-step, High = 10-step).
    pub fn god_ray_strength(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.22,
            Self::High => 0.30,
        }
    }

    /// Parse the `--lighting-quality low|medium|high` CLI value.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Holds the current lighting quality; written by the CLI now and the
/// settings screen later.
#[derive(Resource, Clone, Debug)]
pub struct LightingConfig {
    pub quality: LightingQuality,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self { quality: LightingQuality::Medium }
    }
}

impl LightingConfig {
    /// Direct-sun gain: calibrated with `HEMI_GAIN` and noon `min_ambient` so a
    /// fully sky-lit unoccluded top face at noon lands around ~0.75-0.85 linear
    /// (crisp daylight without blowing out bright grass or triggering bloom on
    /// matte terrain).
    pub const SUN_DIRECT_GAIN: f32 = 0.78;
    /// Hemisphere bounce scale applied to `sky_zenith` / `ground_bounce`.
    /// Keeps shadowed and backlit faces readable with strong sun-vs-shadow
    /// contrast (~3.5:1 at noon) instead of washing them out.
    pub const HEMI_GAIN: f32 = 0.34;
    /// Height-exponential mist falloff (1/world-unit above `MIST_BASE_Y`).
    pub const FOG_HEIGHT_FALLOFF: f32 = 0.006;
    /// World Y the valley mist is densest at; above it haze thins exponentially.
    pub const MIST_BASE_Y: f32 = 24.0;
    /// Forward Mie in-scatter strength toward the sun/moon.
    pub const MIE_STRENGTH: f32 = 0.18;
    /// HDR emissive multiplier (lantern/glowstone albedo x this feeds bloom).
    pub const EMISSIVE_BOOST: f32 = 3.0;
    /// Weather wetness hook `0..1` (written by `plan-rain-weather.md`).
    pub const WETNESS: f32 = 0.0;
}

/// Soft physical bloom: HDR threshold just above 1.0 so only emissive
/// voxels, specular glints and the sun disc glow; additive composite because
/// the prefilter is non-energy-conserving.
fn cinematic_bloom() -> Bloom {
    Bloom {
        intensity: 0.12,
        low_frequency_boost: 0.6,
        high_pass_frequency: 1.0,
        prefilter: BloomPrefilter { threshold: 1.05, threshold_softness: 0.35 },
        composite_mode: BloomCompositeMode::Additive,
        ..default()
    }
}

/// Installs the quality resource and its sync systems. Called from
/// `world_sync::build` so every mode (interactive + both smoke tests) gets it.
pub fn build(app: &mut App) {
    app.init_resource::<LightingConfig>().add_systems(
        Update,
        (sync_shadow_setup, sync_bloom, sync_material_gains).chain(),
    );
}

/// Pushes the quality's shadow machinery onto every directional light and the
/// global shadow map: cascade count/extent, biases, and the on/off switch.
/// Voxel shadow acne is fought with a small depth bias and a modest normal
/// bias (coplanar voxel faces self-shadow cleanly at these values).
fn sync_shadow_setup(
    config: Res<LightingConfig>,
    mut lights: Query<(&mut DirectionalLight, &mut CascadeShadowConfig)>,
    mut shadow_map: ResMut<DirectionalLightShadowMap>,
    mut applied: Local<Option<LightingQuality>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Lighting);
    let q = config.quality;
    if *applied == Some(q) {
        return;
    }
    *applied = Some(q);
    shadow_map.size = q.shadow_map_size().max(1024);
    // `Low` disables `shadow_maps_enabled` per light, so the (still attached)
    // cascade config is inert; `max(1)` keeps the builder's assert happy.
    let cascade = CascadeShadowConfigBuilder {
        num_cascades: q.shadow_cascades().max(1),
        minimum_distance: 0.2,
        first_cascade_far_bound: 28.0,
        maximum_distance: q.shadow_max_distance().max(100.0),
        overlap_proportion: 0.2,
    }
    .build();
    for (mut light, mut light_cascades) in &mut lights {
        light.shadow_maps_enabled = q.shadow_cascades() > 0;
        light.shadow_depth_bias = 0.025;
        light.shadow_normal_bias = 0.55;
        *light_cascades = cascade.clone();
    }
}

/// Attaches/removes the bloom component on every 3D camera per quality.
fn sync_bloom(
    config: Res<LightingConfig>,
    mut commands: Commands,
    cameras: Query<(Entity, Option<&Bloom>), With<Camera3d>>,
    mut applied: Local<Option<LightingQuality>>,
) {
    let q = config.quality;
    if *applied == Some(q) {
        return;
    }
    *applied = Some(q);
    for (entity, bloom) in &cameras {
        match (q.bloom(), bloom) {
            (true, None) => {
                commands.entity(entity).insert(cinematic_bloom());
            }
            (false, Some(_)) => {
                commands.entity(entity).remove::<Bloom>();
            }
            _ => {}
        }
    }
}

/// Writes the quality gains into the block material's `params1` vector
/// (x = mist base Y, y = specular gain, z = micro-detail gain, w = sun gain)
/// and `params2.yzw` (y = ground fog density, z = ground fog base Y, w = god
/// ray strength; `params2.x` is owned by `weather.rs` for rain puddles).
/// Checks with `.get()` first so steady frames never trigger `AssetEvent::Modified`.
fn sync_material_gains(
    config: Res<LightingConfig>,
    water_cfg: Option<Res<crate::water::WaterConfig>>,
    assets: Option<Res<BlockAssets>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Lighting);
    let Some(assets) = assets else { return };
    let q = config.quality;
    let want1 = Vec4::new(
        LightingConfig::MIST_BASE_Y,
        q.specular(),
        q.micro_detail(),
        LightingConfig::SUN_DIRECT_GAIN,
    );
    let sea_y = water_cfg.map_or(0.0, |w| w.sea_level);
    let want2_y = q.ground_fog_density();
    let want2_z = sea_y + 3.0;
    let want2_w = q.god_ray_strength();
    if materials.get(&assets.material).is_none_or(|m| {
        m.params1 == want1
            && m.params2.y == want2_y
            && m.params2.z == want2_z
            && m.params2.w == want2_w
    }) {
        return;
    }
    if let Some(mut mat) = materials.get_mut(&assets.material) {
        mat.params1 = want1;
        mat.params2.y = want2_y;
        mat.params2.z = want2_z;
        mat.params2.w = want2_w;
    }
}
