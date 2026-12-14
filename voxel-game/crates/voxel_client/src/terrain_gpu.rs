//! GPU-driven CDLOD 1km × 1km island terrain renderer.
//!
//! Replaces chunk-based terrain streaming, Surface Nets meshing, and CPU LOD
//! rings with a single pre-baked `1025 × 1025` `R32Float` heightmap +
//! `Rgba8Unorm` normal/AO texture and a reusable pool of `32 × 32` quadtree
//! patches displaced and morphed entirely on the GPU.

use std::sync::Arc;

use bevy::{
    camera::visibility::NoFrustumCulling,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, SpecializedMeshPipelineError,
        TextureDimension, TextureFormat,
    },
    shader::ShaderRef,
};
use voxel_core::heightmap::{
    QuadtreeBounds, TerrainHeightmap, CDLOD_MAX_LEVEL, HEIGHTMAP_DIM, TERRAIN_HALF,
};

use crate::material::VoxelLightMaterial;
use crate::world_sync::BlockAssets;

/// Shader asset path for GPU CDLOD terrain (relative to `crates/voxel_client/assets/`).
pub const TERRAIN_GPU_SHADER: &str = "shaders/terrain_gpu.wesl";
/// Matching vertex-displaced prepass shader (shadows + DepthPrepass).
pub const TERRAIN_GPU_PREPASS_SHADER: &str = "shaders/terrain_gpu_prepass.wesl";

/// Side dimension (in quads) of a single CDLOD patch mesh (`32 × 32`).
pub const PATCH_GRID_DIM: u32 = 32;

/// Distance fog band `(fog_start, fog_end)` tuned for the 1km × 1km island
/// surrounded by ocean so horizon water & terrain dissolve smoothly into sky.
#[inline]
pub fn fog_band() -> (f32, f32) {
    (420.0, 1100.0)
}

/// GPU terrain detail presets — the settings-screen seam (`--terrain-quality`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainDetailQuality {
    /// Tighter CDLOD switch range, triplanar blending without POM.
    Low,
    /// Balanced CDLOD switch range + 8-step POM up close (default).
    Medium,
    /// Extended CDLOD high-res range + 16-step POM up close.
    High,
}

impl TerrainDetailQuality {
    /// Base CDLOD switch distance at level 0 (meters; always `>= 96.0` to
    /// guarantee adjacent patches never differ by > 1 LOD level).
    pub const fn base_range(self) -> f32 {
        match self {
            Self::Low => 96.0,
            Self::Medium => 128.0,
            Self::High => 192.0,
        }
    }

    /// Parallax Occlusion Mapping raymarch steps (`0` disables POM).
    pub const fn pom_steps(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 8.0,
            Self::High => 16.0,
        }
    }

    /// Parallax depth in UV units for POM relief.
    pub const fn pom_depth(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.045,
            Self::High => 0.065,
        }
    }

    /// Parse `--terrain-quality low|medium|high`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

/// Runtime settings resource for GPU terrain detail (settings-screen seam).
#[derive(Resource, Clone, Debug)]
pub struct TerrainDetailConfig {
    pub quality: TerrainDetailQuality,
}

impl Default for TerrainDetailConfig {
    fn default() -> Self {
        Self { quality: TerrainDetailQuality::Medium }
    }
}

/// CPU + GPU representation of the baked 1km × 1km island terrain.
#[derive(Resource)]
pub struct TerrainWorld {
    pub heightmap: Arc<TerrainHeightmap>,
    pub quadtree: QuadtreeBounds,
    pub height_tex: Handle<Image>,
    pub normal_ao_tex: Handle<Image>,
    pub material: Handle<TerrainGpuMaterial>,
}

/// Reusable pool of CDLOD patch entities updated every frame from the quadtree.
#[derive(Resource)]
pub(crate) struct TerrainPatchPool {
    patch_mesh: Handle<Mesh>,
    entities: Vec<Entity>,
}

/// GPU-driven CDLOD terrain material. All uniforms merge into binding 0; field
/// order must match `TerrainGpuMaterial` in `terrain_gpu.wesl` and
/// `terrain_gpu_prepass.wesl` identically.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct TerrainGpuMaterial {
    #[uniform(0)]
    pub sun_color: LinearRgba,
    #[uniform(0)]
    pub torch_color: LinearRgba,
    #[uniform(0)]
    pub min_ambient: f32,
    #[uniform(0)]
    pub fog_start: f32,
    #[uniform(0)]
    pub fog_end: f32,
    #[uniform(0)]
    pub fog_color: LinearRgba,
    #[uniform(0)]
    pub detail_fade_start: f32,
    #[uniform(0)]
    pub detail_fade_end: f32,
    #[uniform(0)]
    pub cloud_sun: Vec4,
    #[uniform(0)]
    pub cloud_wind: Vec4,
    #[uniform(0)]
    pub sun_dir: Vec4,
    #[uniform(0)]
    pub sky_zenith: Vec4,
    #[uniform(0)]
    pub ground_bounce: Vec4,
    #[uniform(0)]
    pub params0: Vec4,
    #[uniform(0)]
    pub params1: Vec4,
    #[uniform(0)]
    pub params2: Vec4,
    #[uniform(0)]
    pub terrain_params: Vec4,
    /// xyz = camera world pos, w = CDLOD base_range.
    #[uniform(0)]
    pub cam_pos: Vec4,
    /// x = TERRAIN_HALF (512), y = HEIGHTMAP_DIM (1025), z = sea_level, w = snow_line_y.
    #[uniform(0)]
    pub map_params: Vec4,
    /// x = PATCH_GRID_DIM (32), y = CDLOD_MAX_LEVEL (5), zw = unused.
    #[uniform(0)]
    pub cdlod_params: Vec4,
    #[texture(1)]
    pub height_tex: Handle<Image>,
    #[texture(2)]
    #[sampler(3)]
    pub normal_ao_tex: Handle<Image>,
    #[texture(4, dimension = "2d_array")]
    #[sampler(5)]
    pub block_atlas: Handle<Image>,
    #[texture(6)]
    #[sampler(7)]
    pub cloud_noise: Handle<Image>,
    #[texture(8, dimension = "2d_array")]
    #[sampler(9)]
    pub block_pbr_atlas: Handle<Image>,
}

impl Material for TerrainGpuMaterial {
    fn vertex_shader() -> ShaderRef {
        TERRAIN_GPU_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        TERRAIN_GPU_SHADER.into()
    }

    fn enable_prepass() -> bool {
        true
    }

    fn enable_shadows() -> bool {
        true
    }

    fn prepass_vertex_shader() -> ShaderRef {
        TERRAIN_GPU_PREPASS_SHADER.into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        Ok(())
    }
}

/// Builds a flat `[0, 1]²` unit grid mesh with `n × n` quads and `+Y` CCW
/// triangles matching CDLOD morphing diagonals.
fn build_patch_grid_mesh(n: u32) -> Mesh {
    let side = n + 1;
    let mut positions = Vec::with_capacity((side * side) as usize);
    let inv_n = 1.0 / n as f32;
    for iz in 0..side {
        let v = iz as f32 * inv_n;
        for ix in 0..side {
            let u = ix as f32 * inv_n;
            positions.push([u, 0.0, v]);
        }
    }
    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for iz in 0..n {
        for ix in 0..n {
            let v00 = iz * side + ix;
            let v10 = v00 + 1;
            let v01 = v00 + side;
            let v11 = v01 + 1;
            indices.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Installs the GPU-driven CDLOD terrain plugin, resources, and update systems.
pub fn build(app: &mut App, heightmap: Arc<TerrainHeightmap>) {
    app.add_plugins(MaterialPlugin::<TerrainGpuMaterial>::default())
        .init_resource::<TerrainDetailConfig>()
        .insert_resource(PendingTerrainInit { heightmap })
        .add_systems(
            Startup,
            setup_gpu_terrain.after(crate::world_sync::setup_block_assets),
        )
        .add_systems(
            Update,
            sync_terrain_fog.before(crate::atmosphere::sync_voxel_material),
        )
        .add_systems(
            Update,
            update_terrain_cdlod
                .after(crate::atmosphere::sync_voxel_material)
                .after(crate::player::apply_movement),
        );
}

#[derive(Resource)]
pub(crate) struct PendingTerrainInit {
    heightmap: Arc<TerrainHeightmap>,
}

pub(crate) fn setup_gpu_terrain(
    mut commands: Commands,
    init: Res<PendingTerrainInit>,
    assets: Res<BlockAssets>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut gpu_mats: ResMut<Assets<TerrainGpuMaterial>>,
    config: Res<TerrainDetailConfig>,
) {
    let hm = &init.heightmap;

    let mut height_img = Image::new_fill(
        Extent3d {
            width: HEIGHTMAP_DIM as u32,
            height: HEIGHTMAP_DIM as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::R32Float,
        default(),
    );
    height_img.data = Some(hm.pack_height_r32f_bytes());
    let height_tex = images.add(height_img);

    let mut na_img = Image::new_fill(
        Extent3d {
            width: HEIGHTMAP_DIM as u32,
            height: HEIGHTMAP_DIM as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[128, 255, 128, 255],
        TextureFormat::Rgba8Unorm,
        default(),
    );
    na_img.data = Some(hm.pack_normal_ao_rgba8());
    na_img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..ImageSamplerDescriptor::linear()
    });
    let normal_ao_tex = images.add(na_img);

    let b = block_mats.get(&assets.material).expect("block material exists");
    let mat = gpu_mats.add(TerrainGpuMaterial {
        sun_color: b.sun_color,
        torch_color: b.torch_color,
        min_ambient: b.min_ambient,
        fog_start: b.fog_start,
        fog_end: b.fog_end,
        fog_color: b.fog_color,
        detail_fade_start: b.detail_fade_start,
        detail_fade_end: b.detail_fade_end,
        cloud_sun: b.cloud_sun,
        cloud_wind: b.cloud_wind,
        sun_dir: b.sun_dir,
        sky_zenith: b.sky_zenith,
        ground_bounce: b.ground_bounce,
        params0: b.params0,
        params1: b.params1,
        params2: b.params2,
        terrain_params: Vec4::new(
            config.quality.pom_steps(),
            config.quality.pom_depth(),
            0.55,
            0.22,
        ),
        cam_pos: Vec4::new(0.0, 80.0, 0.0, config.quality.base_range()),
        map_params: Vec4::new(
            TERRAIN_HALF,
            HEIGHTMAP_DIM as f32,
            hm.sea_level,
            hm.snow_line_y,
        ),
        cdlod_params: Vec4::new(PATCH_GRID_DIM as f32, CDLOD_MAX_LEVEL as f32, 0.0, 0.0),
        height_tex: height_tex.clone(),
        normal_ao_tex: normal_ao_tex.clone(),
        block_atlas: b.block_atlas.clone(),
        cloud_noise: b.cloud_noise.clone(),
        block_pbr_atlas: b.block_pbr_atlas.clone(),
    });

    let quadtree = QuadtreeBounds::from_heightmap(hm);
    commands.insert_resource(TerrainWorld {
        heightmap: hm.clone(),
        quadtree,
        height_tex,
        normal_ao_tex,
        material: mat,
    });
    commands.insert_resource(TerrainPatchPool {
        patch_mesh: meshes.add(build_patch_grid_mesh(PATCH_GRID_DIM)),
        entities: Vec::new(),
    });
    commands.remove_resource::<PendingTerrainInit>();
}

/// Pushes distance fog & detail-fade distances into `VoxelLightMaterial`
/// (unless underwater, where `water::sync_underwater_fog` owns the fog).
pub(crate) fn sync_terrain_fog(
    assets: Option<Res<BlockAssets>>,
    underwater: Option<Res<crate::water::UnderwaterState>>,
    weather: Option<Res<crate::weather::WeatherState>>,
    mut materials: ResMut<Assets<VoxelLightMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::TerrainCdlod);
    let Some(assets) = assets else { return };
    if underwater.as_deref().is_some_and(|u| u.eyes_submerged) {
        return;
    }
    let density = weather
        .as_deref()
        .map(|w| w.fog_density_mult.max(0.05))
        .unwrap_or(1.0);
    let (base_start, base_end) = fog_band();
    let want_fog_start = base_start / density;
    let want_fog_end = base_end / density;
    let want_detail_start = 50.0;
    let want_detail_end = 180.0;
    if materials.get(&assets.material).is_some_and(|m| {
        m.fog_start == want_fog_start
            && m.fog_end == want_fog_end
            && m.detail_fade_start == want_detail_start
            && m.detail_fade_end == want_detail_end
    }) {
        return;
    }
    if let Some(mut mat) = materials.get_mut(&assets.material) {
        mat.fog_start = want_fog_start;
        mat.fog_end = want_fog_end;
        mat.detail_fade_start = want_detail_start;
        mat.detail_fade_end = want_detail_end;
    }
}

/// Selects CDLOD quadtree patches around the active 3D camera, updates the
/// pooled patch entities + tight culling AABBs, and syncs GPU uniforms.
pub(crate) fn update_terrain_cdlod(
    mut commands: Commands,
    config: Res<TerrainDetailConfig>,
    terrain: Option<Res<TerrainWorld>>,
    mut pool: Option<ResMut<TerrainPatchPool>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut patches_q: Query<(&mut Transform, &mut Visibility)>,
    block_assets: Option<Res<BlockAssets>>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut gpu_mats: ResMut<Assets<TerrainGpuMaterial>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::TerrainCdlod);
    let (Some(terrain), Some(ref mut pool)) = (terrain, pool.as_deref_mut()) else {
        return;
    };
    let Ok(cam) = cameras.single() else { return };
    let cam_pos = cam.translation();
    let base_range = config.quality.base_range();

    let patches = terrain.heightmap.select_cdlod_patches(
        &terrain.quadtree,
        Vec2::new(cam_pos.x, cam_pos.z),
        base_range,
    );

    let existing = pool.entities.len();
    for (i, &entity) in pool.entities.iter().enumerate() {
        if let Ok((mut tf, mut vis)) = patches_q.get_mut(entity) {
            if let Some(p) = patches.get(i) {
                let level_y = p.level as f32;
                *tf = Transform::from_xyz(p.origin_x, level_y, p.origin_z)
                    .with_scale(Vec3::new(p.size, 1.0, p.size));
                *vis = Visibility::Inherited;
            } else {
                *vis = Visibility::Hidden;
            }
        }
    }
    // Spawn any newly needed pool entities directly with their Frame-1 patch data.
    for p in patches.iter().skip(existing) {
        let level_y = p.level as f32;
        let e = commands
            .spawn((
                Mesh3d(pool.patch_mesh.clone()),
                MeshMaterial3d(terrain.material.clone()),
                Transform::from_xyz(p.origin_x, level_y, p.origin_z)
                    .with_scale(Vec3::new(p.size, 1.0, p.size)),
                NoFrustumCulling,
                Visibility::Inherited,
            ))
            .id();
        pool.entities.push(e);
    }

    let Some(b) = block_assets
        .as_ref()
        .and_then(|ba| block_mats.get(&ba.material))
    else {
        return;
    };
    let want_tp = Vec4::new(
        config.quality.pom_steps(),
        config.quality.pom_depth(),
        0.55,
        0.22,
    );
    let want_cam = Vec4::new(cam_pos.x, cam_pos.y, cam_pos.z, base_range);

    let unchanged = gpu_mats.get(&terrain.material).is_some_and(|s| {
        s.sun_color == b.sun_color
            && s.torch_color == b.torch_color
            && s.min_ambient == b.min_ambient
            && s.fog_start == b.fog_start
            && s.fog_end == b.fog_end
            && s.fog_color == b.fog_color
            && s.detail_fade_start == b.detail_fade_start
            && s.detail_fade_end == b.detail_fade_end
            && s.cloud_sun == b.cloud_sun
            && s.cloud_wind == b.cloud_wind
            && s.sun_dir == b.sun_dir
            && s.sky_zenith == b.sky_zenith
            && s.ground_bounce == b.ground_bounce
            && s.params0 == b.params0
            && s.params1 == b.params1
            && s.params2 == b.params2
            && s.terrain_params == want_tp
            && s.cam_pos == want_cam
    });
    if unchanged {
        return;
    }
    if let Some(mut s) = gpu_mats.get_mut(&terrain.material) {
        s.sun_color = b.sun_color;
        s.torch_color = b.torch_color;
        s.min_ambient = b.min_ambient;
        s.fog_start = b.fog_start;
        s.fog_end = b.fog_end;
        s.fog_color = b.fog_color;
        s.detail_fade_start = b.detail_fade_start;
        s.detail_fade_end = b.detail_fade_end;
        s.cloud_sun = b.cloud_sun;
        s.cloud_wind = b.cloud_wind;
        s.sun_dir = b.sun_dir;
        s.sky_zenith = b.sky_zenith;
        s.ground_bounce = b.ground_bounce;
        s.params0 = b.params0;
        s.params1 = b.params1;
        s.params2 = b.params2;
        s.terrain_params = want_tp;
        s.cam_pos = want_cam;
    }
}
