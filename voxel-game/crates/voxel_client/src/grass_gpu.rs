//! GPU-driven camera-following grass tufts (`1` draw call, `0.00 ms` CPU).
//!
//! Spawns a single static crossed-quad grid centered around the camera in the
//! vertex shader (`grass_gpu.wesl`), sampling `TerrainWorld`'s `height_tex` and
//! `normal_ao_tex` directly on the GPU. Rebuilds the static grid mesh only when
//! `VegConfig::quality` changes at runtime.

use bevy::{
    camera::visibility::NoFrustumCulling,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use voxel_core::heightmap::{HEIGHTMAP_DIM, TERRAIN_HALF};
use voxel_core::vegetation::VegQuality;

use crate::atmosphere::AtmosphereState;
use crate::material::VoxelLightMaterial;
use crate::terrain_gpu::TerrainWorld;
use crate::vegetation_manager::{VegAssets, VegConfig};
use crate::world_sync::BlockAssets;

/// Shader asset path for GPU grass.
pub const GRASS_GPU_SHADER: &str = "shaders/grass_gpu.wesl";

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct GpuGrassMaterial {
    #[uniform(0)]
    pub sun_color: LinearRgba,
    #[uniform(0)]
    pub fog_color: LinearRgba,
    #[uniform(0)]
    pub sun_dir: Vec4,
    #[uniform(0)]
    pub sky_zenith: Vec4,
    #[uniform(0)]
    pub ground_bounce: Vec4,
    /// xyz = camera world pos, w = elapsed seconds.
    #[uniform(0)]
    pub cam_pos: Vec4,
    /// xy = wind dir XZ, z = wind strength, w = min_ambient.
    #[uniform(0)]
    pub wind: Vec4,
    /// x = fog_start, y = fog_end, z = ground_fog_density, w = ground_fog_base_y.
    #[uniform(0)]
    pub fog_params: Vec4,
    /// x = spacing, y = radius, z = density, w = wetness.
    #[uniform(0)]
    pub grass_params: Vec4,
    /// x = TERRAIN_HALF, y = HEIGHTMAP_DIM, z = sea_level, w = snow_line_y.
    #[uniform(0)]
    pub map_params: Vec4,
    #[uniform(0)]
    pub cloud_sun: Vec4,
    #[uniform(0)]
    pub cloud_wind: Vec4,
    #[uniform(0)]
    pub params0: Vec4,
    #[texture(1)]
    pub height_tex: Handle<Image>,
    #[texture(2)]
    #[sampler(3)]
    pub normal_ao_tex: Handle<Image>,
    #[texture(4, dimension = "2d_array")]
    #[sampler(5)]
    pub veg_sprites: Handle<Image>,
    #[texture(6)]
    #[sampler(7)]
    pub cloud_noise: Handle<Image>,
}

impl Material for GpuGrassMaterial {
    fn vertex_shader() -> ShaderRef {
        GRASS_GPU_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        GRASS_GPU_SHADER.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Mask(0.5)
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
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

#[derive(Resource)]
struct GpuGrassAssets {
    material: Handle<GpuGrassMaterial>,
}

#[derive(Component)]
struct GpuGrassEntity;

/// Installs the GPU grass plugin and systems.
pub fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<GpuGrassMaterial>::default())
        .add_systems(
            Startup,
            setup_gpu_grass
                .after(crate::terrain_gpu::setup_gpu_terrain)
                .after(crate::vegetation_manager::setup_veg_assets),
        )
        .add_systems(
            Update,
            sync_gpu_grass
                .after(crate::atmosphere::sync_voxel_material)
                .after(crate::terrain_gpu::update_terrain_cdlod),
        );
}

fn build_grass_grid_mesh(quality: VegQuality) -> Mesh {
    let spacing = quality.grass_spacing();
    let radius = quality.grass_radius();
    let half_cells = (radius / spacing).ceil() as i32;
    let r_cells_sq = ((radius / spacing) + 1.0) * ((radius / spacing) + 1.0);

    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut infos = Vec::new();
    let mut indices = Vec::new();

    for iz in -half_cells..=half_cells {
        for ix in -half_cells..=half_cells {
            let d2 = (ix * ix + iz * iz) as f32;
            if d2 > r_cells_sq {
                continue;
            }
            let cx = ix as f32;
            let cz = iz as f32;
            // Two crossed quads per tuft cell.
            let quads = [
                ([-0.46, 0.0, 0.0], [0.46, 0.0, 0.0], [0.46, 0.92, 0.0], [-0.46, 0.92, 0.0]),
                ([0.0, 0.0, -0.46], [0.0, 0.0, 0.46], [0.0, 0.92, 0.46], [0.0, 0.92, -0.46]),
            ];
            for (p0, p1, p2, p3) in quads {
                let base = positions.len() as u32;
                positions.extend_from_slice(&[p0, p1, p2, p3]);
                uvs.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
                infos.extend_from_slice(&[
                    [cx, cz, 0.0, 0.0],
                    [cx, cz, 0.0, 0.0],
                    [cx, cz, 1.0, 0.0],
                    [cx, cz, 1.0, 0.0],
                ]);
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, infos);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn setup_gpu_grass(
    mut commands: Commands,
    terrain: Option<Res<TerrainWorld>>,
    veg_assets: Option<Res<VegAssets>>,
    veg_cfg: Res<VegConfig>,
    block_assets: Option<Res<BlockAssets>>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut grass_mats: ResMut<Assets<GpuGrassMaterial>>,
) {
    let (Some(terrain), Some(veg_assets), Some(ba)) = (terrain, veg_assets, block_assets) else {
        return;
    };
    let Some(b) = block_mats.get(&ba.material) else { return };
    let q = veg_cfg.quality;
    let hm = &terrain.heightmap;

    let mat = grass_mats.add(GpuGrassMaterial {
        sun_color: b.sun_color,
        fog_color: b.fog_color,
        sun_dir: b.sun_dir,
        sky_zenith: b.sky_zenith,
        ground_bounce: b.ground_bounce,
        cam_pos: Vec4::ZERO,
        wind: Vec4::new(1.0, 0.0, 0.15, b.min_ambient),
        fog_params: Vec4::new(b.fog_start, b.fog_end, b.params2.y, b.params2.z),
        grass_params: Vec4::new(q.grass_spacing(), q.grass_radius(), q.grass_density(), b.params0.z),
        map_params: Vec4::new(TERRAIN_HALF, HEIGHTMAP_DIM as f32, hm.sea_level, hm.snow_line_y),
        cloud_sun: b.cloud_sun,
        cloud_wind: b.cloud_wind,
        params0: Vec4::new(b.params0.x, b.params1.x, b.params0.y, b.params1.w),
        height_tex: terrain.height_tex.clone(),
        normal_ao_tex: terrain.normal_ao_tex.clone(),
        veg_sprites: veg_assets.sprites.clone(),
        cloud_noise: b.cloud_noise.clone(),
    });

    commands.insert_resource(GpuGrassAssets { material: mat.clone() });
    commands.spawn((
        GpuGrassEntity,
        Mesh3d(meshes.add(build_grass_grid_mesh(q))),
        MeshMaterial3d(mat),
        Transform::default(),
        NoFrustumCulling,
        bevy::light::NotShadowCaster,
    ));
}

fn sync_gpu_grass(
    time: Res<Time>,
    atmos: Res<AtmosphereState>,
    weather: Option<Res<crate::weather::WeatherState>>,
    veg_cfg: Res<VegConfig>,
    terrain: Option<Res<TerrainWorld>>,
    grass_assets: Option<Res<GpuGrassAssets>>,
    block_assets: Option<Res<BlockAssets>>,
    block_mats: Res<Assets<VoxelLightMaterial>>,
    mut grass_mats: ResMut<Assets<GpuGrassMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut grass_q: Query<(&mut Transform, &mut Mesh3d), With<GpuGrassEntity>>,
    mut applied_quality: Local<Option<VegQuality>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::GrassGpu);
    let (Some(terrain), Some(ga), Some(ba)) = (terrain, grass_assets, block_assets) else {
        return;
    };
    let Some(b) = block_mats.get(&ba.material) else { return };
    let Ok(cam) = cameras.single() else { return };
    let cam_pos = cam.translation();

    let q = veg_cfg.quality;
    if *applied_quality != Some(q) {
        *applied_quality = Some(q);
        let new_mesh = meshes.add(build_grass_grid_mesh(q));
        for (_, mut m) in &mut grass_q {
            m.0 = new_mesh.clone();
        }
    }
    for (mut tf, _) in &mut grass_q {
        tf.translation = cam_pos;
    }

    let (wind_strength, wind_dir) = match weather.as_ref() {
        Some(w) => (w.wind_strength.clamp(0.0, 1.0), w.wind_dir),
        None => (0.15, Vec2::new(1.0, 0.35).normalize()),
    };

    let Some(mut mat) = grass_mats.get_mut(&ga.material) else { return };
    let hm = &terrain.heightmap;
    let want = GpuGrassMaterial {
        sun_color: b.sun_color,
        fog_color: atmos.fog_color,
        sun_dir: b.sun_dir,
        sky_zenith: b.sky_zenith,
        ground_bounce: b.ground_bounce,
        cam_pos: Vec4::new(cam_pos.x, cam_pos.y, cam_pos.z, time.elapsed_secs() % 10_000.0),
        wind: Vec4::new(wind_dir.x, wind_dir.y, wind_strength, b.min_ambient),
        fog_params: Vec4::new(b.fog_start, b.fog_end, b.params2.y, b.params2.z),
        grass_params: Vec4::new(q.grass_spacing(), q.grass_radius(), q.grass_density(), b.params0.z),
        map_params: Vec4::new(TERRAIN_HALF, HEIGHTMAP_DIM as f32, hm.sea_level, hm.snow_line_y),
        cloud_sun: b.cloud_sun,
        cloud_wind: b.cloud_wind,
        params0: Vec4::new(b.params0.x, b.params1.x, b.params0.y, b.params1.w),
        height_tex: mat.height_tex.clone(),
        normal_ao_tex: mat.normal_ao_tex.clone(),
        veg_sprites: mat.veg_sprites.clone(),
        cloud_noise: mat.cloud_noise.clone(),
    };
    if *mat != want {
        *mat = want;
    }
}
