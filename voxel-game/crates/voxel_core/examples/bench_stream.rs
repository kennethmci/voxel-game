//! Temporary streaming-cost benchmark: mimics what the client does per chunk
//! arrival (generate on worker, insert+relight + snapshot + mesh) and prints
//! per-stage timings.

use std::time::Instant;

use glam::IVec3;
use voxel_core::chunk::Chunk;
use voxel_core::mesher::{self, PaddedChunk};
use voxel_core::terrain::{TerrainConfig, TerrainGenerator};
use voxel_core::world::VoxelWorld;

fn main() {
    let gen = TerrainGenerator::new(TerrainConfig::default());
    let radius = 8i32;
    let y_max = gen.y_chunk_max();

    // Collect the same candidate set stream_terrain would request near spawn.
    let center = IVec3::ZERO;
    let mut coords: Vec<IVec3> = Vec::new();
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if !voxel_core::lod::in_lod_disk(center, IVec3::new(center.x + dx, 0, center.z + dz), radius) {
                continue;
            }
            let bound = gen.column_max_bound(center.x + dx, center.z + dz);
            let top_cy = (bound / 32).min(y_max);
            for cy in 0..=top_cy {
                coords.push(IVec3::new(center.x + dx, cy, center.z + dz));
            }
        }
    }
    println!("{} candidate chunks (y_max={y_max})", coords.len());

    let mut world = VoxelWorld::new();
    let mut t_gen = 0.0;
    let mut t_relight = 0.0;
    let mut t_snapshot = 0.0;
    let mut t_mesh = 0.0;
    let mut n = 0usize;

    let t_all = Instant::now();
    for coord in coords {
        let t = Instant::now();
        let Some(cells) = gen.generate_chunk_cells(coord) else { continue };
        t_gen += t.elapsed().as_secs_f64();

        // insert_chunk = HashMap insert + relight_chunk; insert itself is a
        // HashMap op, so this times the relight path.
        let t = Instant::now();
        world.insert_chunk(Chunk::with_cells(coord, cells));
        t_relight += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let padded = PaddedChunk::from_world(&world, coord);
        t_snapshot += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let _mesh = mesher::mesh_padded(&padded);
        t_mesh += t.elapsed().as_secs_f64();
        n += 1;
    }
    let total = t_all.elapsed().as_secs_f64();
    println!("processed {n} chunks in {total:.2}s");
    for (name, t) in [
        ("generate (worker)", t_gen),
        ("relight (worker)", t_relight),
        ("snapshot (worker)", t_snapshot),
        ("mesh (worker)", t_mesh),
    ] {
        println!("{name:20} total {t:7.2}s  per-chunk {:7.2}ms", t / n as f64 * 1e3);
    }
}
