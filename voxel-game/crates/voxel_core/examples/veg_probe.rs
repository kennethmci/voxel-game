//! Prints grassy viewpoints (with nearby trees) for close-up vegetation
//! verification shots: `cargo run -p voxel_core --example veg_probe -- <seed>`.

use voxel_core::terrain::TerrainConfig;
use voxel_core::vegetation::{sample_chunk_vegetation, VegKind};
use voxel_core::types::CHUNK_SIZE;

fn main() {
    let seed: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let gen = TerrainConfig { seed, ..TerrainConfig::default() }.generator();
    let mut rows: Vec<(usize, i32, i32, i32, usize, usize)> = Vec::new();
    for cz in -6..6 {
        for cx in -6..6 {
            let coord = glam::IVec3::new(cx, 0, cz);
            let insts = sample_chunk_vegetation(&gen, coord, &Default::default());
            let trees = insts.iter().filter(|i| i.kind.is_tree()).count();
            let grass = insts.iter().filter(|i| i.kind == VegKind::GrassTuft).count();
            if trees >= 2 && grass > 20 {
                let wx = cx * CHUNK_SIZE as i32 + 16;
                let wz = cz * CHUNK_SIZE as i32 + 16;
                let h = gen.surface_height(wx, wz);
                rows.push((trees + grass / 10, wx, h, wz, trees, grass));
            }
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, wx, h, wz, trees, grass) in rows.iter().take(8) {
        println!("view=({wx},{} ,{wz}) trees={trees} grass={grass}", h + 3);
    }
}
