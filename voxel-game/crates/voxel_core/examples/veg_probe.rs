//! Prints scenic wooded viewpoints for close-up vegetation verification:
//! `cargo run -p voxel_core --example veg_probe -- <seed>`.

use voxel_core::heightmap::TerrainHeightmap;
use voxel_core::terrain::TerrainConfig;
use voxel_core::vegetation::{place_island_trees, tree_sector, TREE_SECTOR_GRID};

fn main() {
    let seed: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let hm = TerrainHeightmap::from_config(&TerrainConfig { seed, ..TerrainConfig::default() });
    let trees = place_island_trees(&hm, seed);
    let mut counts = vec![0usize; TREE_SECTOR_GRID * TREE_SECTOR_GRID];
    for t in &trees {
        let (sx, sz) = tree_sector(t.x, t.z);
        counts[sz * TREE_SECTOR_GRID + sx] += 1;
    }
    let mut rows: Vec<(usize, f32, f32, f32)> = Vec::new();
    for sz in 1..(TREE_SECTOR_GRID - 1) {
        for sx in 1..(TREE_SECTOR_GRID - 1) {
            let c = counts[sz * TREE_SECTOR_GRID + sx];
            if c > 0 {
                let wx = -512.0 + (sx as f32 + 0.5) * 128.0;
                let wz = -512.0 + (sz as f32 + 0.5) * 128.0;
                let y = hm.height_at(wx, wz);
                rows.push((c, wx, y, wz));
            }
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    println!("total trees: {}", trees.len());
    for (c, wx, y, wz) in rows.iter().take(8) {
        println!("view=({wx:.1}, {:.1}, {wz:.1}) sector_trees={c}", y + 3.0);
    }
}
