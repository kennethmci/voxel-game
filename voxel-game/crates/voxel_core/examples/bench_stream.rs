//! Startup bake benchmark for the 1km × 1km GPU terrain + static tree sectors:
//! `cargo run -p voxel_core --release --example bench_stream`.

use std::time::Instant;

use voxel_core::heightmap::{QuadtreeBounds, TerrainHeightmap};
use voxel_core::terrain::TerrainConfig;
use voxel_core::vegetation::{
    build_tree_sector_meshes, place_island_trees, tree_sector, TREE_SECTOR_GRID,
};

fn main() {
    let t0 = Instant::now();
    let hm = TerrainHeightmap::from_config(&TerrainConfig::default());
    let t_hm = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let bounds = QuadtreeBounds::from_heightmap(&hm);
    let _ = bounds.node_bounds(5, 0, 0);
    let t_qt = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let trees = place_island_trees(&hm, 0);
    let t_place = t2.elapsed().as_secs_f64() * 1e3;

    let mut buckets: Vec<Vec<_>> = vec![Vec::new(); TREE_SECTOR_GRID * TREE_SECTOR_GRID];
    for t in &trees {
        let (sx, sz) = tree_sector(t.x, t.z);
        buckets[sz * TREE_SECTOR_GRID + sx].push(*t);
    }

    let t3 = Instant::now();
    let mut near_tris = 0usize;
    let mut far_tris = 0usize;
    for b in &buckets {
        let (near, far) = build_tree_sector_meshes(b);
        if let Some(m) = near {
            near_tris += m.indices.len() / 3;
        }
        if let Some(m) = far {
            far_tris += m.indices.len() / 3;
        }
    }
    let t_mesh = t3.elapsed().as_secs_f64() * 1e3;
    let total = t0.elapsed().as_secs_f64() * 1e3;

    println!(
        "heightmap={t_hm:.1}ms quadtree={t_qt:.1}ms trees_place={t_place:.1}ms ({} trees) sector_mesh={t_mesh:.1}ms (near={near_tris} tris, far={far_tris} tris) total={total:.1}ms",
        trees.len()
    );
}
