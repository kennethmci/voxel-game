//! 3D DDA raycasting (Amanatides & Woo) with multi-size anchor resolution.
//!
//! The ray steps through 1x1x1 cells along `(origin, direction)` up to
//! `max_distance` world units. On the first cell its [`RaycastFilter`] stops
//! on (by default: non-air, non-fluid), the owning block's anchor is recovered
//! from the cell's packed `anchor_offset`, so a hit on any sub-cell of a
//! 2x2x2 or 4x4x4 block resolves to the whole block.

use glam::{IVec3, Vec3};

use crate::blocks;
use crate::types::{BlockSize, CellData};
use crate::world::VoxelWorld;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaycastHit {
    /// Exact 1x1 cell struck.
    pub hit_cell: IVec3,
    /// Min corner of the hit block (1x1, 2x2, or 4x4).
    pub block_anchor: IVec3,
    /// Size of the hit block.
    pub block_size: BlockSize,
    pub block_id: u16,
    /// Outward normal of the struck unit sub-face.
    pub face_normal: IVec3,
}

/// What a ray may stop on. The default (`hit_fluids: false`) lets interaction
/// rays pass straight through water, so players can break and place blocks
/// underwater without the water surface eating their aim; a water tool sets
/// `hit_fluids: true` to target the water itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RaycastFilter {
    /// `true` when fluid cells (water) count as hits.
    pub hit_fluids: bool,
}

impl RaycastFilter {
    /// Everything except fluids — the interaction default.
    pub const DEFAULT: Self = Self { hit_fluids: false };
    /// Every non-air cell, fluids included.
    pub const ALL: Self = Self { hit_fluids: true };

    #[inline]
    fn stops_on(&self, cell: CellData) -> bool {
        if cell.is_air() {
            return false;
        }
        self.hit_fluids || !blocks::is_fluid(cell.block_id)
    }
}

fn resolve_hit(hit_cell: IVec3, cell: CellData, filter: &RaycastFilter) -> Option<RaycastHit> {
    if !filter.stops_on(cell) {
        return None;
    }
    Some(RaycastHit {
        hit_cell,
        block_anchor: hit_cell - cell.unpack_offset(),
        block_size: BlockSize::from_u8(cell.size)?,
        block_id: cell.block_id,
        face_normal: IVec3::ZERO,
    })
}

/// Casts a ray through `world`, returning the first solid cell hit (fluids
/// pass through — see [`RaycastFilter`]).
///
/// Cells in unloaded chunks are treated as air. If the origin is inside a
/// solid cell the cast reports no hit (camera buried in geometry).
pub fn raycast(
    world: &VoxelWorld,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Option<RaycastHit> {
    raycast_filtered(world, origin, direction, max_distance, &RaycastFilter::DEFAULT)
}

/// [`raycast`] with an explicit stop filter.
pub fn raycast_filtered(
    world: &VoxelWorld,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
    filter: &RaycastFilter,
) -> Option<RaycastHit> {
    let dir = direction.normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }

    let mut cell = IVec3::new(
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    );
    // Buried origin: no meaningful entry face.
    if world.get_cell(cell).is_some_and(|c| filter.stops_on(c)) {
        return None;
    }

    let step = IVec3::new(
        dir.x.signum() as i32,
        dir.y.signum() as i32,
        dir.z.signum() as i32,
    );
    let inf = f32::INFINITY;
    let t_delta = Vec3::new(
        if dir.x != 0.0 { 1.0 / dir.x.abs() } else { inf },
        if dir.y != 0.0 { 1.0 / dir.y.abs() } else { inf },
        if dir.z != 0.0 { 1.0 / dir.z.abs() } else { inf },
    );
    // Distance along the ray to the next cell boundary on each axis.
    let mut t_max = Vec3::new(
        if dir.x > 0.0 {
            (cell.x as f32 + 1.0 - origin.x) / dir.x
        } else if dir.x < 0.0 {
            (cell.x as f32 - origin.x) / dir.x
        } else {
            inf
        },
        if dir.y > 0.0 {
            (cell.y as f32 + 1.0 - origin.y) / dir.y
        } else if dir.y < 0.0 {
            (cell.y as f32 - origin.y) / dir.y
        } else {
            inf
        },
        if dir.z > 0.0 {
            (cell.z as f32 + 1.0 - origin.z) / dir.z
        } else if dir.z < 0.0 {
            (cell.z as f32 - origin.z) / dir.z
        } else {
            inf
        },
    );

    loop {
        // Advance across the nearest cell boundary.
        let (axis, t) = if t_max.x <= t_max.y && t_max.x <= t_max.z {
            (0, t_max.x)
        } else if t_max.y <= t_max.z {
            (1, t_max.y)
        } else {
            (2, t_max.z)
        };
        if t > max_distance {
            return None;
        }
        t_max[axis] += t_delta[axis];

        let mut step_axis = IVec3::ZERO;
        step_axis[axis] = step[axis];
        cell += step_axis;
        // The ray entered this cell through the face opposite its travel.
        let face_normal = -step_axis;

        if let Some(data) = world.get_cell(cell) {
            if let Some(mut hit) = resolve_hit(cell, data, filter) {
                hit.face_normal = face_normal;
                return Some(hit);
            }
        }
    }
}

/// Anchor for placing a fresh block of `selected_size` flush against `hit`.
///
/// Positive face normals place the new block starting at the hit cell's outer
/// face; negative normals offset by the selected extent so the volume grows
/// back toward the ray origin:
/// * `+face`: `anchor = hit_cell + face_normal`
/// * `-face`: `anchor = hit_cell + face_normal * selected_size`
pub fn placement_anchor(hit: &RaycastHit, selected_size: BlockSize) -> IVec3 {
    let n = hit.face_normal;
    let axis_positive = (n.x + n.y + n.z) > 0;
    if axis_positive {
        hit.hit_cell + n
    } else {
        hit.hit_cell + n * selected_size.extent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_with_chunks(coords: &[IVec3]) -> VoxelWorld {
        let mut world = VoxelWorld::new();
        for &c in coords {
            world.ensure_chunk(c);
        }
        world
    }

    // -- Gate (c): hit + anchor resolution --------------------------------------

    #[test]
    fn raycast_resolves_s4_anchor_across_chunks() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::X]);
        world.place_block(IVec3::new(30, 4, 0), 1, BlockSize::S4).unwrap();

        // Fire along -X into the block's +X face.
        let hit = raycast(&world, Vec3::new(40.0, 6.0, 2.0), Vec3::NEG_X, 20.0)
            .expect("should hit");
        assert_eq!(hit.hit_cell, IVec3::new(33, 6, 2));
        assert_eq!(hit.block_anchor, IVec3::new(30, 4, 0));
        assert_eq!(hit.block_size, BlockSize::S4);
        assert_eq!(hit.block_id, 1);
        assert_eq!(hit.face_normal, IVec3::X);
    }

    #[test]
    fn raycast_misses_returns_none() {
        let world = world_with_chunks(&[IVec3::ZERO]);
        // Nothing in the world.
        assert!(raycast(&world, Vec3::new(1.5, 1.5, 1.5), Vec3::NEG_X, 50.0).is_none());
        // Block exists but the ray stops short.
        let mut world = world;
        world.place_block(IVec3::new(10, 10, 10), 1, BlockSize::S1).unwrap();
        assert!(raycast(&world, Vec3::new(15.5, 10.5, 10.5), Vec3::NEG_X, 2.0).is_none());
    }

    #[test]
    fn raycast_treats_unloaded_chunks_as_air() {
        let world = world_with_chunks(&[IVec3::ZERO]);
        assert!(raycast(&world, Vec3::new(1.5, 1.5, 1.5), Vec3::X, 500.0).is_none());
    }

    // -- Gate (c): placement anchor math for all 6 faces -------------------------

    #[test]
    fn placement_anchor_all_six_faces() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        let block = IVec3::new(10, 10, 10);
        world.place_block(block, 1, BlockSize::S1).unwrap();

        let c = 10.5;
        let cases: [(Vec3, Vec3, IVec3); 6] = [
            // (ray origin, ray direction, expected face normal)
            (Vec3::new(15.0, c, c), Vec3::NEG_X, IVec3::X),
            (Vec3::new(5.0, c, c), Vec3::X, IVec3::NEG_X),
            (Vec3::new(c, 15.0, c), Vec3::NEG_Y, IVec3::Y),
            (Vec3::new(c, 5.0, c), Vec3::Y, IVec3::NEG_Y),
            (Vec3::new(c, c, 15.0), Vec3::NEG_Z, IVec3::Z),
            (Vec3::new(c, c, 5.0), Vec3::Z, IVec3::NEG_Z),
        ];

        for (origin, direction, expected_normal) in cases {
            let hit = raycast(&world, origin, direction, 10.0).expect("hit");
            assert_eq!(hit.hit_cell, block);
            assert_eq!(hit.block_anchor, block);
            assert_eq!(hit.face_normal, expected_normal);

            // Positive faces: flush at hit_cell + normal for every size.
            // Negative faces: offset by -selected extent.
            let s = expected_normal;
            let pos = (s.x + s.y + s.z) > 0;
            for size in BlockSize::ALL {
                let anchor = placement_anchor(&hit, size);
                let expected = if pos {
                    block + s
                } else {
                    block + s * size.extent()
                };
                assert_eq!(anchor, expected, "face {s:?} size {size:?}");
            }
        }
    }

    #[test]
    fn placement_against_s4_negative_face_offsets_by_extent() {
        let mut world = world_with_chunks(&[IVec3::ZERO, IVec3::X]);
        world.place_block(IVec3::new(30, 4, 0), 1, BlockSize::S4).unwrap();
        // Hit the +X face of the 4x4 at cell x = 33, then place a new 4x4
        // against its -X side from inside... instead hit the -X face:
        let hit = raycast(&world, Vec3::new(25.0, 6.0, 2.0), Vec3::X, 10.0).unwrap();
        assert_eq!(hit.hit_cell, IVec3::new(30, 6, 2));
        assert_eq!(hit.face_normal, IVec3::NEG_X);
        assert_eq!(
            placement_anchor(&hit, BlockSize::S4),
            IVec3::new(26, 6, 2)
        );
    }

    #[test]
    fn diagonal_ray_hits_corner_adjacent_block() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(10, 10, 10), 1, BlockSize::S1).unwrap();
        // Diagonal from outside toward the block center.
        let origin = Vec3::new(7.0, 7.0, 7.0);
        let dir = (Vec3::new(10.5, 10.5, 10.5) - origin).normalize();
        let hit = raycast(&world, origin, dir, 20.0).unwrap();
        assert_eq!(hit.block_anchor, IVec3::new(10, 10, 10));
        // Entered through one of the three negative faces.
        assert_eq!(hit.face_normal.x.min(hit.face_normal.y).min(hit.face_normal.z), -1);
    }

    // -- Fluid filter -----------------------------------------------------------

    #[test]
    fn default_raycast_passes_through_water() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        // A water column in front of a stone block.
        for y in 8..12 {
            world.place_block(IVec3::new(12, y, 10), blocks::WATER, BlockSize::S1).unwrap();
        }
        world.place_block(IVec3::new(16, 10, 10), 1, BlockSize::S1).unwrap();
        // Horizontal shot at y = 10.5: the water is invisible, the stone hits.
        let hit = raycast(&world, Vec3::new(5.5, 10.5, 10.5), Vec3::X, 20.0).unwrap();
        assert_eq!(hit.block_id, 1);
        assert_eq!(hit.hit_cell, IVec3::new(16, 10, 10));
    }

    #[test]
    fn hit_fluids_filter_stops_on_water() {
        let mut world = world_with_chunks(&[IVec3::ZERO]);
        world.place_block(IVec3::new(12, 10, 10), blocks::WATER, BlockSize::S1).unwrap();
        world.place_block(IVec3::new(16, 10, 10), 1, BlockSize::S1).unwrap();
        let hit = raycast_filtered(
            &world,
            Vec3::new(5.5, 10.5, 10.5),
            Vec3::X,
            20.0,
            &RaycastFilter::ALL,
        )
        .unwrap();
        assert_eq!(hit.block_id, blocks::WATER);
        assert_eq!(hit.hit_cell, IVec3::new(12, 10, 10));
        assert_eq!(hit.face_normal, IVec3::NEG_X);
        // A buried origin in water still reports no hit under the default
        // filter (water is not a stopper), but does under ALL.
        assert!(raycast(&world, Vec3::new(12.5, 10.5, 10.5), Vec3::X, 20.0).is_some());
    }
}
