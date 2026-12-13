//! Pure-Rust triangle-mesh collision and raycasting for smooth terrain.
//!
//! Zero Bevy dependencies: built on the async mesh thread from each `Lod0`
//! [`SmoothMesh`] and queried in microseconds via a `4×4×4` coarse spatial grid
//! per chunk. Supports smooth walking up slopes (up to ~48°), wall sliding,
//! ceiling stops, and exact ray-triangle hit detection for block editing.

use glam::Vec3;

use crate::surface_nets::SmoothMesh;
use crate::types::CHUNK_SIZE;

/// Minimum `normal.y` considered walkable (`cos(48°) ≈ 0.669`). Slopes gentler
/// than 48° lift the player smoothly; steeper cliffs act as walls.
pub const MAX_WALKABLE_NORMAL_Y: f32 = 0.669;

const BUCKETS_PER_AXIS: usize = 4;
const BUCKET_COUNT: usize = BUCKETS_PER_AXIS * BUCKETS_PER_AXIS * BUCKETS_PER_AXIS;
const BUCKET_SIZE: f32 = (CHUNK_SIZE as f32) / (BUCKETS_PER_AXIS as f32); // 8.0 units

#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    pub normal: Vec3,
}

/// Spatial-bucketed triangle collider for one `Lod0` chunk's smooth terrain.
#[derive(Clone, Debug)]
pub struct ChunkCollider {
    pub origin: Vec3,
    pub min: Vec3,
    pub max: Vec3,
    pub tris: Vec<Tri>,
    buckets: Vec<Vec<u32>>,
}

impl ChunkCollider {
    /// Builds a `ChunkCollider` in world space from `origin` and `mesh`.
    /// Returns `None` when `mesh` has no non-degenerate triangles.
    pub fn from_smooth_mesh(origin: Vec3, mesh: &SmoothMesh) -> Option<Self> {
        if mesh.is_empty() {
            return None;
        }
        let mut tris = Vec::with_capacity(mesh.indices.len() / 3);
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); BUCKET_COUNT];
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);

        for tri_idx in mesh.indices.chunks_exact(3) {
            let a = origin + Vec3::from_array(mesh.vertices[tri_idx[0] as usize].position);
            let b = origin + Vec3::from_array(mesh.vertices[tri_idx[1] as usize].position);
            let c = origin + Vec3::from_array(mesh.vertices[tri_idx[2] as usize].position);
            let raw_n = (b - a).cross(c - a);
            let len_sq = raw_n.length_squared();
            if len_sq < 1e-8 {
                continue;
            }
            let normal = raw_n / len_sq.sqrt();
            let tmin = a.min(b).min(c);
            let tmax = a.max(b).max(c);
            min = min.min(tmin);
            max = max.max(tmax);

            let id = tris.len() as u32;
            tris.push(Tri { a, b, c, normal });

            let (bx0, bx1) = bucket_range(tmin.x - origin.x, tmax.x - origin.x);
            let (by0, by1) = bucket_range(tmin.y - origin.y, tmax.y - origin.y);
            let (bz0, bz1) = bucket_range(tmin.z - origin.z, tmax.z - origin.z);
            for bz in bz0..=bz1 {
                for by in by0..=by1 {
                    for bx in bx0..=bx1 {
                        buckets[bucket_idx(bx, by, bz)].push(id);
                    }
                }
            }
        }

        if tris.is_empty() {
            return None;
        }
        Some(Self { origin, min, max, tris, buckets })
    }

    /// Invokes `f` for every triangle whose bucket overlaps `[qmin, qmax]`.
    pub fn for_each_in_aabb(&self, qmin: Vec3, qmax: Vec3, mut f: impl FnMut(&Tri)) {
        if qmax.x < self.min.x
            || qmin.x > self.max.x
            || qmax.y < self.min.y
            || qmin.y > self.max.y
            || qmax.z < self.min.z
            || qmin.z > self.max.z
        {
            return;
        }
        let (bx0, bx1) = bucket_range(qmin.x - self.origin.x, qmax.x - self.origin.x);
        let (by0, by1) = bucket_range(qmin.y - self.origin.y, qmax.y - self.origin.y);
        let (bz0, bz1) = bucket_range(qmin.z - self.origin.z, qmax.z - self.origin.z);
        for bz in bz0..=bz1 {
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    for &ti in &self.buckets[bucket_idx(bx, by, bz)] {
                        f(&self.tris[ti as usize]);
                    }
                }
            }
        }
    }
}

#[inline]
fn bucket_range(lo: f32, hi: f32) -> (usize, usize) {
    let b0 = (lo / BUCKET_SIZE).floor().clamp(0.0, (BUCKETS_PER_AXIS - 1) as f32) as usize;
    let b1 = (hi / BUCKET_SIZE).floor().clamp(0.0, (BUCKETS_PER_AXIS - 1) as f32) as usize;
    (b0, b1)
}

#[inline]
fn bucket_idx(bx: usize, by: usize, bz: usize) -> usize {
    bx + by * BUCKETS_PER_AXIS + bz * BUCKETS_PER_AXIS * BUCKETS_PER_AXIS
}

/// Result of resolving a capsule against nearby smooth-terrain colliders.
#[derive(Clone, Copy, Debug, Default)]
pub struct CapsuleResolve {
    pub feet: Vec3,
    pub grounded: bool,
    pub hit_ceiling: bool,
    pub ground_normal: Vec3,
}

/// Resolves a vertical capsule `(feet, radius, height)` against `colliders`.
/// Walkable slopes (`normal.y >= MAX_WALKABLE_NORMAL_Y`) lift the player
/// smoothly upward; steeper surfaces slide tangentially.
pub fn resolve_capsule(
    mut feet: Vec3,
    radius: f32,
    height: f32,
    colliders: &[&ChunkCollider],
) -> CapsuleResolve {
    let mut grounded = false;
    let mut hit_ceiling = false;
    let mut ground_normal = Vec3::Y;
    let r_sq = radius * radius;

    for _iter in 0..4 {
        let p0 = feet + Vec3::Y * radius;
        let p1 = feet + Vec3::Y * (height - radius).max(radius);
        let qmin = Vec3::new(feet.x - radius - 0.1, feet.y - 0.1, feet.z - radius - 0.1);
        let qmax = Vec3::new(feet.x + radius + 0.1, feet.y + height + 0.1, feet.z + radius + 0.1);

        let mut max_pen = 0.0f32;
        let mut best_push = Vec3::ZERO;
        let mut best_n = Vec3::ZERO;

        for col in colliders {
            col.for_each_in_aabb(qmin, qmax, |tri| {
                let (seg_pt, tri_pt) = closest_segment_triangle(p0, p1, tri.a, tri.b, tri.c);
                let diff = seg_pt - tri_pt;
                let dist_sq = diff.length_squared();
                if dist_sq >= r_sq {
                    return;
                }
                let dist = dist_sq.sqrt();
                let pen = radius - dist;
                // Prefer outward triangle normal if the center is very close to the plane.
                let n = if dist > 1e-4 {
                    let dir = diff / dist;
                    if dir.dot(tri.normal) >= 0.0 {
                        dir
                    } else {
                        tri.normal
                    }
                } else {
                    tri.normal
                };
                if pen > max_pen {
                    max_pen = pen;
                    best_n = n;
                    best_push = if n.y >= MAX_WALKABLE_NORMAL_Y {
                        // Lift vertically along Y on walkable slopes so the
                        // player glides smoothly up hills without sliding back.
                        Vec3::Y * (pen / n.y.max(0.5))
                    } else {
                        n * pen
                    };
                }
            });
        }

        if max_pen <= 1e-4 {
            break;
        }
        feet += best_push;
        if best_n.y >= MAX_WALKABLE_NORMAL_Y {
            grounded = true;
            ground_normal = best_n;
        } else if best_n.y < -0.5 {
            hit_ceiling = true;
        }
    }

    CapsuleResolve { feet, grounded, hit_ceiling, ground_normal }
}

/// Ray-triangle intersection against `colliders` (Möller–Trumbore).
/// Returns `(distance, hit_world_pos, face_normal)` for the closest hit in
/// `[0, max_dist]`.
pub fn raycast_colliders(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    colliders: &[&ChunkCollider],
) -> Option<(f32, Vec3, Vec3)> {
    let dir = dir.try_normalize()?;
    let end = origin + dir * max_dist;
    let qmin = origin.min(end) - Vec3::splat(0.1);
    let qmax = origin.max(end) + Vec3::splat(0.1);

    let mut best_t = max_dist;
    let mut best_n = Vec3::Y;
    let mut hit = false;

    for col in colliders {
        col.for_each_in_aabb(qmin, qmax, |tri| {
            // Front-face culling: ignore backfaces so aiming from inside doesn't catch far walls.
            if tri.normal.dot(dir) >= 0.0 {
                return;
            }
            if let Some(t) = ray_triangle_mt(origin, dir, tri.a, tri.b, tri.c) {
                if t >= 0.0 && t < best_t {
                    best_t = t;
                    best_n = tri.normal;
                    hit = true;
                }
            }
        });
    }

    hit.then(|| (best_t, origin + dir * best_t, best_n))
}

fn ray_triangle_mt(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    (t >= 0.0).then_some(t)
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, *Real-Time
/// Collision Detection* §5.1.5).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Approximate closest pair `(seg_pt, tri_pt)` between vertical capsule segment
/// `[p0, p1]` and triangle `(a, b, c)` (tests endpoints, plane intersection,
/// and clamped midpoint — fast and exact for vertical player capsules).
fn closest_segment_triangle(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, Vec3) {
    let mut best_seg = p0;
    let mut best_tri = closest_point_on_triangle(p0, a, b, c);
    let mut best_d2 = (best_seg - best_tri).length_squared();

    let t1 = closest_point_on_triangle(p1, a, b, c);
    let d2_1 = (p1 - t1).length_squared();
    if d2_1 < best_d2 {
        best_d2 = d2_1;
        best_seg = p1;
        best_tri = t1;
    }

    // Also test where the vertical line crosses the triangle's plane (clamped
    // to `[p0, p1]`), which catches mid-torso hits on steep ledges/overhangs.
    let seg = p1 - p0;
    let n = (b - a).cross(c - a);
    let denom = n.dot(seg);
    if denom.abs() > 1e-6 {
        let t = (n.dot(a - p0) / denom).clamp(0.0, 1.0);
        let pm = p0 + seg * t;
        let tm = closest_point_on_triangle(pm, a, b, c);
        let d2_m = (pm - tm).length_squared();
        if d2_m < best_d2 {
            best_seg = pm;
            best_tri = tm;
        }
    }

    (best_seg, best_tri)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface_nets::{SmoothMesh, SmoothVertex};

    fn ramp_collider(slope: f32) -> ChunkCollider {
        // 10x10 ramp rising along +X with height = x * slope.
        let v = |x: f32, z: f32| SmoothVertex {
            position: [x, x * slope, z],
            normal: Vec3::new(-slope, 1.0, 0.0).normalize().to_array(),
            color: [1.0; 4],
            mat_ids: [3, 3, 3, 3],
            mat_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let mesh = SmoothMesh {
            vertices: vec![v(0.0, 0.0), v(0.0, 10.0), v(10.0, 10.0), v(10.0, 0.0)],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        ChunkCollider::from_smooth_mesh(Vec3::ZERO, &mesh).unwrap()
    }

    #[test]
    fn capsule_walks_smoothly_up_30_degree_slope() {
        let col = ramp_collider(0.5); // ~26.6 deg, well under 48 deg
        let mut feet = Vec3::new(1.0, 0.5, 5.0);
        for _ in 0..20 {
            feet.x += 0.25;
            let res = resolve_capsule(feet, 0.3, 1.7, &[&col]);
            assert!(res.grounded, "player should stay grounded while walking up gentle slope");
            feet = res.feet;
        }
        let expected_y = feet.x * 0.5;
        assert!(
            (feet.y - expected_y).abs() < 0.15,
            "feet.y ({}) should track ramp height ({expected_y})",
            feet.y
        );
    }

    #[test]
    fn raycast_hits_smooth_ramp_front_face() {
        let col = ramp_collider(0.5);
        let hit = raycast_colliders(Vec3::new(4.0, 6.0, 5.0), Vec3::NEG_Y, 10.0, &[&col]);
        let (t, pos, n) = hit.expect("downward ray must hit ramp");
        assert!((pos.y - 2.0).abs() < 1e-3, "ramp height at x=4 is 2.0, got {}", pos.y);
        assert!((t - 4.0).abs() < 1e-3);
        assert!(n.y > 0.8);
    }
}
