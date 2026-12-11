//! Break debris: when a block is destroyed it bursts into four quarter-size
//! cubes with random spin, falls under gravity with axis-separated AABB
//! collision against the voxel grid, and fades out once it settles.

use std::f32::consts::PI;

use bevy::prelude::*;
use voxel_core::world::VoxelWorld;

use crate::world_sync::SharedWorld;

const GRAVITY: f32 = 24.0;
/// Speed below which a grounded piece counts as settled.
const SETTLE_SPEED: f32 = 0.25;
/// Seconds of settled motion before the fade starts.
const SETTLE_TIME: f32 = 0.4;
/// Seconds the fade-out takes.
const FADE_TIME: f32 = 0.6;
/// Hard lifetime cap so debris can never leak.
const MAX_LIFE: f32 = 12.0;

#[derive(Component)]
struct Debris {
    vel: Vec3,
    ang_vel: Vec3,
    half: f32,
    settle: f32,
    life: f32,
    alpha: f32,
    fading: bool,
}

/// Cheap xorshift so burst randomness needs no rand dependency.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    /// Uniform in -1..=1.
    fn signed(&mut self) -> f32 {
        (self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    /// Uniform in 0..=1.
    fn unit(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32
    }
}

/// Spawn the four cubes for a destroyed `extent`-cell block at `anchor`.
pub fn spawn_break(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    anchor: IVec3,
    extent: i32,
    color: [f32; 4],
) {
    let side = (extent as f32 / 4.0).max(0.15);
    let center = anchor.as_vec3() + Vec3::splat(extent as f32 / 2.0);
    let mut rng = Rng(
        (anchor.x as u32)
            .wrapping_mul(0x9E37_79B9)
            ^ (anchor.y as u32).rotate_left(7)
            ^ (anchor.z as u32).rotate_left(17)
            ^ 0xB16B_00B5,
    );
    // xorshift rejects the zero state.
    if rng.0 == 0 {
        rng.0 = 1;
    }
    for i in 0..4 {
        // One cube per quadrant of the block footprint, jittered.
        let ox = if i % 2 == 0 { -0.25 } else { 0.25 };
        let oz = if i < 2 { -0.25 } else { 0.25 };
        let pos = center
            + Vec3::new(
                ox * extent as f32 + rng.signed() * 0.1,
                rng.signed() * 0.15,
                oz * extent as f32 + rng.signed() * 0.1,
            );
        // Pop outward from the block center with an upward kick.
        let outward = (pos - center).try_normalize().unwrap_or(Vec3::Y);
        let vel = outward * (1.5 + rng.unit() * 1.5)
            + Vec3::new(rng.signed(), 2.0 + rng.unit() * 2.5, rng.signed()) * 1.2;
        let ang_vel = Vec3::new(rng.signed(), rng.signed(), rng.signed()) * 8.0;
        let rotation =
            Quat::from_euler(EulerRot::XYZ, rng.signed() * PI, rng.signed() * PI, rng.signed() * PI);
        let handle = materials.add(StandardMaterial {
            base_color: Color::srgba(color[0], color[1], color[2], 1.0),
            alpha_mode: AlphaMode::Blend,
            ..default()
        });
        commands.spawn((
            Mesh3d(meshes.add(Mesh::from(Cuboid::new(side, side, side)))),
            MeshMaterial3d(handle),
            Visibility::default(),
            Transform::from_translation(pos).with_rotation(rotation),
            Debris {
                vel,
                ang_vel,
                half: side / 2.0,
                settle: 0.0,
                life: 0.0,
                alpha: 1.0,
                fading: false,
            },
        ));
    }
}

fn aabb_collides(world: &VoxelWorld, center: Vec3, half: f32) -> bool {
    let x0 = (center.x - half).floor() as i32;
    let x1 = (center.x + half).floor() as i32;
    let y0 = (center.y - half).floor() as i32;
    let y1 = (center.y + half).floor() as i32;
    let z0 = (center.z - half).floor() as i32;
    let z1 = (center.z + half).floor() as i32;
    for y in y0..=y1 {
        for z in z0..=z1 {
            for x in x0..=x1 {
                if world
                    .get_cell(IVec3::new(x, y, z))
                    .is_some_and(|c| !c.is_air())
                {
                    return true;
                }
            }
        }
    }
    false
}

fn debris_physics(
    time: Res<Time>,
    world: Res<SharedWorld>,
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut q: Query<(Entity, &mut Debris, &mut Transform, &MeshMaterial3d<StandardMaterial>)>,
) {
    let dt = time.delta_secs().min(0.05);
    let world = world.0.lock().unwrap();
    for (entity, mut d, mut t, material) in &mut q {
        d.life += dt;
        if d.life > MAX_LIFE {
            commands.entity(entity).despawn();
            continue;
        }

        d.vel.y -= GRAVITY * dt;
        let mut grounded = false;

        // Axis-separated integration with bounce + friction.
        let mut p = t.translation;
        p.x += d.vel.x * dt;
        if aabb_collides(&world, p, d.half) {
            d.vel.x = -d.vel.x * 0.3;
        } else {
            t.translation.x = p.x;
        }
        p = t.translation;
        p.z += d.vel.z * dt;
        if aabb_collides(&world, p, d.half) {
            d.vel.z = -d.vel.z * 0.3;
        } else {
            t.translation.z = p.z;
        }
        p = t.translation;
        p.y += d.vel.y * dt;
        if aabb_collides(&world, p, d.half) {
            if d.vel.y < 0.0 {
                grounded = true;
                // Bounce soft landings, kill tiny hops.
                d.vel.y = if d.vel.y < -1.5 { -d.vel.y * 0.3 } else { 0.0 };
                d.vel.x *= 0.75;
                d.vel.z *= 0.75;
                d.ang_vel *= 0.7;
            } else {
                d.vel.y = 0.0;
            }
        } else {
            t.translation.y = p.y;
        }

        t.rotation = t.rotation
            * Quat::from_rotation_x(d.ang_vel.x * dt)
            * Quat::from_rotation_y(d.ang_vel.y * dt)
            * Quat::from_rotation_z(d.ang_vel.z * dt);
        d.ang_vel *= 1.0 - 0.5 * dt;

        if grounded && d.vel.length() < SETTLE_SPEED {
            d.settle += dt;
        } else {
            d.settle = 0.0;
        }
        if d.settle > SETTLE_TIME {
            d.fading = true;
        }
        if d.fading {
            d.alpha -= dt / FADE_TIME;
            if d.alpha <= 0.0 {
                commands.entity(entity).despawn();
                continue;
            }
            if let Some(mut m) = materials.get_mut(&material.0) {
                m.base_color.set_alpha(d.alpha);
            }
        }
    }
}

pub fn build(app: &mut App) {
    app.add_systems(Update, debris_physics);
}
