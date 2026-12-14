//! First-person player: fly/walk movement, mouse look, DDA block interaction,
//! and the `Gizmos` selection wireframe.

use std::time::Duration;

use bevy::input::gamepad::{
    Gamepad, GamepadButton, GamepadRumbleIntensity, GamepadRumbleRequest,
};
use bevy::input::mouse::MouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use voxel_core::heightmap::{TerrainHeightmap, TerrainHit, TERRAIN_HALF};
use voxel_core::raycast;
use voxel_core::types::BlockSize;

use crate::terrain_gpu::TerrainWorld;
use crate::vegetation_manager::VegManager;
use crate::world_sync::{SharedWorld, StreamingCenter};

/// Block ID placed by the player (stone).
const PLACE_BLOCK_ID: u16 = 1;
const GRAVITY: f32 = 24.0;
const JUMP_SPEED: f32 = 8.0;
const FLY_SPEED: f32 = 20.0;
const WALK_SPEED: f32 = 6.0;
const EYE_HEIGHT: f32 = 1.62;
/// Player collision box is 0.6 wide and 1.8 tall, feet at `transform - EYE_HEIGHT`.
const HALF_WIDTH: f32 = 0.3;
const HEIGHT: f32 = 1.8;

/// Marker + kinematic state for the player entity (transform = eye position).
#[derive(Component)]
pub struct Player {
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub flying: bool,
    pub grounded: bool,
    /// Downward speed absorbed on the most recent landing (drives rumble).
    pub impact_speed: f32,
}

/// Block size selected with the `1`/`2`/`3` keys.
#[derive(Resource)]
pub struct SelectedSize(pub BlockSize);

impl Default for SelectedSize {
    fn default() -> Self {
        Self(BlockSize::S1)
    }
}

/// Seconds between repeated break/place actions while a button is held
/// (the first press acts immediately).
const REPEAT_INTERVAL: f32 = 0.25;
/// Block damage resets if no hit lands within this window, so the "health"
/// is only a short-lived mining focus, not persistent world state.
const MINING_DECAY: f32 = 2.5;

/// Hits needed to break a block; bigger blocks are tougher.
fn hits_to_break(size: BlockSize) -> i32 {
    match size.extent() {
        1 => 2,
        2 => 3,
        _ => 4,
    }
}

/// Transient HP of the block currently being mined, keyed by block anchor
/// (all cells of one multi-cell block share the damage).
#[derive(Resource, Default)]
struct BlockDamage {
    anchor: Option<IVec3>,
    left: i32,
    /// Total hits the targeted block needed (for the crack stage fraction).
    total: i32,
    /// Extent in cells of the targeted block (crack overlay sizing).
    extent: i32,
    last_hit: f32,
}

impl BlockDamage {
    /// Remaining-hit fraction (0.0 = fresh/undamaged, ~1.0 = about to break)
    /// for `anchor`, or 0.0 if the damage state doesn't apply.
    fn fraction(&self, anchor: IVec3, size: BlockSize, now: f32) -> f32 {
        if self.anchor == Some(anchor) && now - self.last_hit < MINING_DECAY {
            1.0 - self.left as f32 / hits_to_break(size) as f32
        } else {
            0.0
        }
    }
}

/// True if a block at `anchor` (extent cells on a side) would intersect the
/// player's collision box — placing into yourself is what buries the player
/// inside the new block.
fn block_intersects_player(eye: Vec3, anchor: IVec3, extent: i32) -> bool {
    let feet = eye - Vec3::Y * EYE_HEIGHT;
    let pmin = feet + Vec3::new(-HALF_WIDTH, 0.0, -HALF_WIDTH);
    let pmax = feet + Vec3::new(HALF_WIDTH, HEIGHT, HALF_WIDTH);
    let bmin = anchor.as_vec3();
    let bmax = bmin + Vec3::splat(extent as f32);
    pmin.x < bmax.x && bmin.x < pmax.x
        && pmin.y < bmax.y && bmin.y < pmax.y
        && pmin.z < bmax.z && bmin.z < pmax.z
}

/// Sky and fog colors are now owned by the atmosphere system (`atmosphere.rs`);
/// the legacy `SKY_COLOR` constant moved into the noon keyframe there.

/// Spawns the player standing on the terrain surface at the world origin.
pub fn spawn(commands: &mut Commands, heightmap: &TerrainHeightmap) {
    let feet = heightmap.height_at(0.5, 0.5) + 0.05;
    commands.spawn((
        Player {
            velocity: Vec3::ZERO,
            yaw: std::f32::consts::FRAC_PI_4,
            pitch: -0.15,
            flying: false,
            grounded: false,
            impact_speed: 0.0,
        },
        Camera3d::default(),
        // Depth prepass populates the opaque depth buffer before the main pass:
        // gives Early-Z rejection for the voxel fragment shader AND supplies
        // exact water-column thickness for Beer-Lambert tint + shoreline foam.
        bevy::core_pipeline::prepass::DepthPrepass,
        // Populates `view_transmission_texture` with the resolved opaque scene
        // before the transmissive water pass so `water.wesl` can raymarch real
        // screen-space reflections (SSR) of mountains, hills, and trees.
        bevy::pbr::ScreenSpaceTransmission::default(),
        // HDR pipeline: emissive voxels and specular glints exceed 1.0 and
        // bloom in the post chain; AgX gives filmic highlight rolloff.
        bevy::camera::Hdr,
        bevy::core_pipeline::tonemapping::Tonemapping::AgX,
        bevy::core_pipeline::tonemapping::DebandDither::Enabled,
        // Mountain peaks at y = 220 are visible from far beyond Bevy's default
        // 1000-unit far plane; the outer Lod3 ring reaches ~1536 units.
        Projection::Perspective(PerspectiveProjection {
            far: 4000.0,
            ..default()
        }),
        Transform::from_xyz(0.5, feet + EYE_HEIGHT, 0.5),
    ));
}

/// Pointer grab state: false until the user clicks the window (click-to-lock,
/// Minecraft-style). While un-grabbed, a left click grabs the pointer instead
/// of editing blocks. Wayland only delivers raw `MouseMotion` while locked,
/// and locking at startup (before the window has focus) is unreliable.
#[derive(Resource, Default)]
pub struct PointerGrab(pub bool);

fn grab_on_click(
    mouse: Res<ButtonInput<MouseButton>>,
    mut grab: ResMut<PointerGrab>,
    ui: Option<Res<crate::hud::UiState>>,
    mut window: Single<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if ui.as_deref().is_some_and(|u| u.settings_open) {
        return;
    }
    if !grab.0 && mouse.just_pressed(MouseButton::Left) {
        window.grab_mode = CursorGrabMode::Locked;
        window.visible = false;
        grab.0 = true;
    }
}

/// Headless screenshot mode (`VOXEL_SHOT=1`): ignore gamepad input so a
/// phantom/virtual pad can't drift the view or trigger Start-to-exit during
/// automated captures.
fn shot_mode() -> bool {
    static SHOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SHOT.get_or_init(|| std::env::var("VOXEL_SHOT").is_ok())
}

pub fn build(app: &mut App) {
    app.init_resource::<SelectedSize>()
        .init_resource::<PointerGrab>()
        .init_resource::<BlockDamage>()
        .add_plugins(bevy::diagnostic::FrameTimeDiagnosticsPlugin::default())
        .add_systems(
            Startup,
            (
                spawn_underwater_tint,
                spawn_crosshair,
                spawn_crack_overlay,
                spawn_debug_hud,
            ),
        )
        .add_systems(
            Update,
            (
                mouse_look,
                gamepad_look,
                grab_on_click,
                apply_movement,
                landing_rumble,
                update_streaming_center,
                selection_gizmo,
                block_interaction,
                crack_overlay,
                crosshair_visibility,
                update_debug_hud,
            )
                .chain(),
        );
    crate::debris::build(app);
}


/// Mouse-delta yaw/pitch with pitch clamped to ±89°.
fn mouse_look(
    mut players: Query<&mut Player>,
    mut motion: MessageReader<MouseMotion>,
    ui: Option<Res<crate::hud::UiState>>,
) {
    if shot_mode() || ui.as_deref().is_some_and(|u| u.settings_open) {
        motion.clear();
        return;
    }
    let Ok(mut player) = players.single_mut() else {
        return;
    };
    for ev in motion.read() {
        player.yaw -= ev.delta.x * 0.0022;
        player.pitch -= ev.delta.y * 0.0022;
        clamp_pitch(&mut player);
    }
}

fn clamp_pitch(player: &mut Player) {
    let limit = std::f32::consts::FRAC_PI_2 - 0.02;
    player.pitch = player.pitch.clamp(-limit, limit);
}

/// Gamepad right-stick look (Xbox 360). Gilrs normalizes stick-up to +Y, and
/// pitch increases upward (same convention as mouse look), so pitch += stick.y.
fn gamepad_look(
    gamepads: Query<&Gamepad>,
    ui: Option<Res<crate::hud::UiState>>,
    mut players: Query<&mut Player>,
    time: Res<Time>,
) {
    if shot_mode() || ui.as_deref().is_some_and(|u| u.settings_open) {
        return;
    }
    let Some(gamepad) = gamepads.iter().next() else {
        return;
    };
    let stick = deadzone2(gamepad.right_stick());
    if stick == Vec2::ZERO {
        return;
    }
    let Ok(mut player) = players.single_mut() else {
        return;
    };
    let dt = time.delta_secs().min(0.05);
    player.yaw -= stick.x * GAMEPAD_LOOK_SPEED * dt;
    player.pitch += stick.y * GAMEPAD_LOOK_SPEED * dt;
    clamp_pitch(&mut player);
}

const GAMEPAD_LOOK_SPEED: f32 = 2.6;
const GAMEPAD_DEADZONE: f32 = 0.15;
/// Two A presses within this window toggle fly mode (Minecraft creative-style).
const DOUBLE_TAP_WINDOW: f32 = 0.25;
/// Minimum downward speed (cells/s) that counts as a rumbling landing.
const RUMBLE_MIN_IMPACT: f32 = 6.0;

fn deadzone(v: f32) -> f32 {
    if v.abs() < GAMEPAD_DEADZONE {
        0.0
    } else {
        v
    }
}

fn deadzone2(v: Vec2) -> Vec2 {
    Vec2::new(deadzone(v.x), deadzone(v.y))
}

/// Stick deflection magnitude in 0..1 with the deadzone edge rescaled to 0,
/// so movement speed ramps smoothly from a slight tilt to a full push.
fn analog_magnitude(v: Vec2) -> f32 {
    let len = v.length();
    if len < GAMEPAD_DEADZONE {
        0.0
    } else {
        ((len - GAMEPAD_DEADZONE) / (1.0 - GAMEPAD_DEADZONE)).min(1.0)
    }
}

fn is_solid(world: &voxel_core::world::VoxelWorld, p: IVec3) -> bool {
    world
        .get_cell(p)
        .is_some_and(|c| voxel_core::blocks::is_collidable(c.block_id))
}

/// `true` when the cell containing the world-space point `p` holds fluid.
fn is_fluid_at(world: &voxel_core::world::VoxelWorld, p: Vec3) -> bool {
    world
        .get_cell(IVec3::new(
            p.x.floor() as i32,
            p.y.floor() as i32,
            p.z.floor() as i32,
        ))
        .is_some_and(|c| voxel_core::blocks::is_fluid(c.block_id))
}

/// True if the player AABB (0.6×1.8, feet at `feet`) overlaps any solid cell
/// or solid tree trunk collider.
fn box_collides(
    world: &voxel_core::world::VoxelWorld,
    veg: Option<&VegManager>,
    feet: Vec3,
) -> bool {
    let min = feet - Vec3::Y * 0.001;
    let max = feet + Vec3::Y * HEIGHT;
    let x0 = (min.x - HALF_WIDTH).floor() as i32;
    let x1 = (max.x + HALF_WIDTH).floor() as i32;
    let y0 = min.y.floor() as i32;
    let y1 = max.y.floor() as i32;
    let z0 = (min.z - HALF_WIDTH).floor() as i32;
    let z1 = (max.z + HALF_WIDTH).floor() as i32;
    for y in y0..=y1 {
        for z in z0..=z1 {
            for x in x0..=x1 {
                if is_solid(world, IVec3::new(x, y, z)) {
                    return true;
                }
            }
        }
    }
    if let Some(veg) = veg {
        let pmin = Vec3::new(min.x - HALF_WIDTH, min.y, min.z - HALF_WIDTH);
        let pmax = Vec3::new(max.x + HALF_WIDTH, max.y, max.z + HALF_WIDTH);
        if veg.collides_player(pmin, pmax) {
            return true;
        }
    }
    false
}

/// Maximum heightmap Y underneath the player's footprint.
fn terrain_ground_y(hm: &TerrainHeightmap, feet: Vec3) -> f32 {
    let r = HALF_WIDTH * 0.85;
    let mut g = hm.height_at(feet.x, feet.z);
    for (dx, dz) in [(-r, -r), (r, -r), (-r, r), (r, r)] {
        g = g.max(hm.height_at(feet.x + dx, feet.z + dz));
    }
    g
}

enum AimHit {
    Block(raycast::RaycastHit),
    Terrain(TerrainHit),
}

fn ray_aabb_entry_t(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for i in 0..3 {
        let o = origin[i];
        let d = dir[i];
        if d.abs() < 1e-6 {
            if o < bmin[i] || o > bmax[i] {
                return f32::INFINITY;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (bmin[i] - o) * inv;
            let mut t2 = (bmax[i] - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return f32::INFINITY;
            }
        }
    }
    tmin
}

/// Hybrid aim query against sparse player blocks (`VoxelWorld`) and the
/// non-deformable `TerrainHeightmap`, returning whichever is closer.
fn aim_target(
    world: &voxel_core::world::VoxelWorld,
    terrain: Option<&TerrainWorld>,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> Option<AimHit> {
    let dda_hit = raycast::raycast(world, origin, dir, max_dist);
    let terrain_hit = terrain.and_then(|t| t.heightmap.raycast(origin, dir, max_dist));
    match (dda_hit, terrain_hit) {
        (Some(bh), Some(th)) => {
            let cmin = bh.hit_cell.as_vec3();
            let bt = ray_aabb_entry_t(origin, dir, cmin, cmin + Vec3::ONE);
            if bt <= th.t {
                Some(AimHit::Block(bh))
            } else {
                Some(AimHit::Terrain(th))
            }
        }
        (Some(bh), None) => Some(AimHit::Block(bh)),
        (None, Some(th)) => Some(AimHit::Terrain(th)),
        (None, None) => None,
    }
}

/// Computes a snapped grid anchor sitting cleanly on the heightmap at `hit_pos`.
fn terrain_placement_anchor(hm: &TerrainHeightmap, hit_pos: Vec3, size: BlockSize) -> IVec3 {
    let ext = size.extent();
    if ext == 1 {
        return IVec3::new(
            hit_pos.x.floor() as i32,
            hit_pos.y.floor() as i32,
            hit_pos.z.floor() as i32,
        );
    }
    let gx = (hit_pos.x - ext as f32 * 0.5).round() as i32;
    let gz = (hit_pos.z - ext as f32 * 0.5).round() as i32;
    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    for dz in 0..=ext {
        for dx in 0..=ext {
            let h = hm.height_at((gx + dx) as f32, (gz + dz) as f32);
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
    }
    let min_i = min_h.floor() as i32;
    let max_i = max_h.floor() as i32;
    let gy = min_i.max(max_i + 1 - ext);
    IVec3::new(gx, gy, gz)
}

/// WASD + gamepad-left-stick movement. `F`/X or double-tapping A toggles fly,
/// `Space`/A jumps or flies up, `Shift`/B flies down, `1`/`2`/`3` select block
/// size (Y cycles). Walk mode uses gravity with continuous heightmap slope
/// clamping plus AABB collision against sparse player blocks and tree trunks.
pub(crate) fn apply_movement(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    world: Res<SharedWorld>,
    mut players: Query<(&mut Player, &mut Transform)>,
    ui: Option<Res<crate::hud::UiState>>,
    mut last_a_tap: Local<f32>,
    underwater: Option<ResMut<crate::water::UnderwaterState>>,
    veg: Option<Res<VegManager>>,
    terrain: Option<Res<TerrainWorld>>,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Player);
    if ui.as_deref().is_some_and(|u| u.settings_open) {
        return;
    }
    let dt = time.delta_secs().min(0.05);
    let Ok((mut player, mut transform)) = players.single_mut() else {
        return;
    };
    let world = world.read_timed();
    let gamepad = gamepads.iter().next();
    let pad = |button: GamepadButton| {
        gamepad.is_some_and(|g| g.digital().pressed(button))
    };
    let pad_hit = |button: GamepadButton| {
        gamepad.is_some_and(|g| g.digital().just_pressed(button))
    };

    // Double-tap A toggles fly (Minecraft creative-style). Each tap still
    // jumps/ascends; a second press inside the window flips the mode and is
    // consumed so a triple-tap cannot toggle twice.
    if pad_hit(GamepadButton::South) {
        let now = time.elapsed_secs();
        if now - *last_a_tap <= DOUBLE_TAP_WINDOW {
            player.flying = !player.flying;
            player.velocity = Vec3::ZERO;
            *last_a_tap = 0.0;
        } else {
            *last_a_tap = now;
        }
    }

    if keys.just_pressed(KeyCode::KeyF) || pad_hit(GamepadButton::West) {
        player.flying = !player.flying;
        player.velocity = Vec3::ZERO;
    }

    // Horizontal input in the yaw plane. Camera looks along -Z rotated by yaw,
    // so forward = (-sin, 0, -cos) and the camera's right axis is +X rotated:
    // (cos, 0, -sin).
    let forward = Vec3::new(-player.yaw.sin(), 0.0, -player.yaw.cos());
    let right = Vec3::new(player.yaw.cos(), 0.0, -player.yaw.sin());
    let mut wish = Vec3::ZERO;
    let mut keyboard_move = false;
    if keys.pressed(KeyCode::KeyW) {
        wish += forward;
        keyboard_move = true;
    }
    if keys.pressed(KeyCode::KeyS) {
        wish -= forward;
        keyboard_move = true;
    }
    if keys.pressed(KeyCode::KeyD) {
        wish += right;
        keyboard_move = true;
    }
    if keys.pressed(KeyCode::KeyA) {
        wish -= right;
        keyboard_move = true;
    }
    // Movement magnitude: keyboard is digital (1.0), the stick is analog —
    // partial tilt gives partial speed.
    let mut move_len: f32 = if keyboard_move { 1.0 } else { 0.0 };
    if let Some(g) = gamepad {
        let raw = g.left_stick();
        let mag = analog_magnitude(raw);
        if mag > 0.0 {
            // Gilrs normalizes stick-up to +Y on Linux (IS_Y_AXIS_REVERSED
            // flips evdev's inverted ABS_Y), so push up = move forward.
            let stick = deadzone2(raw);
            wish += forward * stick.y + right * stick.x;
            move_len = move_len.max(mag);
        }
    }
    // Water state: eye + waist + feet samples decide swimming vs. fully
    // submerged (a floating player has water at the feet but not the eyes).
    let terrain_ref = terrain.as_deref();
    let fluid_at = |p: Vec3| -> bool {
        if is_fluid_at(&world, p) {
            return true;
        }
        if let Some(t) = terrain_ref {
            let sea_y = t.heightmap.sea_level + 1.0 - voxel_core::mesher::WATER_TOP_RECESS;
            return p.y < sea_y && t.heightmap.height_at(p.x, p.z) < sea_y;
        }
        false
    };
    let eye = transform.translation;
    let body_in_water = fluid_at(eye)
        || fluid_at(eye - Vec3::Y * (EYE_HEIGHT * 0.5))
        || fluid_at(eye - Vec3::Y * (EYE_HEIGHT - 0.1));
    let eyes_submerged = fluid_at(eye);

    let speed = if player.flying {
        FLY_SPEED
    } else if body_in_water {
        WALK_SPEED * 0.55
    } else {
        WALK_SPEED
    };
    let wish = wish.try_normalize().unwrap_or(Vec3::ZERO) * (speed * move_len);
    player.velocity.x = wish.x;
    player.velocity.z = wish.z;

    let up_key = keys.pressed(KeyCode::Space) || pad(GamepadButton::South);
    if player.flying {
        let mut up = 0.0;
        if up_key {
            up += 1.0;
        }
        if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight)
            || pad(GamepadButton::East)
        {
            up -= 1.0;
        }
        player.velocity.y = up * FLY_SPEED;
    } else if body_in_water {
        // Swimming: quarter gravity, vertical drag, capped sink; holding
        // `Space` kicks upward, and a fresh press near the surface gives a
        // boost strong enough to hop onto a shore block.
        player.velocity.y -= GRAVITY * 0.25 * dt;
        player.velocity.y *= (1.0 - 2.5 * dt).max(0.0);
        if up_key {
            player.velocity.y += 14.0 * dt;
        }
        player.velocity.y = player.velocity.y.clamp(-4.0, 4.5);
        if (keys.just_pressed(KeyCode::Space) || pad_hit(GamepadButton::South))
            && !eyes_submerged
        {
            player.velocity.y = player.velocity.y.max(JUMP_SPEED * 0.7);
        }
    } else {
        player.velocity.y -= GRAVITY * dt;
        let jump = (keys.just_pressed(KeyCode::Space) || pad_hit(GamepadButton::South))
            && player.grounded;
        if jump {
            player.velocity.y = JUMP_SPEED;
        }
    }

    // Integrate movement: axis-separated AABB collision against sparse player
    // blocks and tree trunks, plus continuous heightmap ground & cliff slide.
    let mut feet = transform.translation - Vec3::Y * EYE_HEIGHT;
    player.grounded = false;

    let veg_ref = veg.as_deref();
    let hm_ref = terrain_ref.map(|t| t.heightmap.as_ref());

    if player.flying {
        feet += player.velocity * dt;
    } else {
        let step_blocked_terrain = |next: Vec3| -> bool {
            let Some(hm) = hm_ref else { return false };
            if !hm.in_bounds(next.x, next.z) {
                return true;
            }
            let n = hm.normal_at(next.x, next.z);
            let next_h = terrain_ground_y(hm, next);
            n.y < 0.62 && next_h > feet.y + 0.35
        };

        let dx = player.velocity.x * dt;
        let cand_x = feet + Vec3::X * dx;
        if !box_collides(&world, veg_ref, cand_x) && !step_blocked_terrain(cand_x) {
            feet.x = cand_x.x;
        } else {
            player.velocity.x = 0.0;
        }

        let dz = player.velocity.z * dt;
        let cand_z = feet + Vec3::Z * dz;
        if !box_collides(&world, veg_ref, cand_z) && !step_blocked_terrain(cand_z) {
            feet.z = cand_z.z;
        } else {
            player.velocity.z = 0.0;
        }

        let dy = player.velocity.y * dt;
        if box_collides(&world, veg_ref, feet + Vec3::Y * dy) {
            if dy < 0.0 {
                player.grounded = true;
                player.impact_speed = player.velocity.y.abs();
            }
            player.velocity.y = 0.0;
        } else {
            feet.y += dy;
        }

        if let Some(hm) = hm_ref {
            let gy = terrain_ground_y(hm, feet);
            if feet.y <= gy + 0.001 && !box_collides(&world, veg_ref, Vec3::new(feet.x, gy, feet.z))
            {
                if player.velocity.y < 0.0 {
                    player.impact_speed = player.velocity.y.abs();
                    player.velocity.y = 0.0;
                }
                feet.y = gy;
                player.grounded = true;
            }
        }
    }

    if terrain_ref.is_some() {
        let bound = TERRAIN_HALF - 2.0;
        feet.x = feet.x.clamp(-bound, bound);
        feet.z = feet.z.clamp(-bound, bound);
    }

    transform.translation = feet + Vec3::Y * EYE_HEIGHT;
    transform.rotation =
        Quat::from_euler(EulerRot::YXZ, player.yaw, player.pitch, 0.0);

    // Publish the camera-relative fluid state for the water/fog sync systems.
    if let Some(mut underwater) = underwater {
        let mut depth = 0.0f32;
        if eyes_submerged {
            if is_fluid_at(&world, eye) {
                let mut top = eye.y.floor() as i32;
                while is_fluid_at(&world, Vec3::new(eye.x, top as f32 + 0.5, eye.z)) {
                    top += 1;
                }
                depth = ((top + 1) as f32 - eye.y).max(0.0);
            } else if let Some(t) = terrain_ref {
                let sea_y = t.heightmap.sea_level + 1.0 - voxel_core::mesher::WATER_TOP_RECESS;
                depth = (sea_y - eye.y).max(0.0);
            }
        }
        underwater.body_in_water = body_in_water;
        underwater.eyes_submerged = eyes_submerged;
        underwater.depth = depth;
    }
}

/// Keeps terrain streaming centered on the player's chunk column.
fn update_streaming_center(
    players: Query<&Transform, With<Player>>,
    mut center: ResMut<StreamingCenter>,
) {
    if let Ok(t) = players.single() {
        // `div_euclid` (not truncating `/`) so negative coordinates map to the
        // chunk that actually contains them.
        center.0 = IVec3::new(
            (t.translation.x.floor() as i32).div_euclid(32),
            0,
            (t.translation.z.floor() as i32).div_euclid(32),
        );
    }
}

/// A little rumble on hard landings (walk mode), scaled by impact speed.
fn landing_rumble(
    mut players: Query<&mut Player>,
    gamepads: Query<(Entity, &Gamepad)>,
    mut commands: Commands,
) {
    let Ok(mut player) = players.single_mut() else {
        return;
    };
    if player.impact_speed < RUMBLE_MIN_IMPACT {
        player.impact_speed = 0.0;
        return;
    }
    if let Some((gamepad, _)) = gamepads.iter().next() {
        let intensity = (player.impact_speed / 30.0).clamp(0.15, 0.7);
        commands.write_message(GamepadRumbleRequest::Add {
            gamepad,
            duration: Duration::from_millis(120),
            intensity: GamepadRumbleIntensity {
                strong_motor: intensity,
                weak_motor: intensity * 0.5,
            },
        });
    }
    player.impact_speed = 0.0;
}

/// Wireframe box around the block or terrain placement slot the crosshair targets.
fn selection_gizmo(
    time: Res<Time>,
    players: Query<&Transform, With<Player>>,
    world: Res<SharedWorld>,
    terrain: Option<Res<TerrainWorld>>,
    selected: Res<SelectedSize>,
    hotbar: Option<Res<crate::hud::Hotbar>>,
    damage: Res<BlockDamage>,
    mut gizmos: Gizmos,
) {
    let _p = crate::profiler::scope(crate::profiler::Feature::Player);
    let Ok(t) = players.single() else {
        return;
    };
    let dir = t.forward().as_vec3();
    let Ok(world) = world.0.try_read() else {
        return;
    };
    match aim_target(&world, terrain.as_deref(), t.translation, dir, 8.0) {
        Some(AimHit::Block(hit)) => {
            let extent = hit.block_size.extent() as f32;
            let center = (hit.block_anchor.as_vec3() + extent / 2.0)
                + hit.face_normal.as_vec3() * (extent / 2.0 + 0.004);
            let frac = damage.fraction(hit.block_anchor, hit.block_size, time.elapsed_secs());
            let color = Color::srgb(0.05 + 0.85 * frac, 0.05 * (1.0 - frac), 0.05 * (1.0 - frac));
            gizmos.cube(
                GlobalTransform::from(Transform {
                    scale: Vec3::splat(extent * 1.002),
                    translation: center,
                    ..default()
                }),
                color,
            );
        }
        Some(AimHit::Terrain(th)) => {
            if let Some(tw) = terrain.as_deref() {
                let place_size = hotbar.as_deref().map_or(selected.0, |h| h.size);
                let anchor = terrain_placement_anchor(&tw.heightmap, th.pos, place_size);
                let ext = place_size.extent() as f32;
                gizmos.cube(
                    GlobalTransform::from(Transform {
                        scale: Vec3::splat(ext * 1.002),
                        translation: anchor.as_vec3() + Vec3::splat(ext * 0.5),
                        ..default()
                    }),
                    Color::srgba(0.85, 0.95, 1.0, 0.45),
                );
            }
        }
        None => {}
    }
}

/// Break/place: mouse (only once grabbed) or gamepad triggers.
/// Terrain is non-deformable — left-click only breaks player-placed blocks;
/// right-click places multi-scale blocks against either existing blocks or
/// the continuous terrain heightmap (`place_block_sparse`).
fn block_interaction(
    time: Res<Time>,
    mouse: Res<ButtonInput<MouseButton>>,
    grab: Res<PointerGrab>,
    gamepads: Query<&Gamepad>,
    players: Query<&Transform, With<Player>>,
    world: Res<SharedWorld>,
    terrain: Option<Res<TerrainWorld>>,
    selected: Res<SelectedSize>,
    hotbar: Option<Res<crate::hud::Hotbar>>,
    ui: Option<Res<crate::hud::UiState>>,
    mut damage: ResMut<BlockDamage>,
    mut last_action: Local<f32>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if ui.as_deref().is_some_and(|u| u.settings_open) {
        return;
    }
    let trigger = |button: GamepadButton| {
        gamepads
            .iter()
            .next()
            .is_some_and(|g| g.get(button).unwrap_or(0.0) > 0.3)
    };
    let breaking = trigger(GamepadButton::LeftTrigger2)
        || (grab.0 && mouse.pressed(MouseButton::Left));
    let placing = trigger(GamepadButton::RightTrigger2)
        || (grab.0 && mouse.pressed(MouseButton::Right));
    if !breaking && !placing {
        return;
    }
    let now = time.elapsed_secs();
    if now - *last_action < REPEAT_INTERVAL {
        return;
    }
    *last_action = now;
    let Ok(t) = players.single() else {
        return;
    };
    let dir = t.forward().as_vec3();
    let mut world = world.write_timed();
    if breaking {
        if let Some(AimHit::Block(hit)) = aim_target(&world, terrain.as_deref(), t.translation, dir, 8.0) {
            let total = hits_to_break(hit.block_size);
            let left = if damage.anchor == Some(hit.block_anchor)
                && now - damage.last_hit < MINING_DECAY
            {
                (damage.left - 1).max(0)
            } else {
                total - 1
            };
            if left <= 0 {
                let id = world.get_cell(hit.hit_cell).map_or(1, |c| c.block_id);
                if let Some((anchor, size, _cells)) = world.remove_block_at(hit.hit_cell) {
                    crate::debris::spawn_break(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        anchor,
                        size.extent(),
                        crate::textures::block_color(id),
                    );
                }
                damage.anchor = None;
            } else {
                damage.anchor = Some(hit.block_anchor);
                damage.left = left;
                damage.total = total;
                damage.extent = hit.block_size.extent();
                damage.last_hit = now;
            }
        }
    }
    if placing {
        if let Some(hit) = aim_target(&world, terrain.as_deref(), t.translation, dir, 8.0) {
            let place_size = hotbar.as_deref().map_or(selected.0, |h| h.size);
            let place_id = hotbar.as_deref().map_or(PLACE_BLOCK_ID, |h| h.active_block_id());
            let ext = place_size.extent();
            let anchor = match hit {
                AimHit::Block(bh) => raycast::placement_anchor(&bh, place_size),
                AimHit::Terrain(th) => {
                    let Some(tw) = terrain.as_deref() else { return };
                    terrain_placement_anchor(&tw.heightmap, th.pos, place_size)
                }
            };
            let half = TERRAIN_HALF as i32;
            let in_island = anchor.x >= -half
                && anchor.x + ext <= half
                && anchor.z >= -half
                && anchor.z + ext <= half;
            if (terrain.is_none() || in_island)
                && !block_intersects_player(t.translation, anchor, ext)
            {
                let _ = world.place_block_sparse(anchor, place_id, place_size);
            }
        }
    }
}

/// Full-screen cyan tint that fades in while the camera is submerged; the
/// alpha is driven by `water::underwater_overlay` from the eye depth.
#[derive(Component)]
pub struct UnderwaterTint;

fn spawn_underwater_tint(mut commands: Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            right: Val::Px(0.0),
            bottom: Val::Px(0.0),
            ..default()
        },
        BackgroundColor(Color::LinearRgba(LinearRgba::new(0.0, 0.35, 0.45, 0.0))),
        UnderwaterTint,
    ));
}

/// Small plus-shaped crosshair marking the exact dig/place ray origin (the
/// mouse cursor is elsewhere while grabbed). Built from three `Node`s: a
/// full-screen flex root centering a 15×15 frame with two overlapping bars.
#[derive(Component)]
struct Crosshair;

fn spawn_crosshair(mut commands: Commands) {
    let bar = Color::srgba(1.0, 1.0, 1.0, 0.85);
    let root = commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            right: Val::Px(0.0),
            bottom: Val::Px(0.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        })
        .id();
    let frame = commands
        .spawn((
            Node {
                width: Val::Px(15.0),
                height: Val::Px(15.0),
                ..default()
            },
            Crosshair,
            Visibility::Hidden,
        ))
        .id();
    let h_bar = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(6.0),
                width: Val::Px(15.0),
                height: Val::Px(3.0),
                ..default()
            },
            BackgroundColor(bar),
        ))
        .id();
    let v_bar = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(6.0),
                top: Val::Px(0.0),
                width: Val::Px(3.0),
                height: Val::Px(15.0),
                ..default()
            },
            BackgroundColor(bar),
        ))
        .id();
    commands
        .entity(root)
        .queue(move |mut e: EntityWorldMut| {
            e.add_child(frame);
        });
    commands
        .entity(frame)
        .queue(move |mut e: EntityWorldMut| {
            e.add_child(h_bar);
            e.add_child(v_bar);
        });
}

/// The crosshair only shows while the pointer is grabbed (aiming mode).
fn crosshair_visibility(
    grab: Res<PointerGrab>,
    mut crosshairs: Query<&mut Visibility, With<Crosshair>>,
) {
    for mut visibility in &mut crosshairs {
        *visibility = if grab.0 {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
}

/// Top-left debug readout: exact camera position and look angles, so a
/// shared screenshot pins down the vantage point for reproduction.
#[derive(Component)]
pub struct DebugHud;
fn spawn_debug_hud(mut commands: Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(10.0),
            top: Val::Px(8.0),
            ..default()
        },
        Text::new("pos ---  yaw ---  pitch ---"),
        TextFont { font_size: bevy::text::FontSize::Px(14.0), ..default() },
        TextColor(Color::srgba(1.0, 1.0, 1.0, 0.9)),
        DebugHud,
    ));
}

fn update_debug_hud(
    players: Query<(&Transform, &Player)>,
    diagnostics: Res<bevy::diagnostic::DiagnosticsStore>,
    weather: Res<crate::weather::WeatherState>,
    mut hud: Query<&mut Text, With<DebugHud>>,
) {
    let (Ok((t, p)), Ok(mut text)) = (players.single(), hud.single_mut()) else {
        return;
    };
    let fps = diagnostics
        .get(&bevy::diagnostic::FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    text.0 = format!(
        "pos {:.1}, {:.1}, {:.1}   chunk {},{}   yaw {:+.0}deg   pitch {:+.0}deg   fps {:.0}   weather {} (Shift+1-4)",
        t.translation.x,
        t.translation.y,
        t.translation.z,
        (t.translation.x.floor() as i32).div_euclid(32),
        (t.translation.z.floor() as i32).div_euclid(32),
        p.yaw.to_degrees(),
        p.pitch.to_degrees(),
        fps,
        weather.target.name(),
    );
}

/// Alpha-blended crack materials (stages 0..=2) for the mining overlay.
#[derive(Resource)]
struct CrackMats([Handle<StandardMaterial>; 3]);

#[derive(Component)]
struct CrackOverlay;

fn spawn_crack_overlay(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mats: [Handle<StandardMaterial>; 3] = std::array::from_fn(|stage| {
        let tex = images.add(crate::textures::crack_texture(stage));
        materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(tex),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        })
    });
    let overlay_mat = mats[0].clone();
    commands.insert_resource(CrackMats(mats));
    commands.spawn((
        Mesh3d(meshes.add(Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))),
        MeshMaterial3d(overlay_mat),
        CrackOverlay,
        Visibility::Hidden,
        Transform::default(),
    ));
}

/// Draws crack texture over the block currently being mined; the stage
/// advances with accumulated hits and the overlay hides once damage decays.
/// Slightly oversized so it wraps the block faces without z-fighting.
fn crack_overlay(
    time: Res<Time>,
    damage: Res<BlockDamage>,
    mats: Res<CrackMats>,
    mut q: Query<
        (
            &mut Visibility,
            &mut MeshMaterial3d<StandardMaterial>,
            &mut Transform,
        ),
        With<CrackOverlay>,
    >,
) {
    let Ok((mut vis, mut mat, mut t)) = q.single_mut() else {
        return;
    };
    let now = time.elapsed_secs();
    let active = damage
        .anchor
        .filter(|_| now - damage.last_hit < MINING_DECAY);
    if let Some(anchor) = active {
        let ext = damage.extent.max(1) as f32;
        t.translation = anchor.as_vec3() + Vec3::splat(ext / 2.0);
        t.scale = Vec3::splat(ext * 1.004);
        let hits_taken = (damage.total - damage.left).max(1);
        let stage = (hits_taken - 1).clamp(0, 2) as usize;
        *mat = MeshMaterial3d(mats.0[stage].clone());
        *vis = Visibility::Visible;
    } else {
        *vis = Visibility::Hidden;
    }
}
