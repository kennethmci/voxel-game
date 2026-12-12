# Player Controls (`voxel_client::player`)

First-person controller: camera = player entity (transform is the EYE
position), fly/walk movement with voxel-grid collision, DDA block
interaction, selection gizmo, gamepad support, and a center-screen
crosshair. Installed via `player::build(app)`;
`player::spawn(commands, &TerrainConfig)` places the player standing on the
surface at world origin — feet at `surface_height(0,0) + 1` (the top face
of the surface block; spawning at `h` embeds the box in solid ground and
every move candidate collides), walk mode, yaw 45°.

## Keyboard + mouse bindings

| input | action |
|---|---|
| left click (first) | grab the mouse + hide the cursor (look controls activate; Wayland only delivers raw mouse motion while grabbed) |
| Esc / O | toggle real-time Graphics Settings screen (unlocks cursor; Resume / Quit Game inside) |
| F3 | toggle top-left debug HUD visibility |
| mouse | look (yaw free, pitch clamped ±89°) |
| mouse wheel | cycle active hotbar block slot |
| W/A/S/D | move in the yaw plane |
| Space | fly up / jump (walk, when grounded) / swim up (in water) |
| Shift | fly down |
| F | toggle fly ↔ walk |
| 1..9 | select hotbar block slot (Stone, Dirt, Grass, Wood, Lantern, Glowstone, Snow, Cliff Rock, Sand) |
| Tab / R / [ / ] | cycle selected block size S1 / S2 / S4 (`Hotbar::size` / `SelectedSize`) |
| F6 | cycle weather target (debug; disables the auto-cycle) |
| Shift+1 / 2 / 3 / 4 | snap weather to clear / overcast / rain / storm (debug; plain `1..9` select hotbar slots) |
| left click (grabbed) | break the targeted block (whole block, any size) — takes multiple hits |
| right click (grabbed) | place the active hotbar block at the selected size flush to the face |

## Block breaking & placement rules

- **Multi-hit breaking**: each hit removes one "health point" from the
  targeted block — 2 hits for S1, 3 for S2, 4 for S4 (`hits_to_break`).
  Held buttons repeat at 4/s (`REPEAT_INTERVAL` 0.25 s; first press is
  immediate). Damage is tracked per block anchor in the transient
  `BlockDamage` resource and resets after 2.5 s without a hit
  (`MINING_DECAY`) or when you switch targets — it is mining focus, not
  persistent world state. The selection wireframe reddens as damage
  accumulates.
- **Placement never traps the player**: a placement whose block AABB would
  intersect the player collision box (0.6 × 1.8 at the feet) is rejected
  (`block_intersects_player`), so holding place against your feet can no
  longer bury you inside the new block. Placement also repeats at 4/s
  while held.

## Mining & break visuals

- **Crack overlay**: while a block is being mined, a slightly oversized
  (×1.004) alpha-blended cube with a procedural crack texture
  (`textures::crack_texture(stage)`, stages 0–2, `unlit`) wraps the block.
  Stage = hits taken − 1, so the first hit shows the lightest crack pattern.
  The overlay hides when damage decays.
- **Break debris** (`debris.rs`): destroying a block spawns 4 quarter-size
  cubes (one per quadrant, random rotation + outward/upward velocity, tinted
  with `block_color(id)`). They fall with gravity, axis-separated AABB
  collision vs the voxel grid (bounce 0.3, friction on ground contact),
  spin with damped angular velocity, and once settled (speed < 0.25 for
  0.4 s) fade out over 0.6 s and despawn. Hard 12 s lifetime cap prevents
  leaks. Per-piece materials exist only to animate alpha.

## Gamepad bindings (Xbox 360-style, via `bevy_gilrs`)

| input | action |
|---|---|
| left stick | move in the yaw plane — analog: speed scales with tilt (deadzone 0.15 rescaled to 0, full push = full speed) |
| right stick | look (2.6 rad/s, deadzone 0.15; gilrs stick-up = +Y) |
| A (South) | fly up / jump (walk, when grounded); **double-tap toggles fly ↔ walk** |
| B (East) | fly down |
| X (West) | toggle fly ↔ walk |
| Y (North) | cycle block size S1 → S2 → S4 |
| LB / RB (or D-Pad Left / Right) | cycle active hotbar block slot |
| LT | break targeted block (analog, > 0.3; works un-grabbed) |
| RT | place active hotbar block (analog, > 0.3; works un-grabbed) |
| Start | toggle real-time Graphics Settings screen (inside Settings: D-Pad/Left Stick navigates, Left/Right/LB/RB/A changes options, B/Start resumes) |
| (landing) | rumble pulse, strength ∝ impact speed |

Only the first connected gamepad is used (`gamepads.iter().next()`).
Gilrs auto-detects hot-plug; no restart needed.

Pointer grab is click-to-lock (`PointerGrab` resource, Minecraft-style):
the grabbing click does not edit blocks — mouse block interaction only runs
once grabbed. Grab sets `CursorOptions.grab_mode = Locked` **and
`visible = false`** (X11 falls back to Confined). Mouse deltas come from
`MessageReader<MouseMotion>` (0.20 events are *messages*).

## Crosshair

A small white plus (two 3px bars in a 15×15 frame) centered on screen,
spawned at Startup under a full-screen flex root `Node`. Visible only while
`PointerGrab` is set (`crosshair_visibility`) — it marks the camera-center
aim ray, which is what block interaction uses, not the OS cursor.
Requires the `bevy_ui_render` feature (see `bevy-020-gotchas.md`).

## Debug HUD

A top-left `Text` line (`spawn_debug_hud` / `update_debug_hud`) always
visible in interactive mode:

`pos x, y, z   chunk cx,cz   yaw ±Ndeg   pitch ±Ndeg   fps N`

Exact camera position + look angles + smoothed FPS (`FrameTimeDiagnostics
Plugin`), so a shared screenshot pins the vantage point for reproduction.
Text rendering needs the `bevy_text` + `default_font` bevy features (with
`default-features = false` text is silently invisible — see
`bevy-020-gotchas.md`). The `°` glyph is missing from the FiraMono subset,
hence `deg`.

## Swimming & underwater (`water.rs` coupling)

Collision uses `blocks::is_collidable`, so water is swim-through (solids only
collide). `apply_movement` samples fluid cells at the eye, waist, and feet
each frame and publishes `water::UnderwaterState { body_in_water,
eyes_submerged, depth }`:

- **`body_in_water` (not flying):** gravity drops to `GRAVITY × 0.25`, vertical
  drag `×(1 − 2.5·dt)`, sink speed capped at −4 / swim-up at +4.5, holding
  `Space`/A kicks upward (+14·dt), horizontal speed drops to `WALK_SPEED ×
  0.55`, and a fresh `Space` press while not fully submerged gives a
  `JUMP_SPEED × 0.7` boost so you can hop onto shore blocks.
- **`eyes_submerged`:** `water::sync_underwater_fog` collapses the block
  material's fog to `2..36` units of deep blue-green and `underwater_overlay`
  fades in a full-screen cyan tint (alpha `0.10 + 0.02·depth`, capped 0.30);
  both restore the instant the camera breaches the surface.
- Interaction rays pass through water by default (`raycast::RaycastFilter::
  hit_fluids = false`), so digging and placing work while submerged.

## Constants (player.rs)

`GRAVITY 24`, `JUMP_SPEED 8`, `FLY_SPEED 20`, `WALK_SPEED 6`,
`EYE_HEIGHT 1.62`, collision box 0.6 wide × 1.8 tall (feet at
`transform − EYE_HEIGHT`), interaction range 8.0, dt clamped to 50 ms,
`GAMEPAD_LOOK_SPEED 2.6`, `GAMEPAD_DEADZONE 0.15`, `RUMBLE_MIN_IMPACT 6.0`,
`REPEAT_INTERVAL 0.25`, `MINING_DECAY 2.5`, `DOUBLE_TAP_WINDOW 0.25`, hits-to-break 2/3/4 (S1/S2/S4).

## Systems (Update, chained)

1. `mouse_look` — integrate `MouseMotion` deltas into yaw/pitch.
2. `gamepad_look` — right-stick yaw/pitch (same clamp as mouse).
3. `grab_on_click` — first left click sets `CursorOptions.grab_mode = Locked`,
   `visible = false`, and flips `PointerGrab`.
4. `apply_movement` — wish-velocity from keys **and left stick** (stick
   magnitude via `analog_magnitude` scales speed 0–1; keyboard is digital
   1.0, both active takes the max); fly: direct 3-axis velocity; walk:
   gravity + jump. Double-tapping A (within `DOUBLE_TAP_WINDOW` 0.25 s)
   toggles fly and is consumed so a triple-tap can't toggle twice.
   Integrate **axis-by-axis** with `box_collides` (AABB vs solid cells,
   ±0.3 x/z, feet..feet+1.8 y) so you slide along walls; downward collision
   sets `grounded` and records `impact_speed` for the rumble system. Also
   handles fly toggle (F/X), size select (1/2/3, Y cycles), and gamepad
   jump/up/down.
5. `exit_on_escape` — `Escape` or gamepad Start → `AppExit::Success`.
6. `landing_rumble` — if `impact_speed > 6`, write
   `GamepadRumbleRequest::Add` (120 ms, intensity `impact/30` clamped
   0.15–0.7, weak motor at half) then reset `impact_speed`.
7. `update_streaming_center` — player pos → chunk coord for terrain streaming.
8. `selection_gizmo` — raycast from eye; `gizmos.cube` wireframe sized to
   the hit block's actual extent, center nudged `extent/2 + 0.004` along
   the face normal to avoid z-fighting.
9. `block_interaction` — mouse buttons only while grabbed; gamepad triggers
   (`LeftTrigger`/`LeftTrigger2` break, `RightTrigger`/`RightTrigger2`
   place) work regardless of grab state. Rate-limited to 4 actions/s while
   held. Break: raycast → decrement `BlockDamage` for `hit.block_anchor`
   (fresh target restarts at `hits_to_break(size)`); at 0 hits left →
   `remove_block_at(hit_cell)` and clear the damage state, spawning break
   debris (`debris::spawn_break`) tinted with the block's palette color.
   Place: `placement_anchor(hit, SelectedSize)` → skipped if the block
   would intersect the player box, else `place_block(anchor, 1, size)`
   (other errors silently ignored, e.g. obstructed).
10. `crack_overlay` — positions and scales the crack cube over the actively
    mined block and advances its stage (0–2), hiding it once damage decays.
11. `crosshair_visibility` — crosshair `Visibility` follows `PointerGrab`.
12. `update_debug_hud` — updates the top-left position, chunk, yaw/pitch,
    and smoothed FPS text.

Startup spawns the underwater tint, crosshair, crack overlay, and debug HUD
(`spawn_underwater_tint`, `spawn_crosshair`, `spawn_crack_overlay`,
`spawn_debug_hud`).
`debris::build(app)` also registers `debris_physics` (unchained `Update`).
All world access goes through `SharedWorld`'s mutex, locked per system,
never across systems.

## Notes / known simplifications

- No collision against unloaded chunks (they read as air — you can fall
  through ungenerated terrain in walk mode). Chunk unloading beyond the
  Lod0 radius is handled by `lod_manager::unload_far_lod0`.
- Placement material is hardcoded stone (id 1); a hotbar would extend
  `SelectedSize` into a (id, size) selection.
- No mouse un-grab path (Escape quits instead); re-grab is not needed since
  the cursor stays hidden once grabbed.
