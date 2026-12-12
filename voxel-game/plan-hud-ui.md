# Plan: Minecraft-Style On-Screen HUD (Hotbar, Selected Item & Time Display)

## 1. Goal & Scope

Add a clean, crisp, Minecraft-inspired on-screen HUD in `voxel_client` that lets the player:
- **See and select placeable block materials & sizes** via a bottom-center **Hotbar** (slots 1–9) with rendered block icons, active slot highlight, block-size badge (`1×1` / `2×2` / `4×4`), and a brief fading **selected item name toast** when switching slots.
- **Read the current in-game time of day** via a compact **Clock widget** (top-right or hotbar-adjacent) displaying a visual **sun/moon sky dial** plus formatted 24h game time (e.g. `Day 1  07:40`) synchronized with `DayNight`.
- **Keep the architecture generalized & maintainable**: separate UI presentation (`hud.rs`) from gameplay state (`SelectedItem` / `Hotbar` resource), reactive change-detection updates (zero per-frame text allocations when nothing changed), and clean keyboard + mouse-wheel + gamepad controls.

---

## 2. Current State & Cross-Feature Hooks

### What exists today
- `Cargo.toml` already enables `bevy_ui`, `bevy_ui_render`, `bevy_text`, and `default_font` (all four are required in Bevy 0.20 — see `docs/bevy-020-gotchas.md`!).
- `crates/voxel_client/src/player.rs`:
  - Tracks `SelectedSize` (`S1` / `S2` / `S4`, switched via `1/2/3` or gamepad `Y`).
  - Hardcodes placement material to stone (`place_block(anchor, 1, size)`).
  - Spawns a center crosshair (`spawn_crosshair`) and a top-left debug HUD (`spawn_debug_hud` / `update_debug_hud`).
- `crates/voxel_client/src/textures.rs`:
  - Owns `block_color(id)` and the procedural 16×16 speckle pattern for every `block_id` (`1` Stone, `2` Dirt, `3` Grass, `4` Wood, `5` Lantern, `6` Glowstone, plus any future blocks).
- `crates/voxel_client/src/material.rs`:
  - Owns `DayNight { day_length_secs, time }`.

### Hooks for other plans
- **Terrain (`plan-terrain-mountains-cliffs.md`) & Water (`plan-water-volumes.md`)**: as new block IDs (`SNOW`, `CLIFF_ROCK`, `SAND`, `WATER`) are added, registering them in a single `ItemCatalog` / `HOTBAR_DEFAULTS` table automatically gives them icons, names, and hotbar slots with zero UI code changes.
- **Day-Night (`plan-day-night-clouds.md`)**: if `DayNight` gains `day_count`, the clock widget displays `Day N` alongside `HH:MM` and the sun/moon icon; until then, it derives `HH:MM` and phase directly from `DayNight.time`.
- **Rain & Weather (`plan-rain-weather.md`)**: optional small weather indicator badge next to the clock (`Clear` / `Rain` / `Storm`) when `Option<Res<WeatherState>>` is present.

---

## 3. Architecture & Data Flow

```
Hotbar / Selection State (Resource, in player.rs or hud.rs):
  - slots: Vec<HotbarSlot>   (e.g. 9 slots: Stone, Dirt, Grass, Wood, Lantern, Glowstone, ...)
  - active_slot: usize       (0..slots.len())
  - selected_size: BlockSize (S1 / S2 / S4)
  - toast_timer: f32         (fades out item name label 2.0s after switching)
       │
       ├──► Input System (update_hotbar_selection):
       │      - Keys 1..=9 -> select slot 0..8
       │      - MouseWheel (MessageReader<MouseWheel>) -> cycle active_slot
       │      - Gamepad LeftTrigger/Bumper (LB/RB or DPadLeft/DPadRight) -> cycle active_slot
       │      - Keys Z/X/C or Q/E (or Shift+1/2/3 / Tab) + Gamepad Y -> cycle BlockSize (S1/S2/S4)
       │        (Keep bindings ergonomic and clearly documented in docs/player-controls.md!)
       │
       ├──► block_interaction (player.rs):
       │      Reads `hotbar.active_block_id()` and `hotbar.selected_size` instead of hardcoded `1`!
       │
       └──► HUD Sync Systems (hud.rs, reactive via is_changed()):
              1. sync_hotbar_ui: updates active slot border highlight, slot scale/tint, size badge, item toast
              2. sync_clock_ui: formats `HH:MM` (updates Text only when displayed minute changes!) +
                 positions sun/moon indicator along the dial & tints dial sky strip by DayNight.time
```

---

## 4. Detailed Implementation Steps

### Step 1: Block Metadata & Procedural Isometric Icons (`textures.rs`)
1. Add a clean metadata lookup in `textures.rs` (or `hud.rs`):
   - `block_name(id: u16) -> &'static str` (`1 -> "Stone"`, `2 -> "Dirt"`, `3 -> "Grass"`, `4 -> "Wood"`, `5 -> "Lantern"`, `6 -> "Glowstone"`, etc.).
2. Generate crisp **32×32 procedural isometric block icon `Image`s** at startup (`block_icon_image(id: u16) -> Image`):
   - Renders a mini 3-face isometric cube (top face `1.0×` brightness, left face `0.80×`, right face `0.62×`) using the exact same `speckle()` + `block_color(id)` from `textures.rs` on a transparent background, with nearest-neighbor sampling (`ImageSamplerDescriptor::nearest()`).
   - Why procedural icons instead of external PNGs? Zero asset-file maintenance, 100% consistent with in-world textures, works automatically for every new `block_id`, and takes < 0.2 ms at startup!
   - Also generate two tiny 16×16 pixel-art icons for the clock widget: **Sun** (warm golden pixel disc with rays) and **Moon** (pale silver crescent).

### Step 2: `Hotbar` Resource & Input Rebinding (`crates/voxel_client/src/hud.rs` + `player.rs`)
1. Replace/extend `SelectedSize` with a generalized `Hotbar` resource:
   ```rust
   pub struct HotbarSlot {
       pub block_id: u16,
       pub label: &'static str,
   }

   #[derive(Resource)]
   pub struct Hotbar {
       pub slots: Vec<HotbarSlot>,
       pub active: usize,
       pub size: BlockSize,
       pub toast_remaining: f32,
   }
   ```
   - Default slots: `[Stone(1), Dirt(2), Grass(3), Wood(4), Lantern(5), Glowstone(6)]` (padded or dynamically sized up to 9 slots as new blocks exist).
2. Update input bindings cleanly:
   - **Number keys `1`..`9`**: select hotbar slot `0..8` (standard Minecraft ergonomics!).
   - **Mouse scroll wheel** (`MessageReader<MouseWheel>`): scroll up/down cycles `active` modulo `slots.len()`.
   - **Block size `S1 / S2 / S4`**: `Tab` or `[` / `]` (or `R`) cycles `S1 → S2 → S4` on keyboard (and `Q` / `E` or `GamepadButton::West`/`North` — keep gamepad `Y` for size cycle and `LeftThumb`/`DPadLeft`/`DPadRight` or `LeftBumper`/`RightBumper` for hotbar slots so existing gamepad muscle memory stays intuitive).
   - Update `player::block_interaction` to place `hotbar.active_block_id()` at `hotbar.size`.

### Step 3: Minecraft-Style UI Layout (`crates/voxel_client/src/hud.rs`)
Build a modular, responsive `bevy_ui` hierarchy spawned once at `Startup` (only in interactive mode — **not** in `--smoke-test` or `--smoke-test-lod` so smoke tests stay clean!):

1. **Bottom-Center Hotbar Container**:
   - Anchored at `bottom: Val::Px(18.0)`, horizontally centered (`justify_content: Center`, `align_items: FlexEnd`).
   - Vertical flex column containing:
     1. **Selected Item Toast** (above hotbar, `margin_bottom: 6px`): centered text showing e.g. `Lantern  [2x2]`, smoothly fading `TextColor` alpha to `0.0` during the last `0.5s` of `toast_remaining`.
     2. **Hotbar Bar**: dark translucent backing (`rgba(0.08, 0.09, 0.11, 0.78)`), subtle 2px outer border, horizontal flex row of `52×52px` slots (`gap: 4px`, `padding: 4px`):
        - Each slot has:
          - Slot background (`rgba(0.16, 0.18, 0.22, 0.85)`) + 2px border (muted gray when inactive, bright crisp white/gold `3px` highlight when active).
          - Top-left tiny slot number (`1`..`9`, `font_size: 10.0`, dim gray).
          - Centered `34×34px` `ImageNode` displaying the block's procedural isometric icon.
        - **Block Size Pill** attached immediately to the right of the hotbar: shows `1x1`, `2x2`, or `4x4` with a mini scale indicator so the engine's signature multi-scale mechanic is always front and center!

2. **Top-Right Time & Sky Clock Widget**:
   - Anchored at `top: Val::Px(12.0), right: Val::Px(14.0)`.
   - Compact dark translucent pill (`rgba(0.08, 0.09, 0.11, 0.72)`, `padding: 6px 10px`, `border: 1px solid rgba(1,1,1,0.18)`), horizontal flex row:
     - **Sky Dial Box** (`28×28px`, `overflow: Overflow::clip()`): background color dynamically tints with `DayNight.time` (deep indigo at night, warm orange at dawn/dusk, sky blue at noon), holding the Sun or Moon `ImageNode` positioned vertically by `sun_altitude_at(time)`!
     - **Time Text**: `HH:MM` (e.g. `07:40`) + phase label (`Dawn` / `Day` / `Dusk` / `Night`), using ASCII-only characters (remember FiraMono default font omits `°` and fancy Unicode symbols!).

3. **Debug HUD Toggle**:
   - Keep the existing top-left debug HUD (`pos / chunk / yaw / pitch / fps`), optionally toggleable with `F3` (visible by default so `VOXEL_SHOT=1` still captures coordinates + FPS).

### Step 4: Pure Time Formatting & Change-Driven Updates
- Pure helper `format_game_time(normalized_time: f32) -> (u8, u8, &'static str)`:
  - `0.00 -> (0, 0, "Night")`, `0.25 -> (6, 0, "Dawn")`, `0.50 -> (12, 0, "Day")`, `0.75 -> (18, 0, "Dusk")`.
- Store `last_minute: Local<u16>` in `sync_clock_ui` so `Text` is only mutated when the displayed minute actually ticks (zero string allocations on 99% of frames!).
- In `sync_hotbar_ui`, guard slot border updates behind `hotbar.is_changed()`, only ticking toast alpha when `hotbar.toast_remaining > 0.0`.

---

## 5. Performance & Generalization Strategy

- **Zero per-frame allocations**: hotbar nodes are spawned once at startup and updated in place via marker components (`HotbarSlotNode(usize)`, `ItemToastText`, `SizeBadgeText`, `ClockTimeText`, `ClockDialBg`, `ClockCelestialIcon`).
- **Change-detection gated**: UI systems do zero work on frames where the player didn't switch items and the game minute didn't tick.
- **Data-driven hotbar**: adding new blocks from terrain/water plans requires only appending to the `Hotbar` slot list and `block_name()` — icons, borders, keybinds, and placement all work automatically.
- **Clean separation**: `hud::build(app)` is a self-contained plugin module registered in `main.rs::build_interactive`, leaving `--smoke-test` and `--smoke-test-lod` completely uncluttered.

---

## 6. Bevy 0.20 & Repo Gotchas Checklist

- **`bevy_ui_render` + `bevy_text` + `default_font`**: already in `Cargo.toml` — do not drop them; without `bevy_ui_render` UI nodes are silently invisible!
- **FiraMono glyph set**: the bundled default font omits `°`, `×` (verify `×` — safest to use plain ASCII `x` as in `1x1`, `2x2`, `4x4`, matching `deg` in `player.rs`!).
- **Bevy 0.20 `EntityCommands`**: no `add_child`/`with_child` on `EntityCommands` — use `children![...]` macro (if available in 0.20) or `commands.entity(parent).queue(|mut e: EntityWorldMut| { e.add_child(child); })` as documented in `docs/bevy-020-gotchas.md`.
- **Bevy 0.20 input events are messages**: read scroll wheel via `MessageReader<bevy::input::mouse::MouseWheel>`, NOT `EventReader`.
- **ImageNode**: in Bevy 0.20, UI images use `ImageNode::new(handle)` alongside `Node`.

---

## 7. Verification Gates & Deliverables

1. **Unit tests (`cargo test`)**:
   - `hud`: `format_game_time` across midnight wrap (`0.0`, `0.25`, `0.5`, `0.75`, `0.999`), `Hotbar` wrap-around cycling forward/backward, `block_icon_image` produces valid `32×32` `Rgba8UnormSrgb` with non-zero alpha pixels.
2. **Visual gates**:
   - `cargo run -p voxel_client -- --smoke-test` → `smoke_test.png` unaffected (no HUD in diorama), exit 0, zero `ERROR` logs.
   - `VOXEL_SHOT=1 cargo run -p voxel_client` → inspect `hud_check.png`: verify bottom-center hotbar with crisp isometric block icons, active highlight border, `1x1`/`2x2`/`4x4` size badge, top-right clock widget with sun/moon dial and readable `HH:MM` text, and zero overlap with crosshair or debug HUD.
   - Interactive test: scroll wheel / `1`–`6` switches block material and updates placed block type (e.g. placing a glowing Lantern at night!), size cycle switches `1x1`/`2x2`/`4x4`, toast fades cleanly.
3. **Docs to update**: `docs/player-controls.md` (new hotbar/size bindings + HUD section), `docs/architecture.md`.
4. **Commit**: single clean commit once all gates pass.
