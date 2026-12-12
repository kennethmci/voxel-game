//! Minecraft-style on-screen HUD (hotbar, block-size pill, item toast,
//! top-right sky/time clock + weather badge) and real-time Graphics Settings
//! screen (`Esc` / `O` / gamepad `Start`).
//!
//! Only installed in interactive mode (`main.rs::build_interactive`), keeping
//! `--smoke-test` and `--smoke-test-lod` completely uncluttered.

use bevy::app::AppExit;
use bevy::ecs::system::SystemParam;
use bevy::input::gamepad::{Gamepad, GamepadButton};
use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use bevy::window::{
    CursorGrabMode, CursorOptions, MonitorSelection, PrimaryWindow, WindowMode,
};
use voxel_core::blocks;
use voxel_core::types::BlockSize;
use voxel_core::vegetation::{VegLodConfig, VegQuality};

use crate::atmosphere::{AtmosphereState, DayNight};
use crate::lighting::{LightingConfig, LightingQuality};
use crate::lod_manager::{LodConfig, LodQuality, LodWorldManager};
use crate::player::{DebugHud, PointerGrab, SelectedSize};
use crate::sky::{CloudConfig, CloudQuality};
use crate::textures;
use crate::vegetation_manager::VegLodManager;
use crate::water::{WaterConfig, WaterQuality};
use crate::weather::{WeatherConfig, WeatherKind, WeatherQuality, WeatherState};
use crate::world_sync::{StreamConfig, StreamQuality, TerrainStream};

/// One slot in the player's hotbar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotbarSlot {
    pub block_id: u16,
    pub label: &'static str,
}

/// Active block selection + multi-scale block size + fading item toast.
#[derive(Resource, Debug)]
pub struct Hotbar {
    pub slots: Vec<HotbarSlot>,
    pub active: usize,
    pub size: BlockSize,
    pub toast_remaining: f32,
}

const TOAST_DURATION: f32 = 2.2;

impl Default for Hotbar {
    fn default() -> Self {
        let ids = [
            blocks::STONE,
            blocks::DIRT,
            blocks::GRASS,
            blocks::WOOD,
            blocks::LANTERN,
            blocks::GLOWSTONE,
            blocks::SNOW,
            blocks::CLIFF_ROCK,
            blocks::SAND,
        ];
        let slots = ids
            .into_iter()
            .map(|id| HotbarSlot {
                block_id: id,
                label: textures::block_name(id),
            })
            .collect();
        Self {
            slots,
            active: 0,
            size: BlockSize::S1,
            toast_remaining: TOAST_DURATION,
        }
    }
}

impl Hotbar {
    pub fn active_slot(&self) -> HotbarSlot {
        self.slots[self.active.min(self.slots.len().saturating_sub(1))]
    }

    pub fn active_block_id(&self) -> u16 {
        self.active_slot().block_id
    }

    pub fn select(&mut self, index: usize) {
        if index < self.slots.len() && self.active != index {
            self.active = index;
            self.toast_remaining = TOAST_DURATION;
        }
    }

    pub fn cycle(&mut self, delta: isize) {
        if self.slots.is_empty() {
            return;
        }
        let n = self.slots.len() as isize;
        self.active = (self.active as isize + delta).rem_euclid(n) as usize;
        self.toast_remaining = TOAST_DURATION;
    }

    pub fn cycle_size(&mut self, forward: bool) {
        self.size = match (self.size, forward) {
            (BlockSize::S1, true) | (BlockSize::S4, false) => BlockSize::S2,
            (BlockSize::S2, true) | (BlockSize::S1, false) => BlockSize::S4,
            (BlockSize::S4, true) | (BlockSize::S2, false) => BlockSize::S1,
        };
        self.toast_remaining = TOAST_DURATION;
    }

    pub fn size_label(&self) -> &'static str {
        match self.size {
            BlockSize::S1 => "1x1",
            BlockSize::S2 => "2x2",
            BlockSize::S4 => "4x4",
        }
    }
}

/// Global UI overlay state: settings modal visibility, controller focus row,
/// and debug HUD toggle.
#[derive(Resource, Debug)]
pub struct UiState {
    pub settings_open: bool,
    pub show_debug: bool,
    /// Focused row index in the Settings screen (`0..SETTINGS_ROW_COUNT`).
    pub settings_focus: usize,
    /// Focused button on the footer row (`0 = Resume, 1 = Quit`).
    pub footer_focus: usize,
}

const SETTINGS_ROW_COUNT: usize = 10;

impl Default for UiState {
    fn default() -> Self {
        Self {
            settings_open: false,
            show_debug: true,
            settings_focus: 0,
            footer_focus: 0,
        }
    }
}

/// Cached celestial icons for the top-right clock dial.
#[derive(Resource)]
struct ClockIcons {
    sun: Handle<Image>,
    moon: Handle<Image>,
}

/// Human-readable weather name for the HUD clock pill.
fn weather_label(kind: WeatherKind) -> &'static str {
    match kind {
        WeatherKind::Clear => "Clear",
        WeatherKind::Overcast => "Overcast",
        WeatherKind::Rain => "Rain",
        WeatherKind::Storm => "Storm",
    }
}

/// Pure time formatter: maps `DayNight.time` in `[0, 1)` to `(hour, minute, phase)`.
/// `0.00 -> 00:00 Night`, `0.25 -> 06:00 Dawn`, `0.50 -> 12:00 Day`, `0.75 -> 18:00 Dusk`.
pub fn format_game_time(normalized_time: f32) -> (u8, u8, &'static str) {
    let t = normalized_time.rem_euclid(1.0);
    let total_mins = (t * 24.0 * 60.0).floor() as u32 % (24 * 60);
    let hour = (total_mins / 60) as u8;
    let minute = (total_mins % 60) as u8;
    let phase = match hour {
        5..=7 => "Dawn",
        8..=16 => "Day",
        17..=19 => "Dusk",
        _ => "Night",
    };
    (hour, minute, phase)
}

/// Installs the HUD + real-time Graphics Settings screen.
pub fn build(app: &mut App) {
    app.init_resource::<Hotbar>()
        .init_resource::<UiState>()
        .add_systems(Startup, (spawn_hud, spawn_settings_menu))
        .add_systems(
            Update,
            (
                toggle_settings_menu,
                toggle_debug_hud,
                update_hotbar_input,
                sync_hotbar_ui,
                sync_clock_ui,
                handle_settings_buttons,
                sync_settings_ui,
            )
                .chain(),
        );
}

// -- Bevy 0.20 child-attach helper -------------------------------------------

fn attach(commands: &mut Commands, parent: Entity, child: Entity) {
    commands.entity(parent).queue(move |mut e: EntityWorldMut| {
        e.add_child(child);
    });
}

// -- Marker components -------------------------------------------------------

#[derive(Component)]
struct HotbarSlotNode(usize);

#[derive(Component)]
struct ItemToastText;

#[derive(Component)]
struct SizeBadgeText;

#[derive(Component)]
struct ClockTimeText;

#[derive(Component)]
struct ClockWeatherText;

#[derive(Component)]
struct ClockDialBg;

#[derive(Component)]
struct ClockCelestialIcon;

#[derive(Component)]
struct SettingsOverlay;

#[derive(Component)]
struct SettingRow(usize);

/// Identifies which graphics knob or action a settings button controls.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum SettingAction {
    Lighting(LightingQuality),
    Water(WaterQuality),
    Clouds(CloudQuality),
    Lod(LodQuality),
    Vegetation(VegQuality),
    WeatherQual(WeatherQuality),
    Streaming(StreamQuality),
    WeatherSet(WeatherKind),
    WeatherAuto,
    Fullscreen(bool),
    Resume,
    Quit,
}

// -- Palette constants -------------------------------------------------------

const PANEL_BG: Color = Color::srgba(0.07, 0.08, 0.11, 0.84);
const SLOT_BG: Color = Color::srgba(0.15, 0.17, 0.21, 0.88);
const SLOT_ACTIVE_BG: Color = Color::srgba(0.24, 0.27, 0.34, 0.96);
const BORDER_DIM: Color = Color::srgba(0.36, 0.40, 0.48, 0.65);
const BORDER_ACTIVE: Color = Color::srgba(0.98, 0.88, 0.42, 1.0);
const BTN_IDLE: Color = Color::srgba(0.16, 0.18, 0.24, 0.92);
const BTN_HOVER: Color = Color::srgba(0.24, 0.28, 0.37, 0.96);
const BTN_SELECTED: Color = Color::srgba(0.22, 0.48, 0.82, 0.98);
const BTN_DANGER: Color = Color::srgba(0.55, 0.16, 0.16, 0.92);
const BTN_DANGER_HOVER: Color = Color::srgba(0.72, 0.22, 0.22, 0.98);

// -- Startup: HUD ------------------------------------------------------------

fn spawn_hud(
    mut commands: Commands,
    hotbar: Res<Hotbar>,
    mut images: ResMut<Assets<Image>>,
) {
    let sun_handle = images.add(textures::sun_icon_image());
    let moon_handle = images.add(textures::moon_icon_image());
    commands.insert_resource(ClockIcons {
        sun: sun_handle.clone(),
        moon: moon_handle,
    });

    // 1. Bottom-center Hotbar + Toast + Size Pill
    let bottom_root = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                right: Val::Px(0.0),
                bottom: Val::Px(16.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::FlexEnd,
                row_gap: Val::Px(6.0),
                ..default()
            },
            ZIndex(5),
        ))
        .id();

    let toast = commands
        .spawn((
            Text::new(format!("{}  [{}]", hotbar.active_slot().label, hotbar.size_label())),
            TextFont::from_font_size(15.0),
            TextColor(Color::srgba(1.0, 0.98, 0.90, 1.0)),
            ItemToastText,
        ))
        .id();
    attach(&mut commands, bottom_root, toast);

    let bar_row = commands
        .spawn(Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .id();
    attach(&mut commands, bottom_root, bar_row);

    let hotbar_frame = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(4.0),
                padding: UiRect::all(Val::Px(5.0)),
                border: UiRect::all(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(PANEL_BG),
            BorderColor::all(BORDER_DIM),
        ))
        .id();
    attach(&mut commands, bar_row, hotbar_frame);

    for (idx, slot) in hotbar.slots.iter().enumerate() {
        let icon = images.add(textures::block_icon_image(slot.block_id));
        let active = idx == hotbar.active;
        let slot_node = commands
            .spawn((
                Node {
                    width: Val::Px(50.0),
                    height: Val::Px(50.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    border: UiRect::all(Val::Px(if active { 2.5 } else { 1.5 })),
                    ..default()
                },
                BackgroundColor(if active { SLOT_ACTIVE_BG } else { SLOT_BG }),
                BorderColor::all(if active { BORDER_ACTIVE } else { BORDER_DIM }),
                HotbarSlotNode(idx),
            ))
            .id();
        attach(&mut commands, hotbar_frame, slot_node);

        let img = commands
            .spawn((
                Node {
                    width: Val::Px(34.0),
                    height: Val::Px(34.0),
                    ..default()
                },
                ImageNode::new(icon),
            ))
            .id();
        attach(&mut commands, slot_node, img);

        let num = commands
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(3.0),
                    top: Val::Px(1.0),
                    ..default()
                },
                Text::new(format!("{}", idx + 1)),
                TextFont::from_font_size(10.0),
                TextColor(Color::srgba(0.82, 0.85, 0.90, 0.85)),
            ))
            .id();
        attach(&mut commands, slot_node, num);
    }

    // Block size badge right next to the hotbar
    let size_pill = commands
        .spawn((
            Node {
                height: Val::Px(60.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(PANEL_BG),
            BorderColor::all(BORDER_DIM),
        ))
        .id();
    attach(&mut commands, bar_row, size_pill);

    let size_cap = commands
        .spawn((
            Text::new("SIZE [Tab]"),
            TextFont::from_font_size(9.0),
            TextColor(Color::srgba(0.68, 0.72, 0.80, 0.9)),
        ))
        .id();
    attach(&mut commands, size_pill, size_cap);

    let size_val = commands
        .spawn((
            Text::new(hotbar.size_label()),
            TextFont::from_font_size(18.0),
            TextColor(BORDER_ACTIVE),
            SizeBadgeText,
        ))
        .id();
    attach(&mut commands, size_pill, size_val);

    // 2. Top-right Clock + Sky Dial + Weather Badge + Settings Hint
    let top_right = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(12.0),
                right: Val::Px(14.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::FlexEnd,
                row_gap: Val::Px(4.0),
                ..default()
            },
            ZIndex(5),
        ))
        .id();

    let clock_pill = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(10.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                border: UiRect::all(Val::Px(1.5)),
                ..default()
            },
            BackgroundColor(PANEL_BG),
            BorderColor::all(BORDER_DIM),
        ))
        .id();
    attach(&mut commands, top_right, clock_pill);

    let dial = commands
        .spawn((
            Node {
                width: Val::Px(28.0),
                height: Val::Px(28.0),
                overflow: Overflow::clip(),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.0)),
                ..default()
            },
            BackgroundColor(Color::srgb(0.22, 0.48, 0.78)),
            BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.25)),
            ClockDialBg,
        ))
        .id();
    attach(&mut commands, clock_pill, dial);

    let celestial = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(16.0),
                height: Val::Px(16.0),
                left: Val::Px(5.0),
                top: Val::Px(5.0),
                ..default()
            },
            ImageNode::new(sun_handle),
            ClockCelestialIcon,
        ))
        .id();
    attach(&mut commands, dial, celestial);

    let clock_col = commands
        .spawn(Node {
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(1.0),
            ..default()
        })
        .id();
    attach(&mut commands, clock_pill, clock_col);

    let time_text = commands
        .spawn((
            Text::new("12:00  Day"),
            TextFont::from_font_size(15.0),
            TextColor(Color::WHITE),
            ClockTimeText,
        ))
        .id();
    attach(&mut commands, clock_col, time_text);

    let weather_text = commands
        .spawn((
            Text::new("Clear  |  [Esc] Settings"),
            TextFont::from_font_size(11.0),
            TextColor(Color::srgba(0.75, 0.80, 0.88, 0.92)),
            ClockWeatherText,
        ))
        .id();
    attach(&mut commands, clock_col, weather_text);
}

// -- Startup: Real-time Graphics Settings Screen -----------------------------

fn spawn_settings_menu(mut commands: Commands) {
    let overlay = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                right: Val::Px(0.0),
                bottom: Val::Px(0.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::srgba(0.02, 0.03, 0.05, 0.56)),
            Visibility::Hidden,
            ZIndex(20),
            SettingsOverlay,
        ))
        .id();

    let card = commands
        .spawn((
            Node {
                width: Val::Px(540.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(22.0)),
                row_gap: Val::Px(10.0),
                border: UiRect::all(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.08, 0.09, 0.13, 0.94)),
            BorderColor::all(Color::srgba(0.45, 0.52, 0.66, 0.75)),
        ))
        .id();
    attach(&mut commands, overlay, card);

    let title = commands
        .spawn((
            Text::new("GRAPHICS SETTINGS"),
            TextFont::from_font_size(22.0),
            TextColor(Color::WHITE),
        ))
        .id();
    attach(&mut commands, card, title);

    let sub = commands
        .spawn((
            Text::new("Realtime updates  |  [Esc/B] Resume  |  [D-Pad/Stick] Navigate"),
            TextFont::from_font_size(11.0),
            TextColor(Color::srgba(0.68, 0.74, 0.84, 0.9)),
        ))
        .id();
    attach(&mut commands, card, sub);

    let rows: [(&str, [(SettingAction, &str); 3]); 7] = [
        (
            "Lighting, Shadows & Rays",
            [
                (SettingAction::Lighting(LightingQuality::Low), "Low"),
                (SettingAction::Lighting(LightingQuality::Medium), "Medium"),
                (SettingAction::Lighting(LightingQuality::High), "High"),
            ],
        ),
        (
            "Water & Reflections (SSR)",
            [
                (SettingAction::Water(WaterQuality::Low), "Low"),
                (SettingAction::Water(WaterQuality::Medium), "Medium"),
                (SettingAction::Water(WaterQuality::High), "High"),
            ],
        ),
        (
            "Volumetric Clouds",
            [
                (SettingAction::Clouds(CloudQuality::Low), "Low"),
                (SettingAction::Clouds(CloudQuality::Medium), "Medium"),
                (SettingAction::Clouds(CloudQuality::High), "High"),
            ],
        ),
        (
            "Draw Distance (LOD)",
            [
                (SettingAction::Lod(LodQuality::Low), "Low"),
                (SettingAction::Lod(LodQuality::Medium), "Medium"),
                (SettingAction::Lod(LodQuality::High), "High"),
            ],
        ),
        (
            "Vegetation Distance",
            [
                (SettingAction::Vegetation(VegQuality::Low), "Low"),
                (SettingAction::Vegetation(VegQuality::Medium), "Medium"),
                (SettingAction::Vegetation(VegQuality::High), "High"),
            ],
        ),
        (
            "Weather Particles",
            [
                (SettingAction::WeatherQual(WeatherQuality::Low), "Low"),
                (SettingAction::WeatherQual(WeatherQuality::Medium), "Medium"),
                (SettingAction::WeatherQual(WeatherQuality::High), "High"),
            ],
        ),
        (
            "Chunk Streaming Budget",
            [
                (SettingAction::Streaming(StreamQuality::Low), "Low"),
                (SettingAction::Streaming(StreamQuality::Medium), "Medium"),
                (SettingAction::Streaming(StreamQuality::High), "High"),
            ],
        ),
    ];

    for (row_idx, (label, buttons)) in rows.into_iter().enumerate() {
        let row = commands
            .spawn((
                Node {
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
                    border: UiRect::left(Val::Px(3.0)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                BorderColor::all(Color::NONE),
                SettingRow(row_idx),
            ))
            .id();
        attach(&mut commands, card, row);

        let lbl = commands
            .spawn((
                Text::new(label),
                TextFont::from_font_size(14.0),
                TextColor(Color::srgba(0.90, 0.92, 0.96, 1.0)),
            ))
            .id();
        attach(&mut commands, row, lbl);

        let btn_group = commands
            .spawn(Node {
                flex_direction: FlexDirection::Row,
                column_gap: Val::Px(6.0),
                ..default()
            })
            .id();
        attach(&mut commands, row, btn_group);

        for (action, text) in buttons {
            let b = spawn_button(&mut commands, text, 72.0, 30.0, action);
            attach(&mut commands, btn_group, b);
        }
    }

    // Row 7: Weather regime quick selector
    let w_row = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
                border: UiRect::left(Val::Px(3.0)),
                margin: UiRect::top(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(Color::NONE),
            BorderColor::all(Color::NONE),
            SettingRow(7),
        ))
        .id();
    attach(&mut commands, card, w_row);

    let w_lbl = commands
        .spawn((
            Text::new("Weather"),
            TextFont::from_font_size(14.0),
            TextColor(Color::srgba(0.90, 0.92, 0.96, 1.0)),
        ))
        .id();
    attach(&mut commands, w_row, w_lbl);

    let w_group = commands
        .spawn(Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(5.0),
            ..default()
        })
        .id();
    attach(&mut commands, w_row, w_group);

    for (action, text) in [
        (SettingAction::WeatherSet(WeatherKind::Clear), "Clear"),
        (SettingAction::WeatherSet(WeatherKind::Overcast), "Overcast"),
        (SettingAction::WeatherSet(WeatherKind::Rain), "Rain"),
        (SettingAction::WeatherSet(WeatherKind::Storm), "Storm"),
        (SettingAction::WeatherAuto, "Auto"),
    ] {
        let b = spawn_button(&mut commands, text, 66.0, 28.0, action);
        attach(&mut commands, w_group, b);
    }

    // Row 8: Display Mode (Windowed / Fullscreen)
    let disp_row = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(8.0), Val::Px(3.0)),
                border: UiRect::left(Val::Px(3.0)),
                ..default()
            },
            BackgroundColor(Color::NONE),
            BorderColor::all(Color::NONE),
            SettingRow(8),
        ))
        .id();
    attach(&mut commands, card, disp_row);

    let disp_lbl = commands
        .spawn((
            Text::new("Display Mode"),
            TextFont::from_font_size(14.0),
            TextColor(Color::srgba(0.90, 0.92, 0.96, 1.0)),
        ))
        .id();
    attach(&mut commands, disp_row, disp_lbl);

    let disp_group = commands
        .spawn(Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(6.0),
            ..default()
        })
        .id();
    attach(&mut commands, disp_row, disp_group);

    let win_btn = spawn_button(&mut commands, "Windowed", 108.0, 30.0, SettingAction::Fullscreen(false));
    let fs_btn = spawn_button(&mut commands, "Fullscreen", 108.0, 30.0, SettingAction::Fullscreen(true));
    attach(&mut commands, disp_group, win_btn);
    attach(&mut commands, disp_group, fs_btn);

    // Row 9: Footer (Resume / Quit Game)
    let footer = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
                border: UiRect::left(Val::Px(3.0)),
                margin: UiRect::top(Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(Color::NONE),
            BorderColor::all(Color::NONE),
            SettingRow(9),
        ))
        .id();
    attach(&mut commands, card, footer);

    let resume_btn = spawn_button(&mut commands, "Resume Game", 160.0, 36.0, SettingAction::Resume);
    let quit_btn = spawn_button(&mut commands, "Quit Game", 130.0, 36.0, SettingAction::Quit);
    attach(&mut commands, footer, resume_btn);
    attach(&mut commands, footer, quit_btn);
}

fn spawn_button(
    commands: &mut Commands,
    label: &str,
    width: f32,
    height: f32,
    action: SettingAction,
) -> Entity {
    let btn = commands
        .spawn((
            Node {
                width: Val::Px(width),
                height: Val::Px(height),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.5)),
                ..default()
            },
            BackgroundColor(BTN_IDLE),
            BorderColor::all(BORDER_DIM),
            action,
        ))
        .id();
    let txt = commands
        .spawn((
            Text::new(label),
            TextFont::from_font_size(13.0),
            TextColor(Color::WHITE),
        ))
        .id();
    attach(commands, btn, txt);
    btn
}

// -- Update systems ----------------------------------------------------------

fn toggle_settings_menu(
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    mut ui: ResMut<UiState>,
    mut grab: ResMut<PointerGrab>,
    mut window: Single<&mut CursorOptions, With<PrimaryWindow>>,
) {
    let pad = (std::env::var("VOXEL_SHOT").is_err()).then(|| gamepads.iter().next()).flatten();
    let start = pad.is_some_and(|g| g.digital().just_pressed(GamepadButton::Start));
    let cancel = ui.settings_open && pad.is_some_and(|g| g.digital().just_pressed(GamepadButton::East));
    if keys.just_pressed(KeyCode::Escape) || keys.just_pressed(KeyCode::KeyO) || start || cancel {
        ui.settings_open = !ui.settings_open;
        if ui.settings_open {
            window.grab_mode = CursorGrabMode::None;
            window.visible = true;
            grab.0 = false;
        } else {
            window.grab_mode = CursorGrabMode::Locked;
            window.visible = false;
            grab.0 = true;
        }
    }
}

fn toggle_debug_hud(
    keys: Res<ButtonInput<KeyCode>>,
    mut ui: ResMut<UiState>,
    mut hud: Query<&mut Visibility, With<DebugHud>>,
) {
    if keys.just_pressed(KeyCode::F3) {
        ui.show_debug = !ui.show_debug;
        for mut vis in &mut hud {
            *vis = if ui.show_debug {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
    }
}

fn update_hotbar_input(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut wheel: MessageReader<MouseWheel>,
    gamepads: Query<&Gamepad>,
    ui: Res<UiState>,
    mut hotbar: ResMut<Hotbar>,
    mut selected: ResMut<SelectedSize>,
) {
    if hotbar.toast_remaining > 0.0 {
        hotbar.toast_remaining = (hotbar.toast_remaining - time.delta_secs()).max(0.0);
    }
    if ui.settings_open {
        wheel.clear();
        return;
    }

    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    if !shift {
        let digits = [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
        ];
        for (i, key) in digits.into_iter().enumerate() {
            if keys.just_pressed(key) {
                hotbar.select(i);
            }
        }
    }

    for ev in wheel.read() {
        if ev.y > 0.0 {
            hotbar.cycle(-1);
        } else if ev.y < 0.0 {
            hotbar.cycle(1);
        }
    }

    if keys.just_pressed(KeyCode::Tab)
        || keys.just_pressed(KeyCode::KeyR)
        || keys.just_pressed(KeyCode::BracketRight)
    {
        hotbar.cycle_size(true);
    } else if keys.just_pressed(KeyCode::BracketLeft) {
        hotbar.cycle_size(false);
    }

    if std::env::var("VOXEL_SHOT").is_err() {
        if let Some(g) = gamepads.iter().next() {
            let d = g.digital();
            if d.just_pressed(GamepadButton::North) {
                hotbar.cycle_size(true);
            }
            if d.just_pressed(GamepadButton::DPadLeft) || d.just_pressed(GamepadButton::LeftTrigger) {
                hotbar.cycle(-1);
            }
            if d.just_pressed(GamepadButton::DPadRight) || d.just_pressed(GamepadButton::RightTrigger) {
                hotbar.cycle(1);
            }
        }
    }

    if selected.0 != hotbar.size {
        selected.0 = hotbar.size;
    }
}

fn sync_hotbar_ui(
    hotbar: Res<Hotbar>,
    mut slots: Query<(&HotbarSlotNode, &mut BackgroundColor, &mut BorderColor, &mut Node)>,
    mut toast: Query<(&mut Text, &mut TextColor), (With<ItemToastText>, Without<SizeBadgeText>)>,
    mut size_badge: Query<&mut Text, (With<SizeBadgeText>, Without<ItemToastText>)>,
    mut last_selection: Local<Option<(usize, BlockSize)>>,
) {
    let cur = (hotbar.active, hotbar.size);
    if *last_selection != Some(cur) {
        *last_selection = Some(cur);
        for (slot, mut bg, mut border, mut node) in &mut slots {
            let active = slot.0 == hotbar.active;
            bg.0 = if active { SLOT_ACTIVE_BG } else { SLOT_BG };
            *border = BorderColor::all(if active { BORDER_ACTIVE } else { BORDER_DIM });
            node.border = UiRect::all(Val::Px(if active { 2.5 } else { 1.5 }));
        }
        if let Ok((mut txt, _)) = toast.single_mut() {
            txt.0 = format!("{}  [{}]", hotbar.active_slot().label, hotbar.size_label());
        }
        if let Ok(mut badge) = size_badge.single_mut() {
            badge.0 = hotbar.size_label().to_string();
        }
    }

    if let Ok((_, mut color)) = toast.single_mut() {
        let alpha = (hotbar.toast_remaining / 0.55).clamp(0.0, 1.0);
        let want = Color::srgba(1.0, 0.98, 0.90, alpha);
        if color.0 != want {
            color.0 = want;
        }
    }
}

fn sync_clock_ui(
    cycle: Res<DayNight>,
    atmo: Res<AtmosphereState>,
    weather: Option<Res<WeatherState>>,
    icons: Res<ClockIcons>,
    mut time_txt: Query<&mut Text, (With<ClockTimeText>, Without<ClockWeatherText>)>,
    mut weather_txt: Query<&mut Text, (With<ClockWeatherText>, Without<ClockTimeText>)>,
    mut dial_bg: Query<&mut BackgroundColor, With<ClockDialBg>>,
    mut celestial: Query<(&mut ImageNode, &mut Node), With<ClockCelestialIcon>>,
    mut last_minute: Local<Option<(u8, u8)>>,
    mut last_weather: Local<Option<WeatherKind>>,
    mut last_day: Local<Option<bool>>,
) {
    let (h, m, phase) = format_game_time(cycle.time);
    if *last_minute != Some((h, m)) {
        *last_minute = Some((h, m));
        if let Ok(mut txt) = time_txt.single_mut() {
            txt.0 = format!("{h:02}:{m:02}  {phase}");
        }
    }

    let w_kind = weather.as_ref().map_or(WeatherKind::Clear, |w| w.current);
    if *last_weather != Some(w_kind) {
        *last_weather = Some(w_kind);
        if let Ok(mut txt) = weather_txt.single_mut() {
            txt.0 = format!("{}  |  [Esc] Settings", weather_label(w_kind));
        }
    }

    let elev = atmo.sun_elevation;
    let is_day = elev >= -0.05;
    if let Ok(mut bg) = dial_bg.single_mut() {
        bg.0 = if elev > 0.18 {
            Color::srgb(0.22, 0.52, 0.84) // daylight sky
        } else if elev > -0.10 {
            Color::srgb(0.76, 0.38, 0.22) // dawn / dusk glow
        } else {
            Color::srgb(0.06, 0.09, 0.20) // night indigo
        };
    }
    if let Ok((mut img, mut node)) = celestial.single_mut() {
        if *last_day != Some(is_day) {
            *last_day = Some(is_day);
            img.image = if is_day { icons.sun.clone() } else { icons.moon.clone() };
        }
        // Vertical position along the dial: high at zenith, low at horizon.
        let arc = if is_day { elev.clamp(0.0, 1.0) } else { (-elev).clamp(0.0, 1.0) };
        let top_px = 13.0 - arc * 11.0;
        node.top = Val::Px(top_px);
    }
}

/// Generic 3-level quality stepper for controller Left/Right/A navigation.
fn step_3<T: Copy + PartialEq>(cur: T, levels: [T; 3], delta: isize) -> T {
    let idx = levels.iter().position(|&v| v == cur).unwrap_or(1) as isize;
    levels[(idx + delta).rem_euclid(3) as usize]
}

fn is_fullscreen(mode: WindowMode) -> bool {
    !matches!(mode, WindowMode::Windowed)
}

/// Bundles all live-editable graphics resources so `handle_settings_buttons`
/// stays well under Bevy's 16-parameter system limit.
#[derive(SystemParam)]
struct GfxSettingsParams<'w> {
    lighting: ResMut<'w, LightingConfig>,
    water: ResMut<'w, WaterConfig>,
    clouds: ResMut<'w, CloudConfig>,
    stream_cfg: ResMut<'w, StreamConfig>,
    weather_cfg: ResMut<'w, WeatherConfig>,
    weather_state: ResMut<'w, WeatherState>,
    lod_mgr: Option<ResMut<'w, LodWorldManager>>,
    terrain_stream: Option<ResMut<'w, TerrainStream>>,
    veg_mgr: Option<ResMut<'w, VegLodManager>>,
}

#[allow(clippy::too_many_arguments)]
fn handle_settings_buttons(
    time: Res<Time>,
    mouse: Res<ButtonInput<MouseButton>>,
    gamepads: Query<&Gamepad>,
    buttons: Query<(&ComputedNode, &UiGlobalTransform, &SettingAction)>,
    mut ui: ResMut<UiState>,
    mut grab: ResMut<PointerGrab>,
    mut window: Single<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut commands: Commands,
    mut gfx: GfxSettingsParams,
    mut stick_cooldown: Local<f32>,
) {
    if !ui.settings_open {
        *stick_cooldown = 0.0;
        return;
    }

    let (ref mut win, ref mut cursor_opts) = *window;
    let mut pending_action: Option<SettingAction> = None;

    // 1. Mouse click on any settings button
    if mouse.just_pressed(MouseButton::Left) {
        if let Some(cursor) = win.physical_cursor_position() {
            for (computed, gt, &action) in &buttons {
                if computed.contains_point(*gt, cursor) {
                    pending_action = Some(action);
                    break;
                }
            }
        }
    }

    // 2. Gamepad navigation: D-Pad / Left Stick up-down selects row;
    //    D-Pad / Left Stick left-right, LB/RB, or A adjusts the focused setting.
    if pending_action.is_none() && std::env::var("VOXEL_SHOT").is_err() {
        if let Some(g) = gamepads.iter().next() {
            *stick_cooldown = (*stick_cooldown - time.delta_secs()).max(0.0);
            let d = g.digital();
            let stick = g.left_stick();

            let mut dy: isize = 0;
            let mut dx: isize = 0;
            if d.just_pressed(GamepadButton::DPadUp) {
                dy = -1;
            } else if d.just_pressed(GamepadButton::DPadDown) {
                dy = 1;
            }
            if d.just_pressed(GamepadButton::DPadLeft) || d.just_pressed(GamepadButton::LeftTrigger) {
                dx = -1;
            } else if d.just_pressed(GamepadButton::DPadRight)
                || d.just_pressed(GamepadButton::RightTrigger)
            {
                dx = 1;
            }
            if dy == 0 && dx == 0 && *stick_cooldown <= 0.0 {
                if stick.y > 0.55 {
                    dy = -1;
                    *stick_cooldown = 0.20;
                } else if stick.y < -0.55 {
                    dy = 1;
                    *stick_cooldown = 0.20;
                } else if stick.x < -0.55 {
                    dx = -1;
                    *stick_cooldown = 0.20;
                } else if stick.x > 0.55 {
                    dx = 1;
                    *stick_cooldown = 0.20;
                }
            }

            if dy != 0 {
                ui.settings_focus = (ui.settings_focus as isize + dy)
                    .rem_euclid(SETTINGS_ROW_COUNT as isize) as usize;
                return;
            }

            let confirm = d.just_pressed(GamepadButton::South);
            if dx != 0 || confirm {
                let delta = if dx != 0 { dx } else { 1 };
                pending_action = match ui.settings_focus {
                    0 => Some(SettingAction::Lighting(step_3(
                        gfx.lighting.quality,
                        [LightingQuality::Low, LightingQuality::Medium, LightingQuality::High],
                        delta,
                    ))),
                    1 => Some(SettingAction::Water(step_3(
                        gfx.water.quality,
                        [WaterQuality::Low, WaterQuality::Medium, WaterQuality::High],
                        delta,
                    ))),
                    2 => Some(SettingAction::Clouds(step_3(
                        gfx.clouds.quality,
                        [CloudQuality::Low, CloudQuality::Medium, CloudQuality::High],
                        delta,
                    ))),
                    3 => {
                        let cur = gfx.lod_mgr.as_ref().map_or(LodQuality::Medium, |m| {
                            if m.config == LodConfig::from_quality(LodQuality::Low) {
                                LodQuality::Low
                            } else if m.config == LodConfig::from_quality(LodQuality::High) {
                                LodQuality::High
                            } else {
                                LodQuality::Medium
                            }
                        });
                        Some(SettingAction::Lod(step_3(
                            cur,
                            [LodQuality::Low, LodQuality::Medium, LodQuality::High],
                            delta,
                        )))
                    }
                    4 => {
                        let cur = gfx.veg_mgr.as_ref().map_or(VegQuality::Medium, |m| {
                            if m.config == VegLodConfig::from_quality(VegQuality::Low) {
                                VegQuality::Low
                            } else if m.config == VegLodConfig::from_quality(VegQuality::High) {
                                VegQuality::High
                            } else {
                                VegQuality::Medium
                            }
                        });
                        Some(SettingAction::Vegetation(step_3(
                            cur,
                            [VegQuality::Low, VegQuality::Medium, VegQuality::High],
                            delta,
                        )))
                    }
                    5 => Some(SettingAction::WeatherQual(step_3(
                        gfx.weather_cfg.quality,
                        [WeatherQuality::Low, WeatherQuality::Medium, WeatherQuality::High],
                        delta,
                    ))),
                    6 => Some(SettingAction::Streaming(step_3(
                        gfx.stream_cfg.quality,
                        [StreamQuality::Low, StreamQuality::Medium, StreamQuality::High],
                        delta,
                    ))),
                    7 => {
                        let cur_idx: isize = if gfx.weather_state.auto_cycle {
                            4
                        } else {
                            match gfx.weather_state.target {
                                WeatherKind::Clear => 0,
                                WeatherKind::Overcast => 1,
                                WeatherKind::Rain => 2,
                                WeatherKind::Storm => 3,
                            }
                        };
                        match (cur_idx + delta).rem_euclid(5) {
                            0 => Some(SettingAction::WeatherSet(WeatherKind::Clear)),
                            1 => Some(SettingAction::WeatherSet(WeatherKind::Overcast)),
                            2 => Some(SettingAction::WeatherSet(WeatherKind::Rain)),
                            3 => Some(SettingAction::WeatherSet(WeatherKind::Storm)),
                            _ => {
                                gfx.weather_state.auto_cycle = true;
                                None
                            }
                        }
                    }
                    8 => Some(SettingAction::Fullscreen(!is_fullscreen(win.mode))),
                    9 => {
                        if confirm {
                            Some(if ui.footer_focus == 0 {
                                SettingAction::Resume
                            } else {
                                SettingAction::Quit
                            })
                        } else {
                            ui.footer_focus = 1 - ui.footer_focus;
                            None
                        }
                    }
                    _ => None,
                };
            }
        }
    }

    if let Some(action) = pending_action {
        match action {
            SettingAction::Lighting(q) => gfx.lighting.quality = q,
            SettingAction::Water(q) => gfx.water.quality = q,
            SettingAction::Clouds(q) => gfx.clouds.quality = q,
            SettingAction::Lod(q) => {
                let new_cfg = LodConfig::from_quality(q);
                if let Some(ref mut stream) = gfx.terrain_stream {
                    stream.radius = new_cfg.lod0_radius;
                }
                if let Some(ref mut mgr) = gfx.lod_mgr {
                    mgr.config = new_cfg;
                }
            }
            SettingAction::Vegetation(q) => {
                if let Some(ref mut mgr) = gfx.veg_mgr {
                    mgr.config = VegLodConfig::from_quality(q);
                }
            }
            SettingAction::WeatherQual(q) => gfx.weather_cfg.quality = q,
            SettingAction::Streaming(q) => gfx.stream_cfg.quality = q,
            SettingAction::WeatherSet(kind) => {
                gfx.weather_state.auto_cycle = false;
                gfx.weather_state.set_target(kind);
            }
            SettingAction::WeatherAuto => {
                gfx.weather_state.auto_cycle = !gfx.weather_state.auto_cycle;
            }
            SettingAction::Fullscreen(fs) => {
                win.mode = if fs {
                    WindowMode::BorderlessFullscreen(MonitorSelection::Current)
                } else {
                    WindowMode::Windowed
                };
            }
            SettingAction::Resume => {
                ui.settings_open = false;
                cursor_opts.grab_mode = CursorGrabMode::Locked;
                cursor_opts.visible = false;
                grab.0 = true;
            }
            SettingAction::Quit => {
                commands.write_message(AppExit::Success);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_settings_ui(
    ui: Res<UiState>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut overlay: Query<&mut Visibility, With<SettingsOverlay>>,
    mut rows: Query<
        (&SettingRow, &mut BackgroundColor, &mut BorderColor),
        Without<SettingAction>,
    >,
    mut buttons: Query<
        (
            &SettingAction,
            &ComputedNode,
            &UiGlobalTransform,
            &mut BackgroundColor,
            &mut BorderColor,
        ),
        Without<SettingRow>,
    >,
    lighting: Res<LightingConfig>,
    water: Res<WaterConfig>,
    clouds: Res<CloudConfig>,
    stream_cfg: Res<StreamConfig>,
    weather_cfg: Res<WeatherConfig>,
    weather_state: Res<WeatherState>,
    lod_mgr: Option<Res<LodWorldManager>>,
    veg_mgr: Option<Res<VegLodManager>>,
) {
    if let Ok(mut vis) = overlay.single_mut() {
        let want = if ui.settings_open {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *vis != want {
            *vis = want;
        }
    }
    if !ui.settings_open {
        return;
    }

    for (row, mut bg, mut border) in &mut rows {
        let focused = row.0 == ui.settings_focus;
        let want_bg = if focused {
            Color::srgba(0.18, 0.24, 0.36, 0.55)
        } else {
            Color::NONE
        };
        let want_border = if focused { BORDER_ACTIVE } else { Color::NONE };
        if bg.0 != want_bg {
            bg.0 = want_bg;
        }
        *border = BorderColor::all(want_border);
    }

    let cursor = window.physical_cursor_position();
    let fs_now = is_fullscreen(window.mode);
    let cur_lod = lod_mgr.as_ref().map(|m| {
        if m.config == LodConfig::from_quality(LodQuality::Low) {
            LodQuality::Low
        } else if m.config == LodConfig::from_quality(LodQuality::High) {
            LodQuality::High
        } else {
            LodQuality::Medium
        }
    });
    let cur_veg = veg_mgr.as_ref().map(|m| {
        if m.config == VegLodConfig::from_quality(VegQuality::Low) {
            VegQuality::Low
        } else if m.config == VegLodConfig::from_quality(VegQuality::High) {
            VegQuality::High
        } else {
            VegQuality::Medium
        }
    });

    for (&action, computed, gt, mut bg, mut border) in &mut buttons {
        let selected = match action {
            SettingAction::Lighting(q) => lighting.quality == q,
            SettingAction::Water(q) => water.quality == q,
            SettingAction::Clouds(q) => clouds.quality == q,
            SettingAction::Lod(q) => cur_lod == Some(q),
            SettingAction::Vegetation(q) => cur_veg == Some(q),
            SettingAction::WeatherQual(q) => weather_cfg.quality == q,
            SettingAction::Streaming(q) => stream_cfg.quality == q,
            SettingAction::WeatherSet(k) => !weather_state.auto_cycle && weather_state.target == k,
            SettingAction::WeatherAuto => weather_state.auto_cycle,
            SettingAction::Fullscreen(fs) => fs_now == fs,
            SettingAction::Resume => ui.settings_focus == 9 && ui.footer_focus == 0,
            SettingAction::Quit => ui.settings_focus == 9 && ui.footer_focus == 1,
        };
        let hovered = cursor.is_some_and(|p| computed.contains_point(*gt, p));
        let want_bg = if action == SettingAction::Quit {
            if hovered || selected { BTN_DANGER_HOVER } else { BTN_DANGER }
        } else if selected {
            BTN_SELECTED
        } else if hovered {
            BTN_HOVER
        } else {
            BTN_IDLE
        };
        let want_border = if selected { BORDER_ACTIVE } else { BORDER_DIM };
        if bg.0 != want_bg {
            bg.0 = want_bg;
        }
        *border = BorderColor::all(want_border);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_game_time_wraps_midnight_and_phases() {
        assert_eq!(format_game_time(0.0), (0, 0, "Night"));
        assert_eq!(format_game_time(0.25), (6, 0, "Dawn"));
        assert_eq!(format_game_time(0.5), (12, 0, "Day"));
        assert_eq!(format_game_time(0.75), (18, 0, "Dusk"));
        assert_eq!(format_game_time(1.5), (12, 0, "Day"));
        assert_eq!(format_game_time(-0.25), (18, 0, "Dusk"));
    }

    #[test]
    fn hotbar_cycles_slots_and_sizes_with_wrap() {
        let mut h = Hotbar::default();
        assert_eq!(h.active, 0);
        assert_eq!(h.active_block_id(), blocks::STONE);
        h.cycle(-1);
        assert_eq!(h.active, h.slots.len() - 1);
        h.cycle(1);
        assert_eq!(h.active, 0);
        assert_eq!(h.size, BlockSize::S1);
        h.cycle_size(true);
        assert_eq!(h.size, BlockSize::S2);
        h.cycle_size(true);
        assert_eq!(h.size, BlockSize::S4);
        h.cycle_size(true);
        assert_eq!(h.size, BlockSize::S1);
    }

    #[test]
    fn block_icon_image_has_valid_size_and_opaque_pixels() {
        let img = textures::block_icon_image(blocks::STONE);
        assert_eq!(img.texture_descriptor.size.width, 32);
        assert_eq!(img.texture_descriptor.size.height, 32);
        let data = img.data.as_ref().expect("icon pixel data");
        let opaque = data.chunks_exact(4).filter(|px| px[3] > 0).count();
        assert!(opaque > 200, "isometric cube should fill >200 pixels, got {opaque}");
    }
}
