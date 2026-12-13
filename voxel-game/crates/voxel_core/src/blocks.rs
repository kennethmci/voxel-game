//! The authoritative block registry: every material ID and its physical
//! properties live here, in one place, so `terrain.rs`, `chunk.rs`, `mesher.rs`,
//! `lighting.rs`, and the client's texture table can never disagree about what
//! a `block_id` means.
//!
//! IDs `0..=9` are the historical terrain/emissive palette (kept stable so
//! existing builds, tests, and dioramas stay intact); `WATER` extends it. All
//! property helpers are pure `const fn` lookups — no tables, no allocation.

use crate::types::BlockId;

/// `0` means air (see [`is_air`]).
pub const AIR: BlockId = 0;
pub const STONE: BlockId = 1;
pub const DIRT: BlockId = 2;
pub const GRASS: BlockId = 3;
pub const WOOD: BlockId = 4;
/// High-elevation snow cap (above `TerrainConfig::snow_line_y` on gentle
/// enough slopes).
pub const SNOW: BlockId = 7;
/// Exposed cliff rock on steep slopes and beneath alpine snow.
pub const CLIFF_ROCK: BlockId = 8;
/// Beach / basin sand, doubling as scree at cliff bases and lakebeds.
pub const SAND: BlockId = 9;
/// Translucent fluid: oceans/lakes at `sea_level` and player-placed water.
pub const WATER: BlockId = 10;

/// Emissive material IDs. A lantern is the player-placeable torch equivalent;
/// glowstone is a brighter natural block.
pub const LANTERN: BlockId = 5;
pub const GLOWSTONE: BlockId = 6;

/// `true` when `id` is empty space.
#[inline]
pub const fn is_air(id: BlockId) -> bool {
    id == AIR
}

/// `true` when `id` is a translucent fluid (light passes with attenuation,
/// faces render in the water pass, players swim through it).
#[inline]
pub const fn is_fluid(id: BlockId) -> bool {
    id == WATER
}

/// `true` when `id` fully blocks light and hides neighboring faces. Air and
/// fluids are not opaque; everything else is.
#[inline]
pub const fn is_opaque(id: BlockId) -> bool {
    id != AIR && !is_fluid(id)
}

/// `true` when `id` collides with the player (solids only; water is swum
/// through, air is nothing).
#[inline]
pub const fn is_collidable(id: BlockId) -> bool {
    is_opaque(id)
}

/// `true` when `id` is a natural terrain material that contours smoothly via
/// Surface Nets (`GRASS`, `DIRT`, `SAND`, `STONE`, `CLIFF_ROCK`, `SNOW`).
/// Man-made/architectural blocks (`WOOD`, `LANTERN`, `GLOWSTONE`) and
/// multi-scale (`2×2`, `4×4`) placements remain crisp in the greedy mesher.
#[inline]
pub const fn is_smooth_terrain(id: BlockId) -> bool {
    matches!(id, STONE | DIRT | GRASS | SNOW | CLIFF_ROCK | SAND)
}

/// How much light a cell of `id` absorbs per cell of travel: `0` for air,
/// `2` for water (sunlight dims `-2` per cell of depth), `15` for opaque
/// solids (light never passes). Values `1..=14` are passable with that step
/// cost; `15` blocks entirely.
#[inline]
pub const fn light_opacity(id: BlockId) -> u8 {
    if id == AIR {
        0
    } else if is_fluid(id) {
        2
    } else {
        15
    }
}

/// `true` when light can propagate through a cell of `id` (air and fluids).
#[inline]
pub const fn light_passable(id: BlockId) -> bool {
    light_opacity(id) < 15
}

/// The per-cell BFS step cost of propagating light into a cell of `id`:
/// air costs 1 (the classic `-1` per step), water costs 2.
#[inline]
pub const fn light_step_cost(id: BlockId) -> u8 {
    let opacity = light_opacity(id);
    if opacity < 1 {
        1
    } else {
        opacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_and_water_are_the_only_non_opaque_ids() {
        assert!(is_air(AIR));
        assert!(!is_air(WATER));
        assert!(is_fluid(WATER));
        assert!(!is_fluid(AIR));
        assert!(!is_opaque(AIR));
        assert!(!is_opaque(WATER));
        for id in [STONE, DIRT, GRASS, WOOD, LANTERN, GLOWSTONE, SNOW, CLIFF_ROCK, SAND, 99] {
            assert!(is_opaque(id), "id {id} must be opaque");
            assert!(!is_fluid(id));
        }
    }

    #[test]
    fn collision_follows_opacity() {
        assert!(!is_collidable(AIR));
        assert!(!is_collidable(WATER), "players swim through water");
        assert!(is_collidable(STONE));
        assert!(is_collidable(SAND));
    }

    #[test]
    fn light_opacity_tiers() {
        assert_eq!(light_opacity(AIR), 0);
        assert_eq!(light_opacity(WATER), 2);
        assert_eq!(light_opacity(STONE), 15);
        assert!(light_passable(AIR) && light_passable(WATER));
        assert!(!light_passable(STONE));
        assert_eq!(light_step_cost(AIR), 1);
        assert_eq!(light_step_cost(WATER), 2);
    }

    #[test]
    fn palette_ids_are_stable() {
        // Historical IDs: tests, builds, and the texture array layer index all
        // depend on these exact numbers.
        assert_eq!((STONE, DIRT, GRASS, WOOD), (1, 2, 3, 4));
        assert_eq!((LANTERN, GLOWSTONE), (5, 6));
        assert_eq!((SNOW, CLIFF_ROCK, SAND), (7, 8, 9));
        assert_eq!(WATER, 10);
    }
}
