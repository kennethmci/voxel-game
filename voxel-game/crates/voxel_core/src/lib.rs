//! `voxel_core` — pure voxel math, chunk storage, meshing and raycasting.
//!
//! This crate must never depend on Bevy: `cargo test -p voxel_core` runs in
//! milliseconds without a window or GPU context.

pub mod blocks;
pub mod chunk;
pub mod heightmap;
pub mod lighting;
pub mod lod;
pub mod mesher;
pub mod raycast;
pub mod terrain;
pub mod types;
pub mod vegetation;
pub mod world;
