# Project Specification: Multi-Scale Voxel Engine (`voxel-game`)

## 1. System Overview & Goals
Build a 3D voxel sandbox engine in Rust on Ubuntu 26.10 (AMD Radeon RX 9070 XT via Mesa RADV Vulkan) supporting **power-of-two variable block sizes**:
* **Small (`BlockSize::S1`):** $1 \times 1 \times 1$ base unit
* **Medium (`BlockSize::S2`):** $2 \times 2 \times 2$ base units
* **Large (`BlockSize::S4`):** $4 \times 4 \times 4$ base units

### Engineering Constraints for LLM Agent Loop
1. **Strict Separation of Concerns:** All voxel math, chunk storage, terrain generation, meshing, and raycasting live in `voxel_core` with **zero Bevy dependencies**. `cargo test -p voxel_core` executes in milliseconds without initializing a window or GPU context.
2. **Deterministic Visual Verification:** `voxel_client` implements a `--smoke-test` CLI mode that spawns a deterministic multi-scale diorama, renders a fixed camera view, writes `smoke_test.png` via Bevy's `Screenshot` entity observer, and exits cleanly with code `0`.
3. **Fast Incremental Compilation:** Workspace uses `mold` linker and `opt-level = 1` for dependencies so OpenCode iteration loops stay under ~2–4 seconds.

---

## 2. Workspace & Build Configuration

### Directory Layout
```text
voxel-game/
├── Cargo.toml
├── .cargo/
│   └── config.toml
├── AGENTS.md                   # Rules & Bevy 0.20 API guardrails for OpenCode
└── crates/
    ├── voxel_core/
    │   ├── Cargo.toml
    │   └── src/
    │       ├── lib.rs
    │       ├── types.rs        # BlockId, BlockSize, CellData, FaceDir
    │       ├── chunk.rs        # 32^3 flat storage, multi-size place/remove
    │       ├── world.rs        # Infinite/bounded chunk map + cross-chunk bounds
    │       ├── mesher.rs       # 34^3 padded sub-face culling & UV tiling
    │       ├── raycast.rs      # 3D DDA + anchor resolution + placement math
    │       └── terrain.rs      # Deterministic procedural terrain generator
    └── voxel_client/
        ├── Cargo.toml
        └── src/
            ├── main.rs         # App entry, CLI args (--smoke-test, --seed)
            ├── smoke_test.rs   # Headless/automated diorama + Screenshot observer
            ├── world_sync.rs   # AsyncComputeTaskPool meshing & entity spawning
            ├── player.rs       # Fly/walk controller, DDA interaction, ghost box
            └── textures.rs     # Procedural 16x16 array texture atlas generator
```

### Workspace `Cargo.toml`
```toml
[workspace]
resolver = "2"
members = ["crates/voxel_core", "crates/voxel_client"]

[workspace.dependencies]
glam = "0.30"
noise = "0.9"
bevy = { version = "0.20", default-features = false, features = [
    "bevy_asset",
    "bevy_core_pipeline",
    "bevy_pbr",
    "bevy_render",
    "bevy_state",
    "bevy_window",
    "bevy_winit",
    "bevy_gizmos",
    "bevy_ui",
    "multi_threaded",
    "png",
    "x11",
    "wayland",
] }

[profile.dev]
opt-level = 1

[profile.dev.package."*"]
opt-level = 3
```

### `.cargo/config.toml` (Ubuntu `mold` Linker)
```toml
[target.x86_64-unknown-linux-gnu]
linker = "clang"
rustflags = ["-C", "link-arg=-fuse-ld=mold"]
```

---

## 3. Core Data Architecture (`voxel_core`)

### 3.1 Fundamental Types (`types.rs`)
All world coordinates are expressed in **$1 \times 1 \times 1$ base units** (`IVec3`). A block of size $S \in \{1, 2, 4\}$ placed at anchor coordinate $\mathbf{p} = (x, y, z)$ occupies the half-open volume:
$$[x, x + S) \times [y, y + S) \times [z, z + S)$$

* **Placement Alignment Rule:** Arbitrary $1 \times 1$ grid snapping (blocks do **not** need to align to multiples of 2 or 4; any anchor $\mathbf{p}$ is valid provided all $S^3$ cells are `Air` and within world height bounds).
* **Chunk Dimensions:** `CHUNK_SIZE = 32` ($32 \times 32 \times 32 = 32,768$ cells per chunk).

```rust
pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
pub const PADDED_SIZE: usize = CHUNK_SIZE + 2; // 34
pub const PADDED_VOLUME: usize = PADDED_SIZE * PADDED_SIZE * PADDED_SIZE;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockSize {
    S1 = 1,
    S2 = 2,
    S4 = 4,
}

impl BlockSize {
    pub fn extent(self) -> i32 {
        self as i32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CellData {
    /// 0 = Air, 1..=u16::MAX = Solid block material ID
    pub block_id: u16,
    /// Extent of the owning block (1, 2, or 4). 0 when block_id == 0.
    pub size: u8,
    /// Bit-packed local offset from the owning block's minimum corner:
    /// bits 0..2 = dx (0..3), bits 2..4 = dy (0..3), bits 4..6 = dz (0..3)
    pub anchor_offset: u8,
}

impl CellData {
    pub const AIR: Self = Self { block_id: 0, size: 0, anchor_offset: 0 };

    pub fn is_air(self) -> bool {
        self.block_id == 0
    }

    pub fn pack_offset(dx: u8, dy: u8, dz: u8) -> u8 {
        debug_assert!(dx < 4 && dy < 4 && dz < 4);
        dx | (dy << 2) | (dz << 4)
    }

    pub fn unpack_offset(self) -> glam::IVec3 {
        let dx = (self.anchor_offset & 0b11) as i32;
        let dy = ((self.anchor_offset >> 2) & 0b11) as i32;
        let dz = ((self.anchor_offset >> 4) & 0b11) as i32;
        glam::IVec3::new(dx, dy, dz)
    }
}
```

### 3.2 Cross-Chunk Placement & Removal (`world.rs`)
Because a $2 \times 2 \times 2$ or $4 \times 4 \times 4$ block placed near a chunk edge ($x = 30$) spans into neighboring chunks ($x = 32, 33$), mutation operations live on `VoxelWorld`:
1. **`can_place_block(anchor: IVec3, size: BlockSize) -> bool`:** Iterates `dx in 0..S`, `dy in 0..S`, `dz in 0..S`. Resolves `(chunk_coord, local_coord)` for each cell. Returns `false` if any target chunk is unloaded or any cell has `!cell.is_air()`.
2. **`place_block(anchor: IVec3, block_id: u16, size: BlockSize) -> Result<Vec<IVec3>, PlaceError>`:** Writes `CellData` into all $S^3$ cells with their respective `pack_offset(dx, dy, dz)` and marks every touched chunk (plus any chunk sharing a face with a boundary cell) as `dirty = true`. Returns the deduplicated list of dirty chunk coordinates.
3. **`remove_block_at(hit_pos: IVec3) -> Option<(IVec3, BlockSize, Vec<IVec3>)>`:** Reads `cell = get_cell(hit_pos)`. If `cell.is_air()`, returns `None`. Computes `anchor = hit_pos - cell.unpack_offset()`, clears all $S^3$ cells starting at `anchor` back to `CellData::AIR`, and returns `(anchor, size, dirty_chunks)`.

### 3.3 Sub-Face Meshing & UV Tiling (`mesher.rs`)
To eliminate T-junctions and internal hidden faces between mismatched block sizes (e.g., four $1 \times 1$ blocks against one $4 \times 4$ block):
1. **Padded Snapshot (`PaddedChunk`):** Before meshing a chunk, copy its $32^3$ cells plus a 1-cell halo from the 26 surrounding chunks into a flat `Box<[CellData; 34 * 34 * 34]>`. This makes the mesher pure, thread-safe, and free of world locks.
2. **Unit Sub-Face Evaluation:** Iterate `x, y, z in 1..=32` inside `PaddedChunk`. For each non-air cell and each of the 6 cardinal directions (`+X, -X, +Y, -Y, +Z, -Z`):
   * Look up the adjacent cell `neighbor` at `(x + nx, y + ny, z + nz)`.
   * **Culling Rule:** Emit a $1 \times 1$ sub-face quad if and only if `neighbor.is_air()`. (Adjacent solid cells—whether part of the *same* $4 \times 4$ block or a *different* neighboring block—automatically cull internal faces).
3. **Continuous UV Tiling Across Large Faces:** Instead of mapping `[0.0, 1.0]` per unit sub-face or stretching `[0.0, 1.0]` across the whole $4 \times 4$ block, compute local face coordinates `(u_idx, v_idx)` from `cell.unpack_offset()` so that:
   * A $1 \times 1$ block tiles the texture $1\times$ (`0.0..1.0`).
   * A $2 \times 2$ block tiles the texture $2\times$ across its face (`0.0..2.0`), with each unit sub-face receiving its exact quadrant (`[0..1]` or `[1..2]`).
   * A $4 \times 4$ block tiles the texture $4\times$ (`0.0..4.0`).
   * **Texture Atlas Constraint:** Use a **2D Array Texture** (`StandardMaterial` with array texture or vertex-colored + tiled UVs) rather than a packed 2D sprite sheet, so `uv > 1.0` wraps cleanly via `ImageAddressMode::Repeat` without bleeding into neighboring block textures.

### 3.4 3D DDA Raycasting (`raycast.rs`)
* Uses standard Amanatides & Woo 3D DDA stepping through $1 \times 1 \times 1$ cells along `(origin, direction)` up to `max_distance`.
* On hitting the first cell where `!cell.is_air()`:
  ```rust
  pub struct RaycastHit {
      pub hit_cell: IVec3,       // Exact 1x1 cell struck
      pub block_anchor: IVec3,   // Min corner of the hit block (1x1, 2x2, or 4x4)
      pub block_size: BlockSize, // Size of the hit block
      pub block_id: u16,
      pub face_normal: IVec3,    // Outward normal of the struck unit sub-face
  }
  ```
* **Placement Ghost Calculation:** When placing a new block of `selected_size: BlockSize` against `hit`:
  * If `face_normal` is positive (`+X`, `+Y`, or `+Z`), the new block starts flush against the hit cell's outer face: `place_anchor = hit.hit_cell + hit.face_normal` (optionally snapped to `hit.block_anchor` edges when holding a modifier key).
  * If `face_normal` is negative (`-X`, `-Y`, or `-Z`), offset by `selected_size`: `place_anchor = hit.hit_cell + hit.face_normal * selected_size.extent()`.

---

## 4. Client & Verification Architecture (`voxel_client`)

### 4.1 Automated Smoke-Test Harness (`smoke_test.rs`)
When invoked with `cargo run -p voxel_client -- --smoke-test`:
1. Bypasses procedural terrain and loads a fixed $3 \times 1 \times 3$ chunk flat floor (`y = 0..4`).
2. Places a deterministic test pattern at known coordinates:
   * One $4 \times 4 \times 4$ stone block at `(4, 4, 4)`.
   * Two $2 \times 2 \times 2$ wood blocks flush against its `+X` face at `(8, 4, 4)` and `(8, 6, 6)`.
   * Four $1 \times 1 \times 1$ grass blocks flush against its `+Z` face at `(4..8, 4, 8)`.
3. Spawns the camera at `(13.0, 11.0, 13.0)` looking at `(6.0, 5.5, 6.0)` with directional sunlight.
4. Waits 3 rendered frames so async chunk meshes upload to the RX 9070 XT, then spawns a `Screenshot::primary_window()` entity with an observer calling `save_to_disk("smoke_test.png")` and sending `AppExit::Success` once saved.

### 4.2 `AGENTS.md` Guardrails for OpenCode
Include an `AGENTS.md` file in the repo root instructing OpenCode:
* Always run `cargo test -p voxel_core` after editing `voxel_core`.
* Never add `bevy` as a dependency of `voxel_core`.
* Use Bevy 0.20 APIs (`Screenshot::primary_window()` + `.observe(save_to_disk(...))`, `Mesh3d`, `MeshMaterial3d`).
* After rendering or meshing changes, run `cargo run -p voxel_client -- --smoke-test` and inspect `smoke_test.png` via the vision tool to verify geometry, face culling, and UV tiling.

---

## 5. Phased Implementation Plan for Antigravity

| Phase | Deliverable | Automated Verification Gate |
| :--- | :--- | :--- |
| **Phase 1: Workspace & `voxel_core` Data Model** | Initialize Cargo workspace with `mold` linker. Implement `BlockSize`, `CellData`, `Chunk`, and `VoxelWorld` multi-size placement/removal across chunk boundaries. | `cargo test -p voxel_core` passes tests for: (a) $4\times4\times4$ placement across chunk seams, (b) overlap rejection when a single $1\times1$ cell blocks one corner of a $4\times4\times4$ volume, and (c) full $S^3$ cleanup when breaking any sub-cell. |
| **Phase 2: Sub-Face Mesher & 3D DDA Raycaster** | Implement `PaddedChunk` ($34^3$) extraction, unit sub-face occlusion culling, scaled UV generation, and `raycast()` anchor resolution. | `cargo test -p voxel_core` verifies: (a) exact quad count when a $2\times2$ block abuts a $4\times4$ block (12 exposed sub-faces instead of 16), (b) UV ranges `[0.0, 4.0]` on $4\times4$ faces, and (c) raycast hit + placement anchor math for all 6 faces. |
| **Phase 3: Bevy Client & `--smoke-test` Harness** | Build `voxel_client` on Bevy 0.20 with array texture loading, `Mesh3d` chunk spawning, and `--smoke-test` screenshot capture. | `cargo run -p voxel_client -- --smoke-test` exits with code `0`, outputs `smoke_test.png`, and vision inspection confirms clean seams and tiled textures on $1\times1$, $2\times2$, and $4\times4$ blocks. |
| **Phase 4: Async Chunk Streaming & Interactive Play** | Add `AsyncComputeTaskPool` background meshing, procedural noise terrain (`terrain.rs`), first-person fly/walk camera, wireframe selection box (`Gizmos`), and keys `1`/`2`/`3` to toggle $1\times1$, $2\times2$, and $4\times4$ placement sizes. | `cargo check --workspace`, all `voxel_core` tests pass, and interactive launch runs smoothly on RX 9070 XT. |
| **Phase 5: Greedy Sub-Face Merging (Optimization)** | Upgrade `mesher.rs` to merge contiguous exposed sub-faces belonging to the *same* block (reducing a standalone $4\times4\times4$ block from 96 quads back down to 6 quads while preserving sub-face splits where neighbors partially occlude a face). | Quad-count unit tests confirm 6 quads for an unobstructed $4\times4\times4$ block, split quads when partially occluded by a $1\times1$ block, and identical visual output in `smoke_test.png`. |