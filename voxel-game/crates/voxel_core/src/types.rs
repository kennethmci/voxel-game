//! Fundamental voxel types.
//!
//! All world coordinates are expressed in 1x1x1 base units (`IVec3`). A block
//! of size `S` placed at anchor coordinate `p = (x, y, z)` occupies the
//! half-open volume `[x, x + S) x [y, y + S) x [z, z + S)`.
//!
//! Placement alignment rule: arbitrary 1x1 grid snapping — blocks do *not*
//! need to align to multiples of 2 or 4; any anchor is valid provided all
//! `S^3` cells are `Air` and within world height bounds.

/// Solid block material ID. `0` means air.
pub type BlockId = u16;

pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
pub const PADDED_SIZE: usize = CHUNK_SIZE + 2; // 34
pub const PADDED_VOLUME: usize = PADDED_SIZE * PADDED_SIZE * PADDED_SIZE;

/// Power-of-two block extent in base units.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockSize {
    S1 = 1,
    S2 = 2,
    S4 = 4,
}

impl BlockSize {
    pub const ALL: [BlockSize; 3] = [BlockSize::S1, BlockSize::S2, BlockSize::S4];

    pub fn extent(self) -> i32 {
        self as i32
    }

    /// Reverse of `extent as u8`. Returns `None` for invalid extents (e.g. 0).
    pub fn from_u8(extent: u8) -> Option<Self> {
        match extent {
            1 => Some(Self::S1),
            2 => Some(Self::S2),
            4 => Some(Self::S4),
            _ => None,
        }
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
    /// Bit 7 of `anchor_offset`: set on blocks placed by `VoxelWorld::place_block`
    /// so player-built blocks (including natural materials like stone/dirt/grass)
    /// always render crisp instead of blending into smooth natural terrain.
    pub const FLAG_PLAYER_PLACED: u8 = 0x80;

    pub const AIR: Self = Self {
        block_id: 0,
        size: 0,
        anchor_offset: 0,
    };

    #[inline]
    pub fn is_air(self) -> bool {
        self.block_id == 0
    }

    #[inline]
    pub fn is_player_placed(self) -> bool {
        (self.anchor_offset & Self::FLAG_PLAYER_PLACED) != 0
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

/// The six cardinal face directions, used by the mesher and DDA raycaster.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceDir {
    Px,
    Nx,
    Py,
    Ny,
    Pz,
    Nz,
}

impl FaceDir {
    pub const ALL: [FaceDir; 6] = [
        FaceDir::Px,
        FaceDir::Nx,
        FaceDir::Py,
        FaceDir::Ny,
        FaceDir::Pz,
        FaceDir::Nz,
    ];

    /// Outward unit normal of the face in base-unit cell coordinates.
    pub fn normal(self) -> glam::IVec3 {
        use glam::IVec3;
        match self {
            FaceDir::Px => IVec3::X,
            FaceDir::Nx => IVec3::NEG_X,
            FaceDir::Py => IVec3::Y,
            FaceDir::Ny => IVec3::NEG_Y,
            FaceDir::Pz => IVec3::Z,
            FaceDir::Nz => IVec3::NEG_Z,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_offset_pack_roundtrip() {
        for dx in 0..4u8 {
            for dy in 0..4u8 {
                for dz in 0..4u8 {
                    let cell = CellData {
                        block_id: 1,
                        size: 4,
                        anchor_offset: CellData::pack_offset(dx, dy, dz),
                    };
                    assert_eq!(cell.unpack_offset(), glam::IVec3::new(dx as i32, dy as i32, dz as i32));
                }
            }
        }
    }

    #[test]
    fn block_size_from_u8_matches_extent() {
        for size in BlockSize::ALL {
            assert_eq!(BlockSize::from_u8(size.extent() as u8), Some(size));
        }
        assert_eq!(BlockSize::from_u8(0), None);
        assert_eq!(BlockSize::from_u8(3), None);
    }
}
