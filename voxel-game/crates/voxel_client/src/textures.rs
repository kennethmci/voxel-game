//! Procedural block textures + block color palette.
//!
//! The spec's atlas constraint (no packed 2D sprite sheet; UVs > 1.0 must
//! wrap via `ImageAddressMode::Repeat` without bleeding) is satisfied with
//! the spec's sanctioned alternative: a 16x16 **texture array** with one
//! layer per `block_id`, tiled by the mesher's continuous UVs. Block identity
//! therefore lives in a vertex attribute (the layer index) instead of in a
//! color, which frees `ATTRIBUTE_COLOR` for the lighting channels.

use bevy::{
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

pub const TEXTURE_SIZE: u32 = 16;
/// Full mip chain for `16x16` tiles (`16 -> 8 -> 4 -> 2 -> 1`).
const BLOCK_MIP_LEVELS: u32 = 5;

/// Layers in the block texture array: one per `block_id`, with `0` reserved
/// for the magenta "unknown block" layer. Sized to a power of two above the
/// highest material ID (`SAND = 9`) so new strata never fold onto layer 0.
pub const BLOCK_LAYERS: u32 = 16;

/// Texture-array layer for a block id. Ids outside the palette fold back onto
/// layer 0 (magenta) rather than sampling a neighbor's pixels.
pub fn block_layer(id: u16) -> u32 {
    let layer = u32::from(id);
    if layer < BLOCK_LAYERS { layer } else { 0 }
}

/// Grayscale value for one texel: a subtle border plus deterministic speckle,
/// so tile seams and UV tiling stay visible in screenshots.
fn speckle(x: u32, y: u32) -> u8 {
    let edge = x == 0 || y == 0 || x == TEXTURE_SIZE - 1 || y == TEXTURE_SIZE - 1;
    if edge {
        190
    } else {
        235 - ((x * 7 + y * 13) % 5) as u8 * 7
    }
}

fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// The block palette as a `BLOCK_LAYERS`-deep 16x16 mipmapped texture array:
/// layer `i` is the speckle pattern tinted by [`block_color(i)`] followed by
/// its energy-preserving sRGB mip chain (`16 -> 8 -> 4 -> 2 -> 1`, layer-major).
/// Nearest magnification keeps close-up texels crisp, while trilinear
/// minification/mipmapping eliminates sub-pixel border shimmer on distant hills.
pub fn block_texture_array() -> Image {
    // 256 + 64 + 16 + 4 + 1 = 341 pixels per layer across 5 mip levels.
    let mut data = Vec::with_capacity((341 * 4 * BLOCK_LAYERS) as usize);
    for layer in 0..BLOCK_LAYERS {
        let tint = block_color(layer as u16);
        let mut lin = Vec::with_capacity((TEXTURE_SIZE * TEXTURE_SIZE) as usize);
        for y in 0..TEXTURE_SIZE {
            for x in 0..TEXTURE_SIZE {
                let v = speckle(x, y) as f32 / 255.0;
                let px = [
                    (tint[0] * v * 255.0) as u8,
                    (tint[1] * v * 255.0) as u8,
                    (tint[2] * v * 255.0) as u8,
                    255,
                ];
                data.extend_from_slice(&px);
                lin.push([
                    srgb_u8_to_linear(px[0]),
                    srgb_u8_to_linear(px[1]),
                    srgb_u8_to_linear(px[2]),
                ]);
            }
        }
        let mut size = TEXTURE_SIZE;
        while size > 1 {
            let next_size = size / 2;
            let mut next = Vec::with_capacity((next_size * next_size) as usize);
            for y in 0..next_size {
                for x in 0..next_size {
                    let i00 = ((2 * y) * size + (2 * x)) as usize;
                    let i10 = i00 + 1;
                    let i01 = i00 + size as usize;
                    let i11 = i01 + 1;
                    let avg = [
                        0.25 * (lin[i00][0] + lin[i10][0] + lin[i01][0] + lin[i11][0]),
                        0.25 * (lin[i00][1] + lin[i10][1] + lin[i01][1] + lin[i11][1]),
                        0.25 * (lin[i00][2] + lin[i10][2] + lin[i01][2] + lin[i11][2]),
                    ];
                    data.extend_from_slice(&[
                        linear_to_srgb_u8(avg[0]),
                        linear_to_srgb_u8(avg[1]),
                        linear_to_srgb_u8(avg[2]),
                        255,
                    ]);
                    next.push(avg);
                }
            }
            lin = next;
            size = next_size;
        }
    }
    let mut image = Image::new_fill(
        Extent3d {
            width: TEXTURE_SIZE,
            height: TEXTURE_SIZE,
            depth_or_array_layers: BLOCK_LAYERS,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.texture_descriptor.mip_level_count = BLOCK_MIP_LEVELS;
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..ImageSamplerDescriptor::nearest()
    });
    image
}

/// Palette color per block material ID (RGBA, linear-ish sRGB values). Also
/// used for debris and particles, which have no texture layer of their own.
pub fn block_color(id: u16) -> [f32; 4] {
    let rgb: [f32; 3] = match id {
        1 => [0.55, 0.55, 0.58], // stone
        2 => [0.55, 0.38, 0.24], // dirt
        3 => [0.36, 0.62, 0.28], // grass
        4 => [0.72, 0.55, 0.34], // wood
        5 => [1.00, 0.80, 0.40], // lantern (emissive)
        6 => [1.00, 0.91, 0.58], // glowstone (emissive)
        7 => [0.94, 0.96, 0.98], // snow (alpine caps)
        8 => [0.38, 0.38, 0.42], // cliff rock (exposed steep slopes)
        9 => [0.83, 0.76, 0.55], // sand / scree
        _ => [1.0, 0.0, 1.0],    // unknown: magenta
    };
    [rgb[0], rgb[1], rgb[2], 1.0]
}

/// Deterministic LCG so crack patterns are stable per stage (no rand dep).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// 16×16 transparent RGBA texture with dark cracks radiating from the tile
/// center; `stage` 0..=2 adds cracks/length. Used as an alpha-blend overlay
/// on a block being mined (the "half-broken" look).
pub fn crack_texture(stage: usize) -> Image {
    let stage = stage.min(2);
    let mut px = vec![[0u8; 4]; (TEXTURE_SIZE * TEXTURE_SIZE) as usize];
    let mut rng = Lcg(0x51ED + stage as u64 * 0x9E37);
    const DIRS: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let cracks = 3 + stage as usize;
    let len = 4 + stage * 3;
    let set = |px: &mut Vec<[u8; 4]>, x: i32, y: i32| {
        if x >= 0 && y >= 0 && x < TEXTURE_SIZE as i32 && y < TEXTURE_SIZE as i32 {
            px[(y * TEXTURE_SIZE as i32 + x) as usize] = [25, 25, 25, 235];
        }
    };
    for _ in 0..cracks {
        let (mut dx, mut dy) = DIRS[rng.below(8) as usize];
        let mut x = 8 + dx;
        let mut y = 8 + dy;
        for _ in 0..len {
            set(&mut px, x, y);
            // Occasionally jitter the direction (keeps cracks jagged).
            if rng.below(3) == 0 {
                let (jx, jy) = DIRS[rng.below(8) as usize];
                dx = (dx + jx).clamp(-1, 1);
                dy = (dy + jy).clamp(-1, 1);
                if dx == 0 && dy == 0 {
                    dx = 1;
                }
            }
            x += dx;
            y += dy;
        }
        // A couple of speckles near the center for a shattered look.
        set(&mut px, 8 + rng.below(5) as i32 - 2, 8 + rng.below(5) as i32 - 2);
    }
    let mut image = Image::new_fill(
        Extent3d {
            width: TEXTURE_SIZE,
            height: TEXTURE_SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.data = Some(px.into_iter().flatten().collect());
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// 256×256 tileable cloud noise (linear RGBA8 data texture):
/// R = low-freq puffs, G = high-freq wisps, B = billows (`1 - |2n - 1|`),
/// A = low-freq erosion warped by R. Sampling this hardware-filtered tile is
/// far cheaper than evaluating FBM per raymarch step in `clouds.wesl`, and
/// `voxel_light.wesl` re-samples the same field for terrain cloud shadows.
pub fn cloud_noise_texture() -> Image {
    const S: u32 = 256;

    fn hash(ix: i32, iy: i32, seed: u32) -> f32 {
        let mut n = (ix as u32)
            .wrapping_mul(0x9E37_79B1)
            .rotate_left(7)
            ^ (iy as u32).wrapping_mul(0x85EBCA6B)
            ^ seed.wrapping_mul(0xC2B2_AE35);
        n ^= n >> 15;
        n = n.wrapping_mul(0x27F4_CF71);
        n ^= n >> 16;
        n as f32 / u32::MAX as f32
    }

    /// Tileable value noise: the lattice hash wraps every `period` cells, so
    /// `x in 0..period` tiles seamlessly.
    fn vnoise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
        let xi = x.floor() as i32;
        let yi = y.floor() as i32;
        let fx = x - xi as f32;
        let fy = y - yi as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let x0 = xi.rem_euclid(period);
        let y0 = yi.rem_euclid(period);
        let n00 = hash(x0, y0, seed);
        let n10 = hash(x0 + 1, y0, seed);
        let n01 = hash(x0, y0 + 1, seed);
        let n11 = hash(x0 + 1, y0 + 1, seed);
        let a = n00 + (n10 - n00) * sx;
        let b = n01 + (n11 - n01) * sx;
        a + (b - a) * sy
    }

    let mut data = vec![0u8; (S * S * 4) as usize];
    for y in 0..S {
        for x in 0..S {
            let i = ((y * S + x) * 4) as usize;
            let r = vnoise(x as f32 / 8.0, y as f32 / 8.0, 32, 1);
            let g = vnoise(x as f32 / 2.0, y as f32 / 2.0, 128, 2);
            let b = 1.0 - (2.0 * vnoise(x as f32 / 4.0, y as f32 / 4.0, 64, 3) - 1.0).abs();
            let a = vnoise(x as f32 / 16.0 + r * 2.0, y as f32 / 16.0 + r * 2.0, 16, 4);
            data[i] = (r * 255.0) as u8;
            data[i + 1] = (g * 255.0) as u8;
            data[i + 2] = (b * 255.0) as u8;
            data[i + 3] = (a * 255.0) as u8;
        }
    }
    let mut image = Image::new_fill(
        Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8Unorm,
        default(),
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..ImageSamplerDescriptor::linear()
    });
    image
}
