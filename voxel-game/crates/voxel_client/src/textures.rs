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
/// highest material ID (`WATER = 10`) so new strata never fold onto layer 0.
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

/// Per-block surface material properties — the single table a new block type
/// adds ONE row to. `block_color` and `block_pbr_texture_array` both read it,
/// so albedo and micro-surface can never drift apart.
#[derive(Clone, Copy, Debug)]
pub struct BlockMaterialProps {
    /// Linear albedo tint (sRGB-ish values, same convention as before).
    pub base_color: [f32; 3],
    /// Perceptual roughness `0..=1` (GGX alpha = roughness²).
    pub roughness: f32,
    /// Metallic factor (all voxels are dielectric today; hook for future ore).
    // Consumed by a future ore/metal block (hook kept for the material table).
    #[allow(dead_code)]
    pub metallic: f32,
    /// Normal-map perturbation multiplier baked into the PBR array's RG.
    pub bump_strength: f32,
    /// Emissive mask `0..=1` (HDR boost applied in the shader).
    pub emissive: f32,
}

/// The material table, indexed by `block_id`. Roughness values follow the
/// cinematic-lighting plan: stone 0.78, dirt 0.92, grass 0.85, wood 0.72,
/// snow 0.45, lantern/glowstone 0.35.
pub fn block_props(id: u16) -> BlockMaterialProps {
    let (base_color, roughness, bump_strength, emissive) = match id {
        1 => ([0.55, 0.55, 0.58], 0.78, 1.00, 0.0), // stone
        2 => ([0.55, 0.38, 0.24], 0.92, 0.80, 0.0), // dirt
        3 => ([0.30, 0.52, 0.22], 0.88, 0.70, 0.0), // grass
        4 => ([0.72, 0.55, 0.34], 0.72, 1.20, 0.0), // wood
        5 => ([1.00, 0.80, 0.40], 0.35, 0.40, 1.0), // lantern (emissive)
        6 => ([1.00, 0.91, 0.58], 0.35, 0.40, 1.0), // glowstone (emissive)
        7 => ([0.94, 0.96, 0.98], 0.45, 0.50, 0.0), // snow (alpine caps)
        8 => ([0.38, 0.38, 0.42], 0.82, 1.10, 0.0), // cliff rock
        9 => ([0.83, 0.76, 0.55], 0.88, 0.70, 0.0), // sand / scree
        10 => ([0.16, 0.45, 0.62], 0.15, 0.30, 0.0), // water (fluid; see water.rs)
        _ => ([1.0, 0.0, 1.0], 0.50, 0.50, 0.0),    // unknown: magenta
    };
    BlockMaterialProps { base_color, roughness, metallic: 0.0, bump_strength, emissive }
}

/// Palette color per block material ID (RGBA, linear-ish sRGB values). Also
/// used for debris and particles, which have no texture layer of their own.
pub fn block_color(id: u16) -> [f32; 4] {
    let c = block_props(id).base_color;
    [c[0], c[1], c[2], 1.0]
}

/// Sobel gradient of the shared speckle height field at `(x, y)`, wrapping so
/// the derived normal map tiles seamlessly like the albedo does.
fn speckle_sobel(x: u32, y: u32) -> (f32, f32) {
    let h = |dx: i32, dy: i32| {
        speckle(
            (x as i32 + dx).rem_euclid(TEXTURE_SIZE as i32) as u32,
            (y as i32 + dy).rem_euclid(TEXTURE_SIZE as i32) as u32,
        ) as f32
            / 255.0
    };
    let gx = (h(-1, -1) + 2.0 * h(-1, 0) + h(-1, 1)) - (h(1, -1) + 2.0 * h(1, 0) + h(1, 1));
    let gy = (h(-1, -1) + 2.0 * h(0, -1) + h(1, -1)) - (h(-1, 1) + 2.0 * h(0, 1) + h(1, 1));
    (gx, gy)
}

/// Companion to [`block_texture_array`]: same layer layout, but each texel is
/// a **linear** (`Rgba8Unorm`, NOT srgb) micro-surface packet:
/// `R,G` = tangent-space normal `(nx, ny)` (Sobel of the speckle height field
/// scaled by the block's `bump_strength`, encoded `0.5 + 0.5 * n`),
/// `B` = perceptual roughness, `A` = emissive mask. Mips average the encoded
/// bytes linearly (no gamma), and the shader renormalizes after filtering.
pub fn block_pbr_texture_array() -> Image {
    let mut data = Vec::with_capacity((341 * 4 * BLOCK_LAYERS) as usize);
    for layer in 0..BLOCK_LAYERS {
        let props = block_props(layer as u16);
        let mut base = Vec::with_capacity((TEXTURE_SIZE * TEXTURE_SIZE) as usize);
        for y in 0..TEXTURE_SIZE {
            for x in 0..TEXTURE_SIZE {
                let (gx, gy) = speckle_sobel(x, y);
                // Subtle bevel/speckle relief without harsh grazing glare.
                let nx = (-(gx * 1.5) * props.bump_strength).clamp(-1.0, 1.0);
                let ny = (-(gy * 1.5) * props.bump_strength).clamp(-1.0, 1.0);
                let px = [
                    ((0.5 + 0.5 * nx) * 255.0) as u8,
                    ((0.5 + 0.5 * ny) * 255.0) as u8,
                    (props.roughness * 255.0) as u8,
                    (props.emissive * 255.0) as u8,
                ];
                data.extend_from_slice(&px);
                base.push(px.map(|b| b as f32 / 255.0));
            }
        }
        // Linear box-filter mip chain (encoded normals/roughness are already
        // linear data — averaging bytes is exactly what the sampler would do).
        let mut size = TEXTURE_SIZE;
        let mut cur = base;
        while size > 1 {
            let next_size = size / 2;
            let mut next = Vec::with_capacity((next_size * next_size) as usize);
            for y in 0..next_size {
                for x in 0..next_size {
                    let i00 = ((2 * y) * size + (2 * x)) as usize;
                    let i10 = i00 + 1;
                    let i01 = i00 + size as usize;
                    let i11 = i01 + 1;
                    let mut px = [0u8; 4];
                    for c in 0..4 {
                        let avg = 0.25
                            * (cur[i00][c] + cur[i10][c] + cur[i01][c] + cur[i11][c]);
                        px[c] = (avg * 255.0) as u8;
                    }
                    data.extend_from_slice(&px);
                    next.push(px.map(|b| b as f32 / 255.0));
                }
            }
            cur = next;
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
        &[128, 128, 200, 0],
        TextureFormat::Rgba8Unorm,
        default(),
    );
    image.texture_descriptor.mip_level_count = BLOCK_MIP_LEVELS;
    image.data = Some(data);
    // Fully linear filtering: micro-relief should soften (not shimmer) with
    // distance; the shader additionally fades the perturbation to flat.
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..ImageSamplerDescriptor::linear()
    });
    image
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

/// Human-readable ASCII display name for a block ID (used by the hotbar toast).
pub fn block_name(id: u16) -> &'static str {
    match id {
        1 => "Stone",
        2 => "Dirt",
        3 => "Grass",
        4 => "Wood",
        5 => "Lantern",
        6 => "Glowstone",
        7 => "Snow",
        8 => "Cliff Rock",
        9 => "Sand",
        10 => "Water",
        _ => "Unknown",
    }
}

/// Procedural 32x32 isometric 3-face cube icon for the HUD hotbar, rendered
/// from the same [`block_color`] + [`speckle`] palette as the in-world atlas.
pub fn block_icon_image(id: u16) -> Image {
    const S: u32 = 32;
    let tint = block_color(id);
    let mut data = vec![0u8; (S * S * 4) as usize];
    let cx = 15.5f32;
    let cy = 15.5f32;
    let r = 12.0f32; // half-width of isometric hex
    let hy = 6.2f32; // half-height of top diamond
    let side_h = 12.0f32; // vertical height of side faces

    for py in 0..S {
        for px in 0..S {
            let x = px as f32 - cx;
            let y = py as f32 - cy;
            // Top diamond centered at (0, -side_h/2)
            let top_y = y + side_h * 0.5;
            let in_top = (x.abs() / r + top_y.abs() / hy) <= 1.0;

            // Left face: x in [-r, 0], top edge at y = -side_h/2 + hy*(1 + x/r)
            let left_top = -side_h * 0.5 + hy * (1.0 + x / r);
            let in_left = !in_top && x >= -r && x <= 0.0 && y >= left_top && y <= left_top + side_h;

            // Right face: x in [0, r], top edge at y = -side_h/2 + hy*(1 - x/r)
            let right_top = -side_h * 0.5 + hy * (1.0 - x / r);
            let in_right = !in_top && x > 0.0 && x <= r && y >= right_top && y <= right_top + side_h;

            let (shade, u, v) = if in_top {
                let u = ((x / r + top_y / hy) * 0.5 + 0.5).clamp(0.0, 0.999);
                let v = ((top_y / hy - x / r) * 0.5 + 0.5).clamp(0.0, 0.999);
                (1.00f32, u, v)
            } else if in_left {
                let u = ((x + r) / r).clamp(0.0, 0.999);
                let v = ((y - left_top) / side_h).clamp(0.0, 0.999);
                (0.78f32, u, v)
            } else if in_right {
                let u = (x / r).clamp(0.0, 0.999);
                let v = ((y - right_top) / side_h).clamp(0.0, 0.999);
                (0.58f32, u, v)
            } else {
                continue;
            };

            let tx = (u * TEXTURE_SIZE as f32) as u32 % TEXTURE_SIZE;
            let ty = (v * TEXTURE_SIZE as f32) as u32 % TEXTURE_SIZE;
            let sp = speckle(tx, ty) as f32 / 255.0;
            let i = ((py * S + px) * 4) as usize;
            data[i] = (tint[0] * sp * shade * 255.0).clamp(0.0, 255.0) as u8;
            data[i + 1] = (tint[1] * sp * shade * 255.0).clamp(0.0, 255.0) as u8;
            data[i + 2] = (tint[2] * sp * shade * 255.0).clamp(0.0, 255.0) as u8;
            data[i + 3] = 255;
        }
    }

    let mut image = Image::new_fill(
        Extent3d { width: S, height: S, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// 16x16 pixel-art golden sun icon for the HUD clock dial.
pub fn sun_icon_image() -> Image {
    const S: u32 = 16;
    let mut data = vec![0u8; (S * S * 4) as usize];
    for y in 0..S {
        for x in 0..S {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let d = (dx * dx + dy * dy).sqrt();
            let i = ((y * S + x) * 4) as usize;
            if d <= 4.3 {
                data[i] = 255;
                data[i + 1] = 225;
                data[i + 2] = 95;
                data[i + 3] = 255;
            } else if d <= 6.8 && (dx.abs() < 1.1 || dy.abs() < 1.1 || (dx.abs() - dy.abs()).abs() < 1.1) {
                data[i] = 255;
                data[i + 1] = 190;
                data[i + 2] = 60;
                data[i + 3] = 220;
            }
        }
    }
    let mut image = Image::new_fill(
        Extent3d { width: S, height: S, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// 16x16 pixel-art silver crescent moon icon for the HUD clock dial.
pub fn moon_icon_image() -> Image {
    const S: u32 = 16;
    let mut data = vec![0u8; (S * S * 4) as usize];
    for y in 0..S {
        for x in 0..S {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let d1 = (dx * dx + dy * dy).sqrt();
            let d2 = ((dx - 2.6).powi(2) + (dy + 1.4).powi(2)).sqrt();
            if d1 <= 5.2 && d2 > 4.2 {
                let i = ((y * S + x) * 4) as usize;
                data[i] = 220;
                data[i + 1] = 232;
                data[i + 2] = 252;
                data[i + 3] = 255;
            }
        }
    }
    let mut image = Image::new_fill(
        Extent3d { width: S, height: S, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    image
}

/// 9-layer 16x16 Minecraft-style alpha-cutout sprite texture array for crossed
/// 2D grass, wildflowers, shoreline reeds, and floating lily pads:
///   0..=3: varied grass tufts (short, tall, lush fern, wild seed-head)
///   4: yellow dandelion, 5: red poppy, 6: lavender bellflower
///   7: tall shoreline cattail reed, 8: floating water lily pad + lotus bud.
pub fn veg_sprite_texture_array() -> Image {
    const S: u32 = 16;
    const LAYERS: u32 = 12;
    let mut data = vec![0u8; (S * S * 4 * LAYERS) as usize];

    let set_px = |buf: &mut [u8], layer: u32, x: i32, y: i32, rgba: [u8; 4]| {
        if x < 0 || y < 0 || x >= S as i32 || y >= S as i32 {
            return;
        }
        let idx = ((layer * S * S + y as u32 * S + x as u32) * 4) as usize;
        buf[idx..idx + 4].copy_from_slice(&rgba);
    };

    // Draw one curved pixel-art grass blade from base `(bx, 15)` upward `h` px
    // leaning by `lean` pixels at the tip.
    let draw_blade = |buf: &mut [u8], layer: u32, bx: f32, h: i32, lean: f32, dark: [u8; 4], tip: [u8; 4]| {
        for step in 0..h {
            let t = step as f32 / (h.max(1) as f32);
            let x = (bx + lean * t * t).round() as i32;
            let y = 15 - step;
            let col = [
                (dark[0] as f32 + (tip[0] as f32 - dark[0] as f32) * t) as u8,
                (dark[1] as f32 + (tip[1] as f32 - dark[1] as f32) * t) as u8,
                (dark[2] as f32 + (tip[2] as f32 - dark[2] as f32) * t) as u8,
                255,
            ];
            set_px(buf, layer, x, y, col);
        }
    };

    let g_dark = [36, 92, 30, 255];
    let g_mid = [58, 134, 42, 255];
    let g_tip = [96, 168, 56, 255];
    let g_lush_dark = [28, 78, 28, 255];
    let g_lush_tip = [82, 158, 52, 255];

    // Layer 0: Short crisp grass tuft
    for &(bx, h, lean) in &[(3.0, 7, -1.8), (5.0, 10, -1.2), (7.0, 9, 0.3), (9.0, 11, 1.4), (11.0, 8, 2.0), (13.0, 6, 1.5)] {
        draw_blade(&mut data, 0, bx, h, lean, g_dark, g_tip);
    }

    // Layer 1: Tall swaying meadow grass
    for &(bx, h, lean) in &[(2.0, 10, -1.8), (4.0, 13, -2.2), (6.0, 15, -0.8), (8.0, 14, 1.0), (10.0, 15, 2.0), (12.0, 11, 2.2), (14.0, 8, 1.5)] {
        draw_blade(&mut data, 1, bx, h, lean, g_dark, g_tip);
    }

    // Layer 2: Lush fern-like clump
    for &(bx, h, lean) in &[(3.0, 9, -2.5), (5.0, 12, -2.0), (7.0, 13, -0.5), (8.0, 14, 0.5), (10.0, 12, 2.0), (12.0, 9, 2.5)] {
        draw_blade(&mut data, 2, bx, h, lean, g_lush_dark, g_lush_tip);
        draw_blade(&mut data, 2, bx + 1.0, (h - 2).max(3), lean * 0.8, g_lush_dark, g_mid);
    }

    // Layer 3: Wild grass with warm golden seed tips
    for &(bx, h, lean) in &[(3.0, 11, -1.6), (6.0, 14, -0.6), (8.0, 13, 0.9), (11.0, 12, 1.8), (13.0, 9, 2.0)] {
        draw_blade(&mut data, 3, bx, h, lean, g_dark, g_mid);
    }
    for &(sx, sy) in &[(5, 2), (5, 3), (9, 3), (12, 4)] {
        set_px(&mut data, 3, sx, sy, [175, 162, 82, 255]);
    }

    // Layers 4..=6: Wildflowers (stem + small leaves + pixel-art blossom)
    let flower_specs: [(u32, [u8; 4], [u8; 4]); 3] = [
        (4, [240, 200, 38, 255], [255, 232, 110, 255]),  // yellow dandelion
        (5, [215, 38, 36, 255], [250, 95, 72, 255]),     // red poppy
        (6, [152, 112, 224, 255], [198, 168, 250, 255]), // lavender bellflower
    ];
    for (layer, petal, center) in flower_specs {
        draw_blade(&mut data, layer, 5.0, 6, -1.6, g_dark, g_mid);
        draw_blade(&mut data, layer, 10.0, 6, 1.6, g_dark, g_mid);
        draw_blade(&mut data, layer, 7.5, 11, 0.4, g_dark, g_mid);
        set_px(&mut data, layer, 6, 10, g_mid);
        set_px(&mut data, layer, 9, 9, g_mid);
        for &(dx, dy) in &[(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1)] {
            set_px(&mut data, layer, 8 + dx, 5 + dy, petal);
        }
        set_px(&mut data, layer, 8, 5, center);
    }

    // Layer 7: Tall shoreline reeds & cattails
    let reed_dark = [34, 82, 28, 255];
    let reed_tip = [78, 128, 44, 255];
    let cattail = [98, 56, 30, 255];
    let cattail_hi = [126, 74, 42, 255];
    for &(bx, h, lean) in &[(3.0, 13, -1.6), (6.0, 15, -0.5), (9.0, 14, 0.7), (12.0, 12, 1.8)] {
        draw_blade(&mut data, 7, bx, h, lean, reed_dark, reed_tip);
    }
    // Two cattail seed heads on the tallest stalks
    for y in 2..=5 {
        set_px(&mut data, 7, 5, y, cattail);
        set_px(&mut data, 7, 6, y, cattail_hi);
    }
    for y in 3..=6 {
        set_px(&mut data, 7, 9, y, cattail);
        set_px(&mut data, 7, 10, y, cattail_hi);
    }

    // Layer 8: Floating water lily pad (notched circular leaf + tiny pink lotus bud)
    for y in 0..S as i32 {
        for x in 0..S as i32 {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let d = (dx * dx + dy * dy).sqrt();
            // V-notch on the +X side
            let in_notch = dx > 0.5 && dy.abs() < dx * 0.42;
            if d <= 6.6 && !in_notch {
                let rim = d > 5.4;
                let col = if rim { [34, 96, 34, 255] } else { [54, 138, 48, 255] };
                set_px(&mut data, 8, x, y, col);
            }
        }
    }
    // Tiny lotus bud near center
    set_px(&mut data, 8, 6, 7, [238, 162, 188, 255]);
    set_px(&mut data, 8, 7, 6, [248, 196, 214, 255]);
    set_px(&mut data, 8, 7, 7, [252, 224, 140, 255]);

    // Layer 9 (sprite_id 10): Distant Oak tree 2D billboard (sturdy trunk + rounded canopy)
    for y in 9..16 {
        set_px(&mut data, 9, 7, y, [88, 60, 36, 255]);
        set_px(&mut data, 9, 8, y, [72, 48, 28, 255]);
    }
    for y in 1..11 {
        for x in 1..15 {
            let dx = (x as f32 - 7.5) / 6.2;
            let dy = (y as f32 - 5.5) / 4.8;
            let d2 = dx * dx + dy * dy;
            if d2 <= 1.0 {
                let hi = y < 5 && d2 < 0.72;
                let lo = y > 7;
                let col = if hi {
                    [78, 142, 52, 255]
                } else if lo {
                    [36, 78, 28, 255]
                } else {
                    [54, 110, 38, 255]
                };
                set_px(&mut data, 9, x, y, col);
            }
        }
    }

    // Layer 10 (sprite_id 11): Distant Pine/Spruce tree 2D billboard (conical evergreen tiers)
    for y in 11..16 {
        set_px(&mut data, 10, 7, y, [74, 50, 32, 255]);
        set_px(&mut data, 10, 8, y, [60, 40, 26, 255]);
    }
    for y in 0..13 {
        // Tiered triangular silhouette widening toward the base
        let tier_bump = if y % 4 == 3 { 1.3 } else { 0.0 };
        let half_w = (0.6 + (y as f32) * 0.45 + tier_bump).min(6.4);
        for x in 1..15 {
            let dx = (x as f32 - 7.5).abs();
            if dx <= half_w {
                let col = if y < 4 {
                    [44, 104, 46, 255]
                } else if y % 4 == 3 {
                    [22, 58, 30, 255]
                } else {
                    [32, 80, 38, 255]
                };
                set_px(&mut data, 10, x, y, col);
            }
        }
    }

    // Layer 11 (sprite_id 12): Distant Birch tree 2D billboard (pale trunk + airy high crown)
    for y in 7..16 {
        let bark = if y % 3 == 0 { [165, 162, 154, 255] } else { [218, 214, 206, 255] };
        set_px(&mut data, 11, 7, y, bark);
        if y > 11 {
            set_px(&mut data, 11, 8, y, [190, 186, 178, 255]);
        }
    }
    for y in 1..9 {
        for x in 3..13 {
            let dx = (x as f32 - 7.5) / 4.6;
            let dy = (y as f32 - 4.5) / 3.8;
            if dx * dx + dy * dy <= 1.0 {
                let col = if y < 4 {
                    [102, 162, 62, 255]
                } else if y > 6 {
                    [58, 112, 42, 255]
                } else {
                    [78, 138, 52, 255]
                };
                set_px(&mut data, 11, x, y, col);
            }
        }
    }

    let mut image = Image::new_fill(
        Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: LAYERS,
        },
        TextureDimension::D2,
        &[0, 0, 0, 0],
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        ..ImageSamplerDescriptor::nearest()
    });
    image
}
