//! Image decoding (PNG/JPEG/HDR), PNG encoding for headless renders, and procedural PBR textures.

use std::io::Cursor;

use holo3_core::{HoloError, Result};
use image::ImageReader;
#[cfg(any(not(target_arch = "wasm32"), test))]
use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};

/// Decoded RGBA8 CPU image ready for GPU texture upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed row-major RGBA8 bytes (`width * height * 4`).
    pub rgba8: Vec<u8>,
}

impl DecodedImage {
    /// Decodes PNG, JPEG, or (on native) HDR bytes into an RGBA8 image.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let reader = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| HoloError::Serialization(format!("image format detection failed: {e}")))?;
        let dyn_img = reader
            .decode()
            .map_err(|e| HoloError::Serialization(format!("image decode failed: {e}")))?;
        let rgba = dyn_img.to_rgba8();
        Ok(Self {
            width: rgba.width(),
            height: rgba.height(),
            rgba8: rgba.into_raw(),
        })
    }

    /// Encodes an RGBA8 buffer to PNG bytes (used by headless offscreen rendering).
    #[cfg(any(not(target_arch = "wasm32"), test))]
    pub fn encode_png(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>> {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if rgba8.len() < expected {
            return Err(HoloError::InvalidParameter {
                name: "rgba8",
                message: format!(
                    "expected at least {expected} bytes for {width}x{height} RGBA8, got {}",
                    rgba8.len()
                ),
            });
        }
        let mut out = Vec::new();
        let encoder = PngEncoder::new(&mut out);
        encoder
            .write_image(&rgba8[..expected], width, height, ColorType::Rgba8.into())
            .map_err(|e| HoloError::Serialization(format!("PNG encode failed: {e}")))?;
        Ok(out)
    }

    /// Generates a crisp architectural checkerboard floor texture.
    pub fn procedural_checkerboard(
        size: u32,
        cells: u32,
        color_a: [u8; 4],
        color_b: [u8; 4],
    ) -> Self {
        let s = size.max(8);
        let c = cells.max(2);
        let mut rgba8 = Vec::with_capacity((s * s * 4) as usize);
        for y in 0..s {
            let cy = (y * c) / s;
            for x in 0..s {
                let cx = (x * c) / s;
                let color = if (cx + cy) % 2 == 0 { color_a } else { color_b };
                rgba8.extend_from_slice(&color);
            }
        }
        Self {
            width: s,
            height: s,
            rgba8,
        }
    }

    /// Generates a subtle UE5-style studio grid floor texture (dark tiles with clean accent lines).
    pub fn procedural_studio_grid(size: u32, cells: u32) -> Self {
        let s = size.max(16);
        let c = cells.max(2);
        let cell_px = (s / c).max(2);
        let mut rgba8 = Vec::with_capacity((s * s * 4) as usize);
        for y in 0..s {
            let ly = y % cell_px;
            let cy = y / cell_px;
            for x in 0..s {
                let lx = x % cell_px;
                let cx = x / cell_px;
                let is_major_border = x < 2 || y < 2;
                let is_cell_border = lx == 0 || ly == 0;
                let px = if is_major_border {
                    [115, 130, 152, 255]
                } else if is_cell_border {
                    [68, 76, 88, 255]
                } else if (cx + cy) % 2 == 0 {
                    [44, 48, 56, 255]
                } else {
                    [52, 57, 66, 255]
                };
                rgba8.extend_from_slice(&px);
            }
        }
        Self {
            width: s,
            height: s,
            rgba8,
        }
    }

    /// Generates a flat tangent-space normal map `(0.5, 0.5, 1.0)`.
    pub fn flat_normal_map() -> Self {
        Self {
            width: 1,
            height: 1,
            rgba8: vec![128, 128, 255, 255],
        }
    }
}
