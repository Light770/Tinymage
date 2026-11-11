//! Generates a perceptual error heatmap image (PNG) from original and compressed RGBA buffers.
//! Color scale (Turbo/Viridis inspired):
//! ΔE = 0.00 -> Deep dark blue/black
//! ΔE = 0.02 -> Cyan / Green (barely noticeable)
//! ΔE = 0.05 -> Yellow / Orange (subtle)
//! ΔE >= 0.10 -> Intense Red / White (visible distortion)

use crate::perceptual::{OklabAlpha, SrgbLut};
use image::{ImageBuffer, Rgba};

pub fn generate_delta_e_heatmap(
    orig_rgba: &[u8],
    comp_rgba: &[u8],
    width: usize,
    height: usize,
    amplification: f32,
) -> Vec<u8> {
    let lut = SrgbLut::new();
    let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(width as u32, height as u32);

    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            let o = [
                orig_rgba[idx],
                orig_rgba[idx + 1],
                orig_rgba[idx + 2],
                orig_rgba[idx + 3],
            ];
            let c = [
                comp_rgba[idx],
                comp_rgba[idx + 1],
                comp_rgba[idx + 2],
                comp_rgba[idx + 3],
            ];

            // If both pixels are completely transparent, zero error
            if o[3] == 0 && c[3] == 0 {
                img.put_pixel(x as u32, y as u32, Rgba([15, 23, 42, 255]));
                continue;
            }

            let ok_o = OklabAlpha::from_rgba(o, &lut);
            let ok_c = OklabAlpha::from_rgba(c, &lut);
            let de = ok_o.dist_sq(ok_c).sqrt() * amplification;

            // Map `de` in [0.0 .. 1.0] to Turbo-like false color palette
            let t = de.clamp(0.0, 1.0);
            let (r, g, b) = turbo_colormap(t);
            img.put_pixel(x as u32, y as u32, Rgba([r, g, b, 255]));
        }
    }

    let mut png_bytes = Vec::new();
    let _ = img.write_to(
        &mut std::io::Cursor::new(&mut png_bytes),
        image::ImageFormat::Png,
    );
    png_bytes
}

fn turbo_colormap(t: f32) -> (u8, u8, u8) {
    // Piecewise smooth colormap: Dark Navy -> Cyan -> Green -> Yellow -> Red -> White
    let r = if t < 0.35 {
        (t / 0.35 * 30.0) as u8
    } else if t < 0.65 {
        (30.0 + (t - 0.35) / 0.30 * 210.0) as u8
    } else {
        (240.0 + (t - 0.65) / 0.35 * 15.0).min(255.0) as u8
    };

    let g = if t < 0.25 {
        (t / 0.25 * 160.0) as u8
    } else if t < 0.70 {
        (160.0 + (t - 0.25) / 0.45 * 85.0).min(245.0) as u8
    } else {
        (245.0 - (t - 0.70) / 0.30 * 180.0).max(10.0) as u8
    };

    let b = if t < 0.30 {
        (80.0 + t / 0.30 * 160.0) as u8
    } else if t < 0.55 {
        (240.0 - (t - 0.30) / 0.25 * 180.0) as u8
    } else {
        ((t - 0.55) / 0.45 * 100.0) as u8
    };

    (r, g, b)
}

