//! Entropy-Aware & Run-Preserving Adaptive Sierra-Lite Error Diffusion Dithering
//! with Non-Accumulating Perceptual Dead-Zone + Row-Coherent Predictor Residual Quantizer.

use crate::perceptual::{OklabAlpha, PsychovisualMap, SrgbLut};
use crate::quantizer::QuantizedPalette;

/// Maps an RGBA image to palette indices (0..palette.len()) and reconstructs the quantized RGBA
/// using our Entropy-Aware, Run-Preserving Adaptive Sierra-Lite Error Diffusion algorithm
/// with Non-Accumulating Perceptual Dead-Zone Error Attenuation.
pub fn dither_to_palette(
    rgba: &[u8],
    width: usize,
    height: usize,
    palette: &QuantizedPalette,
    map: &PsychovisualMap,
    quality: f32,
) -> (Vec<u8>, Vec<u8>) {
    let n = width * height;
    let lut = SrgbLut::new();
    let mut indices = vec![0u8; n];
    let mut reconstructed = vec![0u8; n * 4];

    if palette.rgba_palette.is_empty() || n == 0 {
        return (indices, reconstructed);
    }

    let nearest_lut = OpaquePaletteLut::build(palette, &lut);

    // Error buffers for current row and next row in 4D OklabAlpha coordinates
    let mut err_curr = vec![[0.0f32; 4]; width + 2];
    let mut err_next = vec![[0.0f32; 4]; width + 2];

    let q_norm = (quality / 100.0).clamp(0.05, 1.0);
    let run_lock_scale = 0.80 + (1.0 - q_norm) * 0.85;
    let max_err_clamp = 0.032f32;

    for y in 0..height {
        err_next.fill([0.0f32; 4]);

        for x in 0..width {
            let idx = y * width + x;
            let px = [
                rgba[idx * 4],
                rgba[idx * 4 + 1],
                rgba[idx * 4 + 2],
                rgba[idx * 4 + 3],
            ];

            // Fast path for completely transparent pixels
            if px[3] == 0 && palette.rgba_palette[0][3] == 0 {
                indices[idx] = 0;
                reconstructed[idx * 4..idx * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }

            let orig_ok = OklabAlpha::from_rgba(px, &lut);
            let tol = map.tolerance[idx] * run_lock_scale;

            // Check the undithered nearest palette entry first for Perceptual Dead-Zone check
            let (raw_nearest_idx, raw_nearest_d2) =
                nearest_lut.find_nearest(palette, orig_ok, px);

            let deadzone_d2 = (tol * 0.72) * (tol * 0.72);
            let bleed = if raw_nearest_d2 <= deadzone_d2 {
                0.0
            } else {
                map.dither_strength[idx]
            };

            let e = err_curr[x + 1];
            let target_ok = OklabAlpha {
                l: (orig_ok.l + (e[0] * bleed).clamp(-max_err_clamp, max_err_clamp)).clamp(0.0, 1.0),
                a: orig_ok.a + (e[1] * bleed).clamp(-max_err_clamp, max_err_clamp),
                b: orig_ok.b + (e[2] * bleed).clamp(-max_err_clamp, max_err_clamp),
                alpha: (orig_ok.alpha + (e[3] * bleed).clamp(-max_err_clamp, max_err_clamp))
                    .clamp(0.0, 1.15),
            };

            let (mut best_pal_idx, best_d2) = if bleed == 0.0 {
                (raw_nearest_idx, raw_nearest_d2)
            } else {
                nearest_lut.find_nearest(palette, target_ok, px)
            };

            // 2D LZ77 Run-Preserving Hysteresis:
            // Prefer locking onto `left` (x-1) first for horizontal LZ77 run length,
            // or `up` (y-1) second for PNG Up-filter zero residuals.
            let max_orig_d2 = tol * tol * 1.75;
            let max_hyst_d2 = tol * tol * 1.05;

            let mut locked = false;
            if x > 0 {
                let left_idx = indices[idx - 1];
                let cand_ok = palette.oklab_palette[left_idx as usize];
                let d2_orig = orig_ok.dist_sq(cand_ok);
                let d2_targ = target_ok.dist_sq(cand_ok);
                if d2_orig <= max_orig_d2 && d2_targ <= best_d2 + max_hyst_d2 {
                    best_pal_idx = left_idx;
                    locked = true;
                }
            }

            if !locked && y > 0 {
                let up_idx = indices[idx - width];
                let cand_ok = palette.oklab_palette[up_idx as usize];
                let d2_orig = orig_ok.dist_sq(cand_ok);
                let d2_targ = target_ok.dist_sq(cand_ok);
                if d2_orig <= max_orig_d2 * 0.92 && d2_targ <= best_d2 + max_hyst_d2 * 0.90 {
                    best_pal_idx = up_idx;
                    locked = true;
                }
            }

            indices[idx] = best_pal_idx;
            let chosen_rgba = palette.rgba_palette[best_pal_idx as usize];
            reconstructed[idx * 4..idx * 4 + 4].copy_from_slice(&chosen_rgba);

            // Non-Accumulating Dead-Zone Error Propagation:
            // If the chosen palette color is already within perceptual dead-zone of `orig_ok`,
            // do NOT integrate sub-threshold noise into periodic dither spikes!
            let chosen_ok = palette.oklab_palette[best_pal_idx as usize];
            let orig_to_chosen_d2 = orig_ok.dist_sq(chosen_ok);
            let prop_scale = if bleed == 0.0 || orig_to_chosen_d2 <= deadzone_d2 {
                0.0
            } else if locked {
                0.45 * bleed
            } else {
                0.78 * bleed
            };

            if prop_scale > 0.0 {
                let res = [
                    (target_ok.l - chosen_ok.l) * prop_scale,
                    (target_ok.a - chosen_ok.a) * prop_scale,
                    (target_ok.b - chosen_ok.b) * prop_scale,
                    (target_ok.alpha - chosen_ok.alpha) * prop_scale,
                ];

                // Sierra-Lite 2-row 3-tap filter: [x+1,y]=2/4, [x-1,y+1]=1/4, [x,y+1]=1/4
                for c in 0..4 {
                    err_curr[x + 2][c] += res[c] * 0.50;
                    err_next[x][c] += res[c] * 0.25;
                    err_next[x + 1][c] += res[c] * 0.25;
                }
            }
        }

        std::mem::swap(&mut err_curr, &mut err_next);
    }

    (indices, reconstructed)
}

/// Fast 3D lookup accelerator for opaque colors, with exact fallback for semi-transparent colors.
struct OpaquePaletteLut {
    candidates: Vec<[u8; 8]>,
    has_semi_transparent: bool,
}

impl OpaquePaletteLut {
    fn build(palette: &QuantizedPalette, lut: &SrgbLut) -> Self {
        let has_semi_transparent = palette
            .rgba_palette
            .iter()
            .any(|c| c[3] > 0 && c[3] < 255);

        if palette.oklab_palette.len() <= 24 {
            return Self {
                candidates: Vec::new(),
                has_semi_transparent,
            };
        }

        let mut candidates = vec![[0u8; 8]; 16 * 16 * 16];
        for r_bin in 0..16 {
            let r = (r_bin as u8) * 17;
            for g_bin in 0..16 {
                let g = (g_bin as u8) * 17;
                for b_bin in 0..16 {
                    let b = (b_bin as u8) * 17;
                    let cell_ok = OklabAlpha::from_rgba([r, g, b, 255], lut);

                    let mut best = [(f32::MAX, 0u8); 8];
                    for (i, &p_ok) in palette.oklab_palette.iter().enumerate() {
                        let d2 = cell_ok.dist_sq(p_ok);
                        if d2 < best[7].0 {
                            best[7] = (d2, i as u8);
                            for k in (1..8).rev() {
                                if best[k].0 < best[k - 1].0 {
                                    best.swap(k, k - 1);
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                    let cell_idx = (r_bin << 8) | (g_bin << 4) | b_bin;
                    candidates[cell_idx] = [
                        best[0].1, best[1].1, best[2].1, best[3].1, best[4].1, best[5].1,
                        best[6].1, best[7].1,
                    ];
                }
            }
        }

        Self {
            candidates,
            has_semi_transparent,
        }
    }

    #[inline]
    fn find_nearest(
        &self,
        palette: &QuantizedPalette,
        target_ok: OklabAlpha,
        orig_rgba: [u8; 4],
    ) -> (u8, f32) {
        if self.candidates.is_empty() || orig_rgba[3] < 250 || self.has_semi_transparent {
            return palette.find_nearest(target_ok);
        }

        let approx_rgba = target_ok.to_rgba();
        let cell_idx = (((approx_rgba[0] >> 4) as usize) << 8)
            | (((approx_rgba[1] >> 4) as usize) << 4)
            | ((approx_rgba[2] >> 4) as usize);
        let cands = self.candidates[cell_idx];

        let mut best_idx = cands[0];
        let mut best_d2 = target_ok.dist_sq(palette.oklab_palette[best_idx as usize]);
        for &c in &cands[1..] {
            let d2 = target_ok.dist_sq(palette.oklab_palette[c as usize]);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = c;
            }
        }
        (best_idx, best_d2)
    }
}

/// Row-Coherent Perceptual Scanline Predictor Residual Quantizer for 24/32-bit Truecolor PNG.
/// Snaps pixels consistently toward the Paeth predictor on each row so the PNG Paeth filter
/// sees long runs of zero residuals without cross-predictor interference.
pub fn quantize_truecolor_residuals(
    rgba: &[u8],
    width: usize,
    height: usize,
    map: &PsychovisualMap,
    quality: f32,
) -> Vec<u8> {
    let lut = SrgbLut::new();
    let mut out = rgba.to_vec();
    let q_norm = (quality / 100.0).clamp(0.05, 1.0);
    let step = ((1.0 - q_norm) * 12.0 + 2.0).round().clamp(2.0, 10.0) as i32;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let orig = [
                rgba[idx * 4],
                rgba[idx * 4 + 1],
                rgba[idx * 4 + 2],
                rgba[idx * 4 + 3],
            ];
            if orig[3] == 0 {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }

            let orig_ok = OklabAlpha::from_rgba(orig, &lut);
            let tol = map.tolerance[idx] * 1.35;
            let tol_sq = tol * tol;

            let left = if x > 0 {
                let li = idx - 1;
                [out[li * 4], out[li * 4 + 1], out[li * 4 + 2], out[li * 4 + 3]]
            } else {
                [0, 0, 0, 0]
            };
            let up = if y > 0 {
                let ui = idx - width;
                [out[ui * 4], out[ui * 4 + 1], out[ui * 4 + 2], out[ui * 4 + 3]]
            } else {
                [0, 0, 0, 0]
            };
            let up_left = if x > 0 && y > 0 {
                let uli = idx - width - 1;
                [
                    out[uli * 4],
                    out[uli * 4 + 1],
                    out[uli * 4 + 2],
                    out[uli * 4 + 3],
                ]
            } else {
                [0, 0, 0, 0]
            };

            // Consistent Paeth predictor for the entire scanline
            let paeth = [
                paeth_predictor(left[0], up[0], up_left[0]),
                paeth_predictor(left[1], up[1], up_left[1]),
                paeth_predictor(left[2], up[2], up_left[2]),
                paeth_predictor(left[3], up[3], up_left[3]),
            ];

            if (x > 0 || y > 0) && orig_ok.dist_sq(OklabAlpha::from_rgba(paeth, &lut)) <= tol_sq {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&paeth);
                continue;
            }

            // Try per-channel dead-zone + step quantization relative to Paeth predictor
            let mut cand = orig;
            for c in 0..4 {
                let diff = orig[c] as i32 - paeth[c] as i32;
                if diff.abs() <= step / 2 {
                    cand[c] = paeth[c];
                } else {
                    let q_diff = ((diff as f32 / step as f32).round() as i32) * step;
                    cand[c] = (paeth[c] as i32 + q_diff).clamp(0, 255) as u8;
                }
            }
            if orig_ok.dist_sq(OklabAlpha::from_rgba(cand, &lut)) <= tol_sq * 1.40 {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&cand);
            }
        }
    }

    out
}

/// Specialized VP8L (WebP) Horizontal-Run & Color-Cache Perceptual Quantizer:
/// In VP8L (`image-webp`), horizontal runs (`px[x] == px[x-1]`), vertical matches (`px[y] == px[y-1]`),
/// and recurring palette colors in the 2D LZ77 window compress down to a few bits per run.
pub fn quantize_webp_vp8l_residuals(
    rgba: &[u8],
    width: usize,
    height: usize,
    palette: &QuantizedPalette,
    map: &PsychovisualMap,
    quality: f32,
) -> Vec<u8> {
    let lut = SrgbLut::new();
    let nearest_lut = OpaquePaletteLut::build(palette, &lut);
    let mut out = vec![0u8; width * height * 4];
    let q_norm = (quality / 100.0).clamp(0.05, 1.0);
    let run_scale = 1.35 + (1.0 - q_norm) * 1.15;

    let mut err_curr = vec![[0.0f32; 4]; width + 2];
    let mut err_next = vec![[0.0f32; 4]; width + 2];

    for y in 0..height {
        err_next.fill([0.0f32; 4]);
        for x in 0..width {
            let idx = y * width + x;
            let orig = [
                rgba[idx * 4],
                rgba[idx * 4 + 1],
                rgba[idx * 4 + 2],
                rgba[idx * 4 + 3],
            ];
            if orig[3] == 0 {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }

            let orig_ok = OklabAlpha::from_rgba(orig, &lut);
            let tol = map.tolerance[idx] * run_scale;
            let tol_sq = tol * tol;

            // 1. Priority 1: Horizontal LZ77 Run-Length Lock (`left` pixel)
            if x > 0 {
                let li = (idx - 1) * 4;
                let left = [out[li], out[li + 1], out[li + 2], out[li + 3]];
                let left_ok = OklabAlpha::from_rgba(left, &lut);
                if orig_ok.dist_sq(left_ok) <= tol_sq * 1.45 {
                    out[idx * 4..idx * 4 + 4].copy_from_slice(&left);
                    continue;
                }
            }

            // 2. Priority 2: Vertical LZ77 Distance=Width Lock (`up` pixel)
            if y > 0 {
                let ui = (idx - width) * 4;
                let up = [out[ui], out[ui + 1], out[ui + 2], out[ui + 3]];
                let up_ok = OklabAlpha::from_rgba(up, &lut);
                if orig_ok.dist_sq(up_ok) <= tol_sq * 1.25 {
                    out[idx * 4..idx * 4 + 4].copy_from_slice(&up);
                    continue;
                }
            }

            // 3. Priority 3: Snap to Perceptual Palette with gentle dead-zone dithering
            let (raw_idx, raw_d2) = nearest_lut.find_nearest(palette, orig_ok, orig);
            let bleed = if raw_d2 <= tol_sq * 0.65 {
                0.0
            } else {
                map.dither_strength[idx] * 0.55
            };
            let e = err_curr[x + 1];
            let target_ok = OklabAlpha {
                l: (orig_ok.l + (e[0] * bleed).clamp(-0.025, 0.025)).clamp(0.0, 1.0),
                a: orig_ok.a + (e[1] * bleed).clamp(-0.025, 0.025),
                b: orig_ok.b + (e[2] * bleed).clamp(-0.025, 0.025),
                alpha: (orig_ok.alpha + (e[3] * bleed).clamp(-0.025, 0.025)).clamp(0.0, 1.15),
            };
            let (pal_idx, _) = if bleed == 0.0 {
                (raw_idx, raw_d2)
            } else {
                nearest_lut.find_nearest(palette, target_ok, orig)
            };
            let chosen = palette.rgba_palette[pal_idx as usize];
            out[idx * 4..idx * 4 + 4].copy_from_slice(&chosen);

            if bleed > 0.0 {
                let chosen_ok = palette.oklab_palette[pal_idx as usize];
                let res = [
                    (target_ok.l - chosen_ok.l) * 0.55,
                    (target_ok.a - chosen_ok.a) * 0.55,
                    (target_ok.b - chosen_ok.b) * 0.55,
                    (target_ok.alpha - chosen_ok.alpha) * 0.55,
                ];
                for c in 0..4 {
                    err_curr[x + 2][c] += res[c] * 0.50;
                    err_next[x][c] += res[c] * 0.25;
                    err_next[x + 1][c] += res[c] * 0.25;
                }
            }
        }
        std::mem::swap(&mut err_curr, &mut err_next);
    }

    out
}

#[inline]
pub fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a_i = a as i32;
    let b_i = b as i32;
    let c_i = c as i32;
    let p = a_i + b_i - c_i;
    let pa = (p - a_i).abs();
    let pb = (p - b_i).abs();
    let pc = (p - c_i).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}
