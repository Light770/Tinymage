//! Perceptual Color Space (Oklab + Premultiplied Alpha) and Human Visual System (HVS)
//! Spatial Contrast Sensitivity & Visual Masking Engine.

use rayon::prelude::*;

/// Cleans "dirty alpha" in transparent regions:
/// When `alpha == 0`, image editors (Photoshop, Figma, Canvas) often leave random RGB residue
/// that destroys DEFLATE/LZ77 runs in truecolor PNG/WebP and wastes palette slots.
/// For pixels with `alpha == 0`, sets `RGB = [0, 0, 0]`. For near-zero noise (`alpha <= 1`),
/// suppresses it to `0` to remove invisible sensor/anti-aliasing debris.
pub fn clean_dirty_alpha(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        if px[3] <= 1 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            px[3] = 0;
        }
    }
}

/// Fast sRGB [0..255] to linear RGB [0.0..1.0] lookup table.
pub struct SrgbLut {
    pub to_linear: [f32; 256],
}

impl SrgbLut {
    pub fn new() -> Self {
        let mut to_linear = [0.0f32; 256];
        for i in 0..256 {
            let s = i as f32 / 255.0;
            to_linear[i] = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        Self { to_linear }
    }
}

#[inline]
pub fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// 4D Premultiplied Oklab + Alpha vector for perceptually uniform quantization & distance.
/// Coordinates are scaled so Euclidean distance squared corresponds directly to perceptual ΔE².
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OklabAlpha {
    /// Premultiplied perceptual lightness: L * alpha
    pub l: f32,
    /// Premultiplied perceptual red-green chroma: a * alpha * CHROMA_WEIGHT
    pub a: f32,
    /// Premultiplied perceptual blue-yellow chroma: b * alpha * CHROMA_WEIGHT
    pub b: f32,
    /// Weighted alpha: alpha * ALPHA_WEIGHT
    pub alpha: f32,
}

const CHROMA_WEIGHT: f32 = 1.20;
const ALPHA_WEIGHT: f32 = 1.15;

impl OklabAlpha {
    #[inline]
    pub fn from_rgba(rgba: [u8; 4], lut: &SrgbLut) -> Self {
        let alpha_norm = rgba[3] as f32 / 255.0;
        if rgba[3] == 0 {
            return Self {
                l: 0.0,
                a: 0.0,
                b: 0.0,
                alpha: 0.0,
            };
        }
        let r = lut.to_linear[rgba[0] as usize];
        let g = lut.to_linear[rgba[1] as usize];
        let b = lut.to_linear[rgba[2] as usize];

        // Oklab forward M1 matrix
        let l_lms = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
        let m_lms = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
        let s_lms = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();

        // Oklab forward M2 matrix
        let ok_l = 0.2104542553 * l_lms + 0.7936177850 * m_lms - 0.0040720468 * s_lms;
        let ok_a = 1.9779984951 * l_lms - 2.4285922050 * m_lms + 0.4505937099 * s_lms;
        let ok_b = 0.0259040371 * l_lms + 0.7827717662 * m_lms - 0.8086757660 * s_lms;

        Self {
            l: ok_l * alpha_norm,
            a: ok_a * alpha_norm * CHROMA_WEIGHT,
            b: ok_b * alpha_norm * CHROMA_WEIGHT,
            alpha: alpha_norm * ALPHA_WEIGHT,
        }
    }

    #[inline]
    pub fn to_rgba(self) -> [u8; 4] {
        let alpha_norm = (self.alpha / ALPHA_WEIGHT).clamp(0.0, 1.0);
        let alpha_u8 = (alpha_norm * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        if alpha_u8 == 0 || alpha_norm < 1e-4 {
            return [0, 0, 0, 0];
        }

        let inv_a = 1.0 / alpha_norm;
        let ok_l = (self.l * inv_a).clamp(0.0, 1.0);
        let ok_a = self.a * inv_a / CHROMA_WEIGHT;
        let ok_b = self.b * inv_a / CHROMA_WEIGHT;

        let l_ = ok_l + 0.3963377774 * ok_a + 0.2158037573 * ok_b;
        let m_ = ok_l - 0.1055613458 * ok_a - 0.0638541728 * ok_b;
        let s_ = ok_l - 0.0894841775 * ok_a - 1.2914855480 * ok_b;

        let l = l_ * l_ * l_;
        let m = m_ * m_ * m_;
        let s = s_ * s_ * s_;

        let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
        let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
        let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

        [
            linear_to_srgb_u8(r),
            linear_to_srgb_u8(g),
            linear_to_srgb_u8(b),
            alpha_u8,
        ]
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        let dalpha = self.alpha - other.alpha;
        // HyAB-inspired hybrid metric: extra sensitivity to lightness & alpha shifts
        dl * dl * 1.15 + da * da + db * db + dalpha * dalpha
    }

    #[inline]
    pub fn coords(self) -> [f32; 4] {
        [self.l, self.a, self.b, self.alpha]
    }

    #[inline]
    pub fn from_coords(c: [f32; 4]) -> Self {
        Self {
            l: c[0],
            a: c[1],
            b: c[2],
            alpha: c[3],
        }
    }
}

/// Per-pixel Human Visual System (HVS) spatial masking map.
pub struct PsychovisualMap {
    pub width: usize,
    pub height: usize,
    /// Quantizer importance weight [0.25 .. 4.0]. High in smooth gradients to prevent banding.
    pub importance: Vec<f32>,
    /// Local perceptual error tolerance (in Oklab ΔE units) for run-lock & residual quantization.
    pub tolerance: Vec<f32>,
    /// Adaptive dithering strength [0.0 .. 1.0]. Zero in flat regions, high in smooth gradients,
    /// damped in noisy textures to preserve DEFLATE LZ77 runs.
    pub dither_strength: Vec<f32>,
    /// Edge sharpness indicator [0.0 .. 1.0] to protect crisp edges from chroma bleeding.
    pub edge_mask: Vec<f32>,
}

impl PsychovisualMap {
    /// Builds the spatial psychovisual masking map from an RGBA image.
    pub fn compute(rgba: &[u8], width: usize, height: usize, base_quality: f32) -> Self {
        let n = width * height;
        let lut = SrgbLut::new();

        // Extract perceptual lightness L and alpha for fast spatial analysis
        let mut luma = vec![0.0f32; n];
        let mut alpha = vec![0.0f32; n];
        for i in 0..n {
            let px = [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]];
            let ok = OklabAlpha::from_rgba(px, &lut);
            luma[i] = ok.l;
            alpha[i] = px[3] as f32 / 255.0;
        }

        // Quality factor [0.0 .. 1.0] controls base tolerance
        let q_norm = (base_quality / 100.0).clamp(0.05, 1.0);
        // At q=80, base_tol is ~0.0085 in Oklab (~2.2 sRGB steps); at q=95, ~0.003
        let base_tol = (1.0 - q_norm).powf(1.35) * 0.032 + 0.0018;

        let mut importance = vec![1.0f32; n];
        let mut tolerance = vec![base_tol; n];
        let mut dither_strength = vec![0.65f32; n];
        let mut edge_mask = vec![0.0f32; n];

        if width < 3 || height < 3 {
            return Self {
                width,
                height,
                importance,
                tolerance,
                dither_strength,
                edge_mask,
            };
        }

        // Parallel per-row spatial analysis using 3x3 & 5x5 neighborhood statistics
        importance
            .par_chunks_mut(width)
            .zip(tolerance.par_chunks_mut(width))
            .zip(dither_strength.par_chunks_mut(width))
            .zip(edge_mask.par_chunks_mut(width))
            .enumerate()
            .for_each(|(y, (((imp_row, tol_row), dith_row), edge_row))| {
                let ym1 = y.saturating_sub(1);
                let yp1 = (y + 1).min(height - 1);
                let ym2 = y.saturating_sub(2);
                let yp2 = (y + 2).min(height - 1);

                for x in 0..width {
                    let xm1 = x.saturating_sub(1);
                    let xp1 = (x + 1).min(width - 1);
                    let xm2 = x.saturating_sub(2);
                    let xp2 = (x + 2).min(width - 1);

                    let c = luma[y * width + x];
                    let a_c = alpha[y * width + x];

                    // Completely transparent pixels need minimal weight
                    if a_c < 0.004 {
                        imp_row[x] = 0.1;
                        tol_row[x] = base_tol * 2.0;
                        dith_row[x] = 0.0;
                        edge_row[x] = 0.0;
                        continue;
                    }

                    // 3x3 Sobel gradient magnitude (directional edge energy)
                    let tl = luma[ym1 * width + xm1];
                    let tc = luma[ym1 * width + x];
                    let tr = luma[ym1 * width + xp1];
                    let ml = luma[y * width + xm1];
                    let mr = luma[y * width + xp1];
                    let bl = luma[yp1 * width + xm1];
                    let bc = luma[yp1 * width + x];
                    let br = luma[yp1 * width + xp1];

                    let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                    let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                    let grad_mag = (gx * gx + gy * gy).sqrt() * 0.25;

                    // 3x3 Laplacian magnitude (high-frequency oscillation / noise / crisp step)
                    let lap = (tc + ml + mr + bc - 4.0 * c).abs();

                    // Wider 5x5 gradient span to detect smooth ramps/gradients
                    let wide_dx = (luma[y * width + xp2] - luma[y * width + xm2]).abs();
                    let wide_dy = (luma[yp2 * width + x] - luma[ym2 * width + x]).abs();
                    let wide_slope = (wide_dx * wide_dx + wide_dy * wide_dy).sqrt() * 0.25;

                    // Local 3x3 mean Absolute Deviation (local activity/variance)
                    let mean_3x3 = (tl + tc + tr + ml + c + mr + bl + bc + br) / 9.0;
                    let mad = ((tl - mean_3x3).abs()
                        + (tc - mean_3x3).abs()
                        + (tr - mean_3x3).abs()
                        + (ml - mean_3x3).abs()
                        + (c - mean_3x3).abs()
                        + (mr - mean_3x3).abs()
                        + (bl - mean_3x3).abs()
                        + (bc - mean_3x3).abs()
                        + (br - mean_3x3).abs())
                        / 9.0;

                    // Alpha gradient check (semi-transparent silhouette edges are visually critical)
                    let alpha_grad = (alpha[y * width + xp1] - alpha[y * width + xm1]).abs()
                        + (alpha[yp1 * width + x] - alpha[ym1 * width + x]).abs();

                    // Classify pixel into 4 perceptual regimes:
                    // 1. Completely flat region (mad < 0.0008 and wide_slope < 0.002)
                    // 2. Smooth gradient (wide_slope in [0.0015 .. 0.06] and low laplacian roughness)
                    // 3. Sharp structural edge (high grad_mag coherent with wide_slope, or alpha edge)
                    // 4. High-frequency chaotic texture (high laplacian / mad relative to coherent slope)

                    let texture_energy = (lap * 1.5 + mad).max(0.0)
                        * (1.0 - (wide_slope / (mad * 4.0 + 1e-4)).clamp(0.0, 0.85));

                    let is_flat = mad < 0.0008 && wide_slope < 0.002 && alpha_grad < 0.005;
                    let is_smooth_gradient =
                        !is_flat && wide_slope > 0.0012 && wide_slope < 0.08 && lap < 0.015;

                    let edge_score = ((grad_mag * 8.0) + alpha_grad * 2.0).clamp(0.0, 1.0);
                    edge_row[x] = edge_score;

                    if is_flat {
                        // Flat solid region: high importance so solid brand/UI colors are exact,
                        // ZERO dithering so solid fills never get speckle noise and compress to tiny runs!
                        imp_row[x] = 2.4;
                        tol_row[x] = base_tol * 0.70;
                        dith_row[x] = 0.0;
                    } else if is_smooth_gradient {
                        // Smooth gradient: Human eye is maximally sensitive to Mach banding here!
                        // Boost quantizer importance up to 3.8x and enable smooth serpentine dithering.
                        let grad_boost = (1.0 - (lap / 0.015).min(1.0)) * 2.2;
                        imp_row[x] = 1.6 + grad_boost + alpha_grad * 1.5;
                        tol_row[x] = base_tol * 0.65;
                        dith_row[x] = 0.85;
                    } else if texture_energy > 0.035 {
                        // High-frequency textured region (foliage, hair, noise):
                        // Visual masking hides quantization errors; damp dithering to boost LZ77 runs!
                        let mask_factor = (texture_energy * 12.0).clamp(0.0, 2.2);
                        imp_row[x] = (0.85 / (1.0 + mask_factor * 0.6)).max(0.30);
                        tol_row[x] = base_tol * (1.0 + mask_factor * 0.95);
                        dith_row[x] = (0.45 / (1.0 + mask_factor)).clamp(0.12, 0.45);
                    } else {
                        // Moderate detail or sharp edge
                        imp_row[x] = 1.25 + edge_score * 0.8 + alpha_grad * 1.5;
                        tol_row[x] = base_tol * (0.85 + 0.25 * (1.0 - edge_score));
                        dith_row[x] = 0.55 * (1.0 - edge_score * 0.5);
                    }
                }
            });

        Self {
            width,
            height,
            importance,
            tolerance,
            dither_strength,
            edge_mask,
        }
    }
}

/// Edge-preserving psychovisual bilateral pre-filter.
/// Gently smooths imperceptible micro-noise in flat/gradient/textured regions while preserving
/// sharp edges 100%, improving both palette compactness and DCT/wavelet/LZ77 compressibility.
pub fn psychovisual_prefilter(
    rgba: &[u8],
    width: usize,
    height: usize,
    map: &PsychovisualMap,
    strength: f32,
) -> Vec<u8> {
    if strength <= 0.01 || width < 3 || height < 3 {
        return rgba.to_vec();
    }

    let lut = SrgbLut::new();
    let n = width * height;
    let oklab_px: Vec<OklabAlpha> = (0..n)
        .map(|i| {
            OklabAlpha::from_rgba(
                [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]],
                &lut,
            )
        })
        .collect();

    let mut out = vec![0u8; n * 4];

    out.par_chunks_mut(width * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(height - 1);

            for x in 0..width {
                let idx = y * width + x;
                let center_rgba = [
                    rgba[idx * 4],
                    rgba[idx * 4 + 1],
                    rgba[idx * 4 + 2],
                    rgba[idx * 4 + 3],
                ];

                // Never blur sharp edges or fully transparent pixels
                if center_rgba[3] == 0 || map.edge_mask[idx] > 0.45 {
                    out_row[x * 4..x * 4 + 4].copy_from_slice(&center_rgba);
                    continue;
                }

                let center = oklab_px[idx];
                let tol = map.tolerance[idx] * strength;
                let sigma_sq = (tol * tol * 1.8).max(1e-6);

                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(width - 1);

                let mut sum_l = center.l * 2.0;
                let mut sum_a = center.a * 2.0;
                let mut sum_b = center.b * 2.0;
                let mut sum_alpha = center.alpha * 2.0;
                let mut w_total = 2.0f32;

                for ny in [ym1, y, yp1] {
                    for nx in [xm1, x, xp1] {
                        if nx == x && ny == y {
                            continue;
                        }
                        let n_idx = ny * width + nx;
                        let nb = oklab_px[n_idx];
                        let d2 = center.dist_sq(nb);
                        if d2 < sigma_sq * 3.0 {
                            let spatial_w = if nx == x || ny == y { 0.75 } else { 0.5 };
                            // Fast rational approximation to exp(-d2 / sigma_sq)
                            let ratio = d2 / sigma_sq;
                            let range_w = 1.0 / (1.0 + ratio + 0.48 * ratio * ratio);
                            let w = spatial_w * range_w;
                            sum_l += nb.l * w;
                            sum_a += nb.a * w;
                            sum_b += nb.b * w;
                            sum_alpha += nb.alpha * w;
                            w_total += w;
                        }
                    }
                }

                let filtered = OklabAlpha {
                    l: sum_l / w_total,
                    a: sum_a / w_total,
                    b: sum_b / w_total,
                    alpha: sum_alpha / w_total,
                };
                let res_rgba = filtered.to_rgba();
                out_row[x * 4..x * 4 + 4].copy_from_slice(&res_rgba);
            }
        });

    out
}

