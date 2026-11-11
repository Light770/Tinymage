//! Perceptual Image Quality Assessment Engine:
//! Computes Oklab-SSIM (Structural Similarity in Perceptual Lightness + Chroma + Alpha),
//! PSNR (dB), Mean Oklab ΔE, and 95th-Percentile Oklab ΔE.

use crate::perceptual::{OklabAlpha, SrgbLut};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct QualityReport {
    /// Structural Similarity Index [0.0 .. 1.0] computed in perceptual Oklab-Alpha space
    pub ssim: f64,
    /// Peak Signal-to-Noise Ratio in dB (sRGB alpha-premultiplied)
    pub psnr_db: f64,
    /// Mean perceptual color error ΔE in Oklab space
    pub mean_delta_e: f64,
    /// 95th percentile perceptual color error ΔE in Oklab space
    pub p95_delta_e: f64,
}

pub fn evaluate_quality(
    orig_rgba: &[u8],
    comp_rgba: &[u8],
    width: usize,
    height: usize,
) -> QualityReport {
    assert_eq!(orig_rgba.len(), comp_rgba.len());
    let n = width * height;
    if n == 0 {
        return QualityReport {
            ssim: 1.0,
            psnr_db: 99.9,
            mean_delta_e: 0.0,
            p95_delta_e: 0.0,
        };
    }

    let lut = SrgbLut::new();

    // 1. Compute PSNR (alpha-premultiplied sRGB so transparent RGB differences don't skew score)
    // and per-pixel Oklab ΔE
    let mut mse_sum = 0.0f64;
    let mut delta_es = vec![0.0f32; n];
    let mut orig_l = vec![0.0f32; n];
    let mut comp_l = vec![0.0f32; n];
    let mut orig_c = vec![0.0f32; n];
    let mut comp_c = vec![0.0f32; n];

    for i in 0..n {
        let o = [
            orig_rgba[i * 4],
            orig_rgba[i * 4 + 1],
            orig_rgba[i * 4 + 2],
            orig_rgba[i * 4 + 3],
        ];
        let c = [
            comp_rgba[i * 4],
            comp_rgba[i * 4 + 1],
            comp_rgba[i * 4 + 2],
            comp_rgba[i * 4 + 3],
        ];

        let oa = o[3] as f64 / 255.0;
        let ca = c[3] as f64 / 255.0;
        let dr = o[0] as f64 * oa - c[0] as f64 * ca;
        let dg = o[1] as f64 * oa - c[1] as f64 * ca;
        let db = o[2] as f64 * oa - c[2] as f64 * ca;
        let da = (o[3] as f64 - c[3] as f64) * 1.25;
        mse_sum += (dr * dr + dg * dg + db * db + da * da) * 0.25;

        let ok_o = OklabAlpha::from_rgba(o, &lut);
        let ok_c = OklabAlpha::from_rgba(c, &lut);
        let de = ok_o.dist_sq(ok_c).sqrt();
        delta_es[i] = de;

        orig_l[i] = ok_o.l;
        comp_l[i] = ok_c.l;
        orig_c[i] = ok_o.a + ok_o.b;
        comp_c[i] = ok_c.a + ok_c.b;
    }

    let mse = mse_sum / (n as f64);
    let psnr_db = if mse <= 1e-10 {
        99.9
    } else {
        (10.0 * (255.0 * 255.0 / mse).log10()).min(99.9)
    };

    let mean_delta_e = delta_es.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
    delta_es.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = ((n as f64 * 0.95) as usize).min(n - 1);
    let p95_delta_e = delta_es[p95_idx] as f64;

    // 2. Compute Windowed SSIM in Oklab Lightness (80% weight) + Chroma (20% weight)
    let ssim_l = compute_channel_ssim(&orig_l, &comp_l, width, height);
    let ssim_c = compute_channel_ssim(&orig_c, &comp_c, width, height);
    let chroma_penalty = (1.0 - (mean_delta_e * 0.35).min(0.15)).clamp(0.85, 1.0);
    let ssim = ((ssim_l * 0.82 + ssim_c * 0.18) * chroma_penalty).clamp(0.0, 1.0);

    QualityReport {
        ssim,
        psnr_db,
        mean_delta_e,
        p95_delta_e,
    }
}

fn compute_channel_ssim(a: &[f32], b: &[f32], width: usize, height: usize) -> f64 {
    if width < 8 || height < 8 {
        return 1.0;
    }
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    // Evaluate 8x8 windows with stride 4 in parallel across rows
    let row_starts: Vec<usize> = (0..=(height - 8)).step_by(4).collect();
    let (sum_ssim, count) = row_starts
        .par_iter()
        .map(|&vy| {
            let mut local_ssim = 0.0f64;
            let mut local_cnt = 0usize;
            for vx in (0..=(width - 8)).step_by(4) {
                let mut sum_a = 0.0f64;
                let mut sum_b = 0.0f64;
                for dy in 0..8 {
                    let row_off = (vy + dy) * width + vx;
                    for dx in 0..8 {
                        sum_a += a[row_off + dx] as f64;
                        sum_b += b[row_off + dx] as f64;
                    }
                }
                let mu_a = sum_a / 64.0;
                let mu_b = sum_b / 64.0;

                let mut var_a = 0.0f64;
                let mut var_b = 0.0f64;
                let mut cov = 0.0f64;
                for dy in 0..8 {
                    let row_off = (vy + dy) * width + vx;
                    for dx in 0..8 {
                        let da = a[row_off + dx] as f64 - mu_a;
                        let db = b[row_off + dx] as f64 - mu_b;
                        var_a += da * da;
                        var_b += db * db;
                        cov += da * db;
                    }
                }
                var_a /= 63.0;
                var_b /= 63.0;
                cov /= 63.0;

                let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2);
                let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
                local_ssim += num / den;
                local_cnt += 1;
            }
            (local_ssim, local_cnt)
        })
        .reduce(|| (0.0, 0), |x, y| (x.0 + y.0, x.1 + y.1));

    if count == 0 {
        1.0
    } else {
        (sum_ssim / count as f64).clamp(0.0, 1.0)
    }
}

