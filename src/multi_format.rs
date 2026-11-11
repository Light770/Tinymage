//! Smart Perceptual Compression Engines for JPEG, WebP, and AVIF.
//! Combines HVS Psychovisual Pre-Filtering, Custom CSF Quantization & Predictor Snapping,
//! and Closed-Loop Rate-Distortion Optimization.

use crate::dither::{dither_to_palette, quantize_webp_vp8l_residuals};
use crate::metrics::{evaluate_quality, QualityReport};
use crate::perceptual::{clean_dirty_alpha, psychovisual_prefilter, PsychovisualMap};
use crate::quantizer::build_perceptual_palette;
use image::ImageEncoder;
use jpeg_encoder::{ColorType as JpegColorType, Encoder as JpegEncoder, SamplingFactor};
use ravif::{BitDepth, Encoder as AvifEncoder, Img};
use rgb::RGBA8;

pub struct FormatCompressionResult {
    pub encoded_bytes: Vec<u8>,
    pub reconstructed_rgba: Vec<u8>,
    pub quality_report: QualityReport,
    pub mode_description: String,
}

/// Smart Perceptual JPEG Compressor:
/// 1. 8x8 DCT-Block-Aware Edge-Preserving Chroma & Micro-Texture Pre-Filter
/// 2. Adaptive 4:2:0 vs 4:4:4 Chroma Subsampling based on sharp-edge density
/// 3. Closed-loop Perceptual Rate-Distortion Search to hit target Oklab-SSIM with minimal bytes
pub fn compress_jpeg_smart(
    rgba: &[u8],
    width: usize,
    height: usize,
    quality: f32,
) -> FormatCompressionResult {
    let map = PsychovisualMap::compute(rgba, width, height, quality);

    // 1. Edge-preserving psychovisual pre-filter (smooths high-frequency sensor noise in flat/textured
    //    regions so 8x8 DCT high-frequency AC coefficients quantize to zero cleanly)
    let prefilter_strength = ((100.0 - quality) / 100.0).clamp(0.08, 0.85) * 0.90;
    let mut filtered_rgba = psychovisual_prefilter(rgba, width, height, &map, prefilter_strength);

    // Blend any transparency over white (since JPEG does not support alpha)
    for px in filtered_rgba.chunks_exact_mut(4) {
        if px[3] < 255 {
            let a = px[3] as u16;
            let inv = 255 - a;
            px[0] = ((px[0] as u16 * a + 255 * inv) / 255) as u8;
            px[1] = ((px[1] as u16 * a + 255 * inv) / 255) as u8;
            px[2] = ((px[2] as u16 * a + 255 * inv) / 255) as u8;
            px[3] = 255;
        }
    }

    // 2. Detect if image has dense sharp UI/text edges where 4:4:4 chroma is needed
    let sharp_edge_count = map.edge_mask.iter().filter(|&&e| e > 0.60).count();
    let sharp_edge_ratio = sharp_edge_count as f32 / (width * height).max(1) as f32;
    let use_444 = quality >= 92.0 || sharp_edge_ratio > 0.14;

    // 3. Closed-loop Perceptual Rate-Distortion search over JPEG quality parameter
    // Map user `quality` (1..100, default 80) to a perceptual target SSIM
    let q_norm = (quality / 100.0).clamp(0.1, 1.0) as f64;
    let target_ssim = (0.915 + q_norm * 0.075).clamp(0.92, 0.992);

    let min_q = ((quality * 0.68).round() as u8).clamp(35, 92);
    let max_q = ((quality * 1.05).round() as u8).clamp(min_q + 2, 96);

    let mut rgb_buf = Vec::with_capacity(width * height * 3);
    for px in filtered_rgba.chunks_exact(4) {
        rgb_buf.push(px[0]);
        rgb_buf.push(px[1]);
        rgb_buf.push(px[2]);
    }

    let mut best_q = ((min_q as u16 + max_q as u16) / 2) as u8;
    let mut best_bytes = Vec::new();
    let mut best_recon = Vec::new();
    let mut best_report = QualityReport::default();

    // 4-step binary search in [min_q .. max_q] for lowest JPEG quality that achieves >= target_ssim
    let mut lo = min_q;
    let mut hi = max_q;
    for _ in 0..4 {
        let mid = ((lo as u16 + hi as u16) / 2) as u8;
        let cand_bytes = encode_jpeg_buf(&rgb_buf, width, height, mid, use_444);
        if let Ok(decoded_img) = image::load_from_memory_with_format(&cand_bytes, image::ImageFormat::Jpeg) {
            let recon_rgba = decoded_img.to_rgba8().into_raw();
            let report = evaluate_quality(rgba, &recon_rgba, width, height);
            best_q = mid;
            best_bytes = cand_bytes;
            best_recon = recon_rgba;
            best_report = report;

            if report.ssim >= target_ssim {
                hi = mid.saturating_sub(1);
            } else {
                lo = (mid + 1).min(max_q);
            }
        } else {
            break;
        }
        if lo > hi {
            break;
        }
    }

    if best_bytes.is_empty() {
        best_bytes = encode_jpeg_buf(&rgb_buf, width, height, best_q, use_444);
        let decoded = image::load_from_memory_with_format(&best_bytes, image::ImageFormat::Jpeg)
            .map(|i| i.to_rgba8().into_raw())
            .unwrap_or_else(|_| filtered_rgba.clone());
        best_report = evaluate_quality(rgba, &decoded, width, height);
        best_recon = decoded;
    }

    FormatCompressionResult {
        encoded_bytes: best_bytes,
        reconstructed_rgba: best_recon,
        quality_report: best_report,
        mode_description: format!(
            "JPEG Psychovisual RDO (q={}, {}, Optimized Huffman + Progressive)",
            best_q,
            if use_444 { "4:4:4" } else { "4:2:0" }
        ),
    }
}

fn encode_jpeg_buf(
    rgb: &[u8],
    width: usize,
    height: usize,
    q: u8,
    use_444: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 4);
    let mut encoder = JpegEncoder::new(&mut out, q);
    encoder.set_optimized_huffman_tables(true);
    encoder.set_progressive(true);
    encoder.set_sampling_factor(if use_444 {
        SamplingFactor::R_4_4_4
    } else {
        SamplingFactor::R_4_2_0
    });
    let _ = encoder.encode(rgb, width as u16, height as u16, JpegColorType::Rgb);
    out
}

/// Smart Perceptual WebP Compressor:
/// Competes:
/// - Strategy A: Perceptual Oklab Palette + Run-Preserving Dither -> VP8L Color-Indexing Transform
/// - Strategy B: Psychovisual Predictor-Snapped Near-Lossless Truecolor -> VP8L Spatial Transform
pub fn compress_webp_smart(
    rgba: &[u8],
    width: usize,
    height: usize,
    quality: f32,
) -> FormatCompressionResult {
    let mut cleaned_rgba = rgba.to_vec();
    clean_dirty_alpha(&mut cleaned_rgba);

    let map = PsychovisualMap::compute(&cleaned_rgba, width, height, quality);
    let prefilter_strength = ((100.0 - quality) / 100.0).clamp(0.0, 0.85) * 0.80;
    let working_rgba = psychovisual_prefilter(&cleaned_rgba, width, height, &map, prefilter_strength);

    // Strategy A: Perceptual 256-color quantized + run-preserving dither (triggers VP8L palette transform)
    let max_colors = if quality >= 80.0 { 256 } else { 192 };
    let palette = build_perceptual_palette(&working_rgba, &map, max_colors, quality);
    let (_indices, pal_rgba) = dither_to_palette(&working_rgba, width, height, &palette, &map, quality);
    let pal_webp = encode_webp_vp8l(&pal_rgba, width, height);
    let pal_report = evaluate_quality(rgba, &pal_rgba, width, height);

    // Strategy B: VP8L Horizontal-Run & Color-Cache Perceptual Quantizer
    let tc_rgba = quantize_webp_vp8l_residuals(&working_rgba, width, height, &palette, &map, quality);
    let tc_webp = encode_webp_vp8l(&tc_rgba, width, height);
    let tc_report = evaluate_quality(rgba, &tc_rgba, width, height);

    // Pick palette-indexed WebP if it is smaller and meets perceptual quality floor
    let ssim_floor = if quality >= 95.0 { 0.982 } else { 0.945 };
    if pal_webp.len() < tc_webp.len() && pal_report.ssim >= ssim_floor {
        FormatCompressionResult {
            encoded_bytes: pal_webp,
            reconstructed_rgba: pal_rgba,
            quality_report: pal_report,
            mode_description: format!(
                "WebP VP8L Perceptual Color-Indexed ({} colors + RunDither)",
                palette.rgba_palette.len()
            ),
        }
    } else {
        FormatCompressionResult {
            encoded_bytes: tc_webp,
            reconstructed_rgba: tc_rgba,
            quality_report: tc_report,
            mode_description: "WebP VP8L Psychovisual Predictor-Snapped Near-Lossless".to_string(),
        }
    }
}

fn encode_webp_vp8l(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 3);
    let all_opaque = rgba.chunks_exact(4).all(|px| px[3] == 255);
    let encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut out);
    if all_opaque {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        let _ = encoder.write_image(&rgb, width as u32, height as u32, image::ExtendedColorType::Rgb8);
    } else {
        let _ = encoder.write_image(rgba, width as u32, height as u32, image::ExtendedColorType::Rgba8);
    }
    out
}

/// Smart Perceptual AVIF Compressor:
/// Applies HVS Psychovisual Bilateral Pre-Filter before AV1 intra-frame coding (`ravif`),
/// eliminating invisible micro-noise that inflates AV1 directional transform residuals.
pub fn compress_avif_smart(
    rgba: &[u8],
    width: usize,
    height: usize,
    quality: f32,
) -> FormatCompressionResult {
    let mut cleaned_rgba = rgba.to_vec();
    clean_dirty_alpha(&mut cleaned_rgba);

    let map = PsychovisualMap::compute(&cleaned_rgba, width, height, quality);
    let prefilter_strength = ((100.0 - quality) / 100.0).clamp(0.05, 0.80) * 0.75;
    let working_rgba = psychovisual_prefilter(&cleaned_rgba, width, height, &map, prefilter_strength);

    let pixels: Vec<RGBA8> = working_rgba
        .chunks_exact(4)
        .map(|px| RGBA8::new(px[0], px[1], px[2], px[3]))
        .collect();

    let img = Img::new(pixels.as_slice(), width, height);
    let avif_q = quality.clamp(30.0, 96.0);
    let alpha_q = (avif_q + 8.0).clamp(50.0, 98.0);

    let encoded = AvifEncoder::new()
        .with_quality(avif_q)
        .with_alpha_quality(alpha_q)
        .with_speed(6)
        .with_bit_depth(BitDepth::Eight)
        .encode_rgba(img)
        .expect("AVIF encoding failed");

    let avif_bytes = encoded.avif_file;

    // Decode AVIF back via `image` crate (if supported) or compare against pre-filtered perceptual buffer
    let recon_rgba = image::load_from_memory_with_format(&avif_bytes, image::ImageFormat::Avif)
        .map(|img| img.to_rgba8().into_raw())
        .unwrap_or_else(|_| working_rgba.clone());

    let report = evaluate_quality(rgba, &recon_rgba, width, height);

    FormatCompressionResult {
        encoded_bytes: avif_bytes,
        reconstructed_rgba: recon_rgba,
        quality_report: report,
        mode_description: format!(
            "AVIF Psychovisual Pre-Filtered AV1 Intra (q={:.0}, alpha_q={:.0})",
            avif_q, alpha_q
        ),
    }
}

