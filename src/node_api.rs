//! Node.js N-API Native Bindings for TinyImage.
//! Exposes high-performance asynchronous and synchronous image compression to Node.js / TypeScript.

use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::fs;
use std::path::Path;

use crate::heatmap::generate_delta_e_heatmap;
use crate::metrics::evaluate_quality;
use crate::multi_format::{compress_avif_smart, compress_jpeg_smart, compress_webp_smart};
use crate::png_engine::compress_png_smart;

#[napi(object)]
#[derive(Default)]
pub struct CompressionOptions {
    /// Quality target [1..100]. Default is 82.0.
    pub quality: Option<f64>,
    /// Target format override: "png", "jpeg"/"jpg", "webp", or "avif".
    /// If omitted, TinyImage auto-detects and preserves the input format.
    pub format: Option<String>,
    /// Skip Zopfli optimal DEFLATE for instant, interactive compression (default: false).
    pub fast: Option<bool>,
}

#[napi(object)]
pub struct CompressionResult {
    /// The compressed image binary buffer.
    pub data: Buffer,
    /// Original input byte size.
    pub original_size: u32,
    /// Compressed output byte size.
    pub compressed_size: u32,
    /// Percentage of file size saved (e.g. 55.4%).
    pub saved_percentage: f64,
    /// Format string ("png", "jpg", "webp", "avif").
    pub format: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Perceptual Oklab-SSIM structural similarity index [0..1].
    pub ssim: f64,
    /// Peak Signal-to-Noise Ratio in dB.
    pub psnr: f64,
    /// Mean perceptual Oklab color delta E.
    pub mean_delta_e: f64,
    /// Name and parameters of the winning compression pipeline.
    pub pipeline: String,
}

#[napi(object)]
pub struct QualityReportResult {
    pub ssim: f64,
    pub psnr: f64,
    pub mean_delta_e: f64,
    pub p95_delta_e: f64,
}

fn detect_format(buf: &[u8], format_hint: Option<&str>) -> Result<&'static str> {
    if let Some(hint) = format_hint {
        let h = hint.to_ascii_lowercase();
        return match h.as_str() {
            "png" => Ok("png"),
            "jpg" | "jpeg" => Ok("jpg"),
            "webp" => Ok("webp"),
            "avif" => Ok("avif"),
            _ => Err(Error::from_reason(format!(
                "Unsupported format '{}'. Supported: png, jpg/jpeg, webp, avif",
                hint
            ))),
        };
    }

    if buf.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
        Ok("png")
    } else if buf.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Ok("jpg")
    } else if buf.len() > 12 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
        Ok("webp")
    } else if buf.len() > 12 && &buf[4..8] == b"ftyp" {
        Ok("avif")
    } else {
        Err(Error::from_reason(
            "Unable to auto-detect image format from buffer headers. Please specify options.format",
        ))
    }
}

fn internal_compress(
    input_slice: &[u8],
    options: Option<CompressionOptions>,
) -> Result<CompressionResult> {
    let opts = options.unwrap_or_default();
    let quality = opts.quality.unwrap_or(82.0) as f32;
    let fast = opts.fast.unwrap_or(false);
    let original_size = input_slice.len() as u32;

    let target_fmt = detect_format(input_slice, opts.format.as_deref())?;

    let decoded = image::load_from_memory(input_slice)
        .map_err(|e| Error::from_reason(format!("Failed to decode image buffer: {}", e)))?;

    let rgba_img = decoded.to_rgba8();
    let width = rgba_img.width() as usize;
    let height = rgba_img.height() as usize;
    let rgba = rgba_img.into_raw();

    let (mut out_bytes, report, pipeline) = match target_fmt {
        "png" => {
            let res = compress_png_smart(&rgba, width, height, quality, !fast);
            (res.png_bytes, res.quality_report, res.mode_description)
        }
        "jpg" => {
            let res = compress_jpeg_smart(&rgba, width, height, quality);
            (res.encoded_bytes, res.quality_report, res.mode_description)
        }
        "webp" => {
            let res = compress_webp_smart(&rgba, width, height, quality);
            (res.encoded_bytes, res.quality_report, res.mode_description)
        }
        "avif" => {
            let res = compress_avif_smart(&rgba, width, height, quality);
            (res.encoded_bytes, res.quality_report, res.mode_description)
        }
        _ => unreachable!(),
    };

    // Zero-inflation safeguard
    let mut passthrough = false;
    if out_bytes.len() >= input_slice.len() && opts.format.is_none() {
        out_bytes = input_slice.to_vec();
        passthrough = true;
    }

    let compressed_size = out_bytes.len() as u32;
    let saved_percentage = if original_size > 0 {
        (1.0 - (compressed_size as f64 / original_size as f64)) * 100.0
    } else {
        0.0
    };

    let pipeline_desc = if passthrough {
        format!("{} [Zero-Inflation Passthrough]", pipeline)
    } else {
        pipeline
    };

    Ok(CompressionResult {
        data: Buffer::from(out_bytes),
        original_size,
        compressed_size,
        saved_percentage,
        format: target_fmt.to_string(),
        width: width as u32,
        height: height as u32,
        ssim: report.ssim,
        psnr: report.psnr_db,
        mean_delta_e: report.mean_delta_e,
        pipeline: pipeline_desc,
    })
}

/// Compress an image buffer synchronously.
/// Returns a Node.js Buffer containing the compressed image.
#[napi]
pub fn compress_sync(buffer: Buffer, options: Option<CompressionOptions>) -> Result<Buffer> {
    let res = internal_compress(buffer.as_ref(), options)?;
    Ok(res.data)
}

/// Compress an image buffer synchronously, returning full metadata and quality metrics.
#[napi]
pub fn compress_detailed_sync(
    buffer: Buffer,
    options: Option<CompressionOptions>,
) -> Result<CompressionResult> {
    internal_compress(buffer.as_ref(), options)
}

/// Compress an image file on disk synchronously.
/// If `output_path` is not provided, defaults to `<stem>.tiny.<ext>`.
#[napi]
pub fn compress_file_sync(
    input_path: String,
    output_path: Option<String>,
    options: Option<CompressionOptions>,
) -> Result<CompressionResult> {
    let bytes = fs::read(&input_path)
        .map_err(|e| Error::from_reason(format!("Cannot read file '{}': {}", input_path, e)))?;

    let res = internal_compress(&bytes, options)?;

    let target_out = output_path.unwrap_or_else(|| {
        let p = Path::new(&input_path);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
        let parent = p.parent().unwrap_or_else(|| Path::new("."));
        parent
            .join(format!("{}.tiny.{}", stem, res.format))
            .to_string_lossy()
            .to_string()
    });

    fs::write(&target_out, res.data.as_ref())
        .map_err(|e| Error::from_reason(format!("Cannot write file '{}': {}", target_out, e)))?;

    Ok(res)
}

/// Evaluates perceptual visual quality (Oklab-SSIM, PSNR, Mean ΔE, P95 ΔE)
/// between two image buffers (original and compressed).
#[napi]
pub fn evaluate_quality_sync(
    original_buffer: Buffer,
    compressed_buffer: Buffer,
) -> Result<QualityReportResult> {
    let img_orig = image::load_from_memory(original_buffer.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to decode original: {}", e)))?
        .to_rgba8();
    let img_comp = image::load_from_memory(compressed_buffer.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to decode compressed: {}", e)))?
        .to_rgba8();

    if img_orig.dimensions() != img_comp.dimensions() {
        return Err(Error::from_reason(format!(
            "Dimension mismatch: original is {:?}, compressed is {:?}",
            img_orig.dimensions(),
            img_comp.dimensions()
        )));
    }

    let (w, h) = (img_orig.width() as usize, img_orig.height() as usize);
    let report = evaluate_quality(&img_orig.into_raw(), &img_comp.into_raw(), w, h);

    Ok(QualityReportResult {
        ssim: report.ssim,
        psnr: report.psnr_db,
        mean_delta_e: report.mean_delta_e,
        p95_delta_e: report.p95_delta_e,
    })
}

/// Generates a perceptual error heatmap image (PNG buffer) between two images.
/// Amplification scales the visual difference (default 15.0).
#[napi]
pub fn generate_heatmap_sync(
    original_buffer: Buffer,
    compressed_buffer: Buffer,
    amplification: Option<f64>,
) -> Result<Buffer> {
    let img_orig = image::load_from_memory(original_buffer.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to decode original: {}", e)))?
        .to_rgba8();
    let img_comp = image::load_from_memory(compressed_buffer.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to decode compressed: {}", e)))?
        .to_rgba8();

    if img_orig.dimensions() != img_comp.dimensions() {
        return Err(Error::from_reason(format!(
            "Dimension mismatch: original is {:?}, compressed is {:?}",
            img_orig.dimensions(),
            img_comp.dimensions()
        )));
    }

    let (w, h) = (img_orig.width() as usize, img_orig.height() as usize);
    let amp = amplification.unwrap_or(15.0) as f32;
    let png = generate_delta_e_heatmap(&img_orig.into_raw(), &img_comp.into_raw(), w, h, amp);

    Ok(Buffer::from(png))
}

