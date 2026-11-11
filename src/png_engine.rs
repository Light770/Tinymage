//! Custom Low-Level PNG Encoder with Sub-Byte Palette Packing (1/2/4/8-bit),
//! Truncated tRNS Alpha Chunk, Multi-Strategy Scanline Filter Optimizer,
//! Perceptual Palette + Truecolor Residual Competition, and Zopfli Optimal DEFLATE.

use crate::dither::{dither_to_palette, paeth_predictor, quantize_truecolor_residuals};
use crate::metrics::{evaluate_quality, QualityReport};
use crate::perceptual::{clean_dirty_alpha, psychovisual_prefilter, PsychovisualMap};
use crate::quantizer::build_perceptual_palette;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;
use std::num::NonZeroU64;

pub struct PngCompressionResult {
    pub png_bytes: Vec<u8>,
    pub reconstructed_rgba: Vec<u8>,
    pub quality_report: QualityReport,
    pub mode_description: String,
    pub palette_size: Option<usize>,
}

/// Compresses an RGBA image into an optimized PNG byte stream using our full perceptual pipeline.
pub fn compress_png_smart(
    rgba: &[u8],
    width: usize,
    height: usize,
    quality: f32,
    use_zopfli: bool,
) -> PngCompressionResult {
    // 0. Clean "dirty alpha" residue
    let mut cleaned_rgba = rgba.to_vec();
    clean_dirty_alpha(&mut cleaned_rgba);

    // 1. Compute HVS Spatial Psychovisual Masking Map
    let map = PsychovisualMap::compute(&cleaned_rgba, width, height, quality);

    // 2. Gentle edge-preserving psychovisual bilateral pre-filter to remove invisible micro-noise
    let prefilter_strength = ((100.0 - quality) / 100.0).clamp(0.0, 0.85) * 0.75;
    let working_rgba = psychovisual_prefilter(&cleaned_rgba, width, height, &map, prefilter_strength);

    // 3. Determine target max palette size based on quality [1..100]
    let max_colors = if quality >= 80.0 {
        256
    } else if quality >= 60.0 {
        ((quality - 60.0) / 20.0 * 128.0 + 128.0).round() as usize
    } else {
        ((quality / 60.0) * 112.0 + 16.0).round().clamp(8.0, 128.0) as usize
    };

    // 4. Build Perceptual Palette in 4D Premultiplied Oklab-Alpha Space
    let palette = build_perceptual_palette(&working_rgba, &map, max_colors, quality);

    // 5. Entropy-Aware, Run-Preserving Serpentine Error Diffusion Dithering
    let (indices, pal_reconstructed) =
        dither_to_palette(&working_rgba, width, height, &palette, &map, quality);
    let pal_quality = evaluate_quality(rgba, &pal_reconstructed, width, height);

    // 6. Check if Indexed PNG meets our high perceptual quality bar (or if quality <= 92 where
    //    256-color perceptual quantization is always desired, just like TinyPNG).
    //    If quality > 92 and SSIM is below threshold on a complex continuous-tone photo,
    //    also evaluate Smart Lossy Truecolor Residual Quantization!
    let ssim_floor = if quality >= 96.0 {
        0.985
    } else if quality >= 93.0 {
        0.972
    } else {
        0.0 // Always prefer 8-bit indexed mode for TinyPNG-class compression ratios
    };

    let pal_bytes = encode_indexed_png(
        &indices,
        width,
        height,
        &palette.rgba_palette,
        use_zopfli,
    );

    // Check if Truecolor Residual-Quantized PNG is either required by ultra-high quality floor
    // OR smaller than Indexed PNG (e.g., on mathematical linear ramps where Paeth residuals are 0
    // and smaller than the 768-byte PLTE table!).
    if pal_quality.ssim >= ssim_floor && width * height > 32_768 {
        let bit_depth = palette_bit_depth(palette.rgba_palette.len());
        return PngCompressionResult {
            png_bytes: pal_bytes,
            reconstructed_rgba: pal_reconstructed,
            quality_report: pal_quality,
            mode_description: format!(
                "Indexed {}-bit ({} colors, TSP+tRNS+RunDither)",
                bit_depth,
                palette.rgba_palette.len()
            ),
            palette_size: Some(palette.rgba_palette.len()),
        };
    }

    let tc_rgba = quantize_truecolor_residuals(rgba, width, height, &map, quality);
    let tc_quality = evaluate_quality(rgba, &tc_rgba, width, height);
    let tc_bytes = encode_truecolor_png(&tc_rgba, width, height, use_zopfli);

    // Choose Indexed if it is smaller and meets quality floor, otherwise Truecolor Residual-Quantized
    if pal_bytes.len() <= tc_bytes.len() && pal_quality.ssim >= ssim_floor.max(0.955) {
        let bit_depth = palette_bit_depth(palette.rgba_palette.len());
        PngCompressionResult {
            png_bytes: pal_bytes,
            reconstructed_rgba: pal_reconstructed,
            quality_report: pal_quality,
            mode_description: format!(
                "Indexed {}-bit ({} colors, TSP+tRNS+RunDither)",
                bit_depth,
                palette.rgba_palette.len()
            ),
            palette_size: Some(palette.rgba_palette.len()),
        }
    } else {
        PngCompressionResult {
            png_bytes: tc_bytes,
            reconstructed_rgba: tc_rgba,
            quality_report: tc_quality,
            mode_description: "Truecolor Residual-Quantized + Adaptive Filter + Zopfli".to_string(),
            palette_size: None,
        }
    }
}

#[inline]
fn palette_bit_depth(num_colors: usize) -> u8 {
    if num_colors <= 2 {
        1
    } else if num_colors <= 4 {
        2
    } else if num_colors <= 16 {
        4
    } else {
        8
    }
}

/// Encodes an indexed-color PNG (`color_type = 3`) with automatic sub-byte bit-depth packing
/// (`1, 2, 4, 8` bits), truncated `tRNS`, multi-strategy filter competition, and Zopfli DEFLATE.
pub fn encode_indexed_png(
    indices: &[u8],
    width: usize,
    height: usize,
    palette: &[[u8; 4]],
    use_zopfli: bool,
) -> Vec<u8> {
    let bit_depth = palette_bit_depth(palette.len());

    // Pack scanlines according to bit_depth
    let row_bytes = match bit_depth {
        1 => (width + 7) / 8,
        2 => (width + 3) / 4,
        4 => (width + 1) / 2,
        _ => width,
    };

    let mut raw_rows = vec![0u8; row_bytes * height];
    if bit_depth == 8 {
        raw_rows.copy_from_slice(indices);
    } else {
        for y in 0..height {
            let src_row = &indices[y * width..(y + 1) * width];
            let dst_row = &mut raw_rows[y * row_bytes..(y + 1) * row_bytes];
            match bit_depth {
                1 => {
                    for (x, &idx) in src_row.iter().enumerate() {
                        dst_row[x >> 3] |= (idx & 1) << (7 - (x & 7));
                    }
                }
                2 => {
                    for (x, &idx) in src_row.iter().enumerate() {
                        dst_row[x >> 2] |= (idx & 3) << (6 - ((x & 3) << 1));
                    }
                }
                4 => {
                    for (x, &idx) in src_row.iter().enumerate() {
                        dst_row[x >> 1] |= (idx & 0x0F) << (4 - ((x & 1) << 2));
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    // Strategy A: Filter 0 (None) on every scanline (preserves exact index runs & byte alignment)
    let mut stream_none = Vec::with_capacity((row_bytes + 1) * height);
    for y in 0..height {
        stream_none.push(0u8); // Filter 0: None
        stream_none.extend_from_slice(&raw_rows[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Strategy B: Adaptive Row Filter (competing None, Sub, Up per row based on zero-run & entropy score)
    // Because our palette is TSP-ordered in Oklab space, smooth gradients have Δindex = ±1!
    let stream_adaptive = build_adaptive_filtered_stream(&raw_rows, row_bytes, height, 1);

    // Quick zlib level-9 test to see whether None or Adaptive filter wins on this indexed image
    let z_none = compress_zlib_fast(&stream_none);
    let z_adap = compress_zlib_fast(&stream_adaptive);
    let best_raw_stream = if z_adap.len() < z_none.len() {
        &stream_adaptive
    } else {
        &stream_none
    };
    let best_fast_zlib = if z_adap.len() < z_none.len() {
        z_adap
    } else {
        z_none
    };

    // Compress winning stream with Zopfli (if enabled and image size is reasonable for interactive speed)
    let idat_payload = if use_zopfli && best_raw_stream.len() <= 2_500_000 {
        let zop = compress_zopfli(best_raw_stream, if best_raw_stream.len() > 600_000 { 8 } else { 15 });
        if zop.len() < best_fast_zlib.len() {
            zop
        } else {
            best_fast_zlib
        }
    } else {
        best_fast_zlib
    };

    // Assemble minimal spec-compliant PNG file
    let mut png = Vec::with_capacity(idat_payload.len() + 1024);
    // PNG 8-byte signature
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR chunk (13 bytes): width, height, bit_depth, color_type=3 (Indexed), compression=0, filter=0, interlace=0
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = 3; // Indexed-color
    write_png_chunk(&mut png, b"IHDR", &ihdr);

    // PLTE chunk (3 bytes per palette entry)
    let mut plte = Vec::with_capacity(palette.len() * 3);
    for &[r, g, b, _] in palette {
        plte.push(r);
        plte.push(g);
        plte.push(b);
    }
    write_png_chunk(&mut png, b"PLTE", &plte);

    // tRNS chunk (truncated right after the last entry with alpha < 255!)
    if let Some(last_non_opaque) = palette.iter().rposition(|c| c[3] < 255) {
        let trns: Vec<u8> = palette[..=last_non_opaque].iter().map(|c| c[3]).collect();
        write_png_chunk(&mut png, b"tRNS", &trns);
    }

    // IDAT chunk
    write_png_chunk(&mut png, b"IDAT", &idat_payload);

    // IEND chunk
    write_png_chunk(&mut png, b"IEND", &[]);

    png
}

/// Encodes a 24-bit RGB (`color_type = 2`) or 32-bit RGBA (`color_type = 6`) PNG
/// with multi-heuristic adaptive scanline filtering and Zopfli optimal DEFLATE.
pub fn encode_truecolor_png(
    rgba: &[u8],
    width: usize,
    height: usize,
    use_zopfli: bool,
) -> Vec<u8> {
    let all_opaque = rgba.chunks_exact(4).all(|px| px[3] == 255);
    let (color_type, bpp, raw_rows) = if all_opaque {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        (2u8, 3usize, rgb)
    } else {
        (6u8, 4usize, rgba.to_vec())
    };

    let row_bytes = width * bpp;
    let filtered_stream = build_adaptive_filtered_stream(&raw_rows, row_bytes, height, bpp);
    let fast_zlib = compress_zlib_fast(&filtered_stream);

    let idat_payload = if use_zopfli && filtered_stream.len() <= 2_500_000 {
        let zop = compress_zopfli(&filtered_stream, if filtered_stream.len() > 600_000 { 6 } else { 12 });
        if zop.len() < fast_zlib.len() {
            zop
        } else {
            fast_zlib
        }
    } else {
        fast_zlib
    };

    let mut png = Vec::with_capacity(idat_payload.len() + 128);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &idat_payload);
    write_png_chunk(&mut png, b"IEND", &[]);

    png
}

/// Evaluates all 5 PNG scanline filters (None, Sub, Up, Average, Paeth) per row
/// using a combined Zero-Run + Local Byte-Entropy + Signed-Magnitude cost function.
fn build_adaptive_filtered_stream(
    raw_rows: &[u8],
    row_bytes: usize,
    height: usize,
    bpp: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity((row_bytes + 1) * height);
    let mut cand_bufs = vec![vec![0u8; row_bytes]; 5];

    let max_filter = if bpp == 1 { 2 } else { 4 }; // For indexed (bpp=1), None/Sub/Up are strongest

    for y in 0..height {
        let row = &raw_rows[y * row_bytes..(y + 1) * row_bytes];
        let prev_row = if y > 0 {
            Some(&raw_rows[(y - 1) * row_bytes..y * row_bytes])
        } else {
            None
        };

        let mut best_f = 0usize;
        let mut best_cost = f64::MAX;

        for f in 0..=max_filter {
            if (f == 2 || f == 3 || f == 4) && prev_row.is_none() {
                continue;
            }
            let buf = &mut cand_bufs[f];
            apply_row_filter(f as u8, row, prev_row, bpp, buf);
            let cost = estimate_row_deflate_cost(buf);
            if cost < best_cost {
                best_cost = cost;
                best_f = f;
            }
        }

        out.push(best_f as u8);
        out.extend_from_slice(&cand_bufs[best_f]);
    }

    out
}

fn apply_row_filter(
    filter_type: u8,
    row: &[u8],
    prev_row: Option<&[u8]>,
    bpp: usize,
    out: &mut [u8],
) {
    let len = row.len();
    match filter_type {
        0 => out.copy_from_slice(row),
        1 => {
            for i in 0..len {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                out[i] = row[i].wrapping_sub(left);
            }
        }
        2 => {
            if let Some(prev) = prev_row {
                for i in 0..len {
                    out[i] = row[i].wrapping_sub(prev[i]);
                }
            } else {
                out.copy_from_slice(row);
            }
        }
        3 => {
            for i in 0..len {
                let left = if i >= bpp { row[i - bpp] as u16 } else { 0 };
                let up = prev_row.map_or(0, |p| p[i] as u16);
                let avg = ((left + up) >> 1) as u8;
                out[i] = row[i].wrapping_sub(avg);
            }
        }
        4 => {
            for i in 0..len {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                let up = prev_row.map_or(0, |p| p[i]);
                let up_left = if i >= bpp {
                    prev_row.map_or(0, |p| p[i - bpp])
                } else {
                    0
                };
                let p = paeth_predictor(left, up, up_left);
                out[i] = row[i].wrapping_sub(p);
            }
        }
        _ => unreachable!(),
    }
}

/// Estimates the DEFLATE compressibility cost of a filtered scanline:
/// Rewards long runs of identical bytes (especially 0s) and low small-magnitude dispersion.
#[inline]
fn estimate_row_deflate_cost(buf: &[u8]) -> f64 {
    let mut cost = 0.0f64;
    let mut run_len = 0usize;
    let mut prev = 255u8;

    for (i, &b) in buf.iter().enumerate() {
        if i > 0 && b == prev {
            run_len += 1;
            // Runs >= 3 trigger LZ77 distance-length matches in DEFLATE!
            if run_len >= 3 {
                cost += 0.08;
            } else {
                cost += 0.45;
            }
        } else {
            run_len = 1;
            prev = b;
            let signed_mag = (b as i8).unsigned_abs() as f64;
            if b == 0 {
                cost += 0.25;
            } else {
                cost += 1.0 + signed_mag.ln_1p() * 0.65;
            }
        }
    }
    cost
}

fn compress_zlib_fast(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::with_capacity(data.len() / 2), Compression::best());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn compress_zopfli(data: &[u8], iterations: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let options = zopfli::Options {
        iteration_count: NonZeroU64::new(iterations.clamp(1, 5)).unwrap(),
        maximum_block_splits: 6,
        ..Default::default()
    };
    let _ = zopfli::compress(options, zopfli::Format::Zlib, data, &mut out);
    out
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(data);
    let crc = hasher.finalize();
    out.extend_from_slice(&crc.to_be_bytes());
}

