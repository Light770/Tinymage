use tinyimage::multi_format::{compress_avif_smart, compress_jpeg_smart, compress_webp_smart};
use tinyimage::perceptual::{OklabAlpha, SrgbLut};
use tinyimage::png_engine::{compress_png_smart, encode_indexed_png, encode_truecolor_png};
use tinyimage::quantizer::sort_palette_for_compression;

#[test]
fn test_oklab_alpha_roundtrip() {
    let lut = SrgbLut::new();
    for r in (0..=255).step_by(17) {
        for g in (0..=255).step_by(17) {
            for b in (0..=255).step_by(17) {
                for a in [0u8, 64, 128, 255] {
                    let orig = [r, g, b, a];
                    let ok = OklabAlpha::from_rgba(orig, &lut);
                    let rec = ok.to_rgba();
                    if a == 0 {
                        assert_eq!(rec, [0, 0, 0, 0]);
                    } else {
                        assert!((orig[0] as i16 - rec[0] as i16).abs() <= 2);
                        assert!((orig[1] as i16 - rec[1] as i16).abs() <= 2);
                        assert!((orig[2] as i16 - rec[2] as i16).abs() <= 2);
                        assert!((orig[3] as i16 - rec[3] as i16).abs() <= 1);
                    }
                }
            }
        }
    }
}

#[test]
fn test_palette_trns_partition_and_subbyte_png_decoding() {
    let lut = SrgbLut::new();
    let mut pal = vec![
        [200, 100, 50, 255],
        [0, 0, 0, 0],
        [50, 150, 220, 128],
        [20, 30, 40, 255],
    ];
    sort_palette_for_compression(&mut pal, &lut);

    // First entry must be alpha=0, second alpha=128, last two alpha=255
    assert_eq!(pal[0][3], 0);
    assert_eq!(pal[1][3], 128);
    assert_eq!(pal[2][3], 255);
    assert_eq!(pal[3][3], 255);

    // Test 2-bit (4-color) sub-byte indexed PNG encoding and standard decoding
    let width = 16;
    let height = 16;
    let mut indices = Vec::with_capacity(width * height);
    for i in 0..(width * height) {
        indices.push((i % 4) as u8);
    }
    let png_bytes = encode_indexed_png(&indices, width, height, &pal, false);
    let decoded = image::load_from_memory(&png_bytes).expect("2-bit indexed PNG should decode");
    let rgba = decoded.to_rgba8().into_raw();
    for i in 0..(width * height) {
        let expected = pal[indices[i] as usize];
        let actual = [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]];
        assert_eq!(actual, expected);
    }
}

#[test]
fn test_all_four_formats_compress_and_preserve_quality() {
    let (w, h) = (96, 96);
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let radial = ((fx - 0.5).powi(2) + (fy - 0.5).powi(2)).sqrt();
            let noise = (((x * 374761393) ^ (y * 668265263)) & 3) as u8;
            rgba[idx] = ((180.0 * (1.0 - radial)).clamp(20.0, 240.0) as u8).saturating_add(noise);
            rgba[idx + 1] = ((90.0 + fx * 120.0).clamp(20.0, 240.0) as u8).saturating_add(noise);
            rgba[idx + 2] = ((140.0 + fy * 95.0).clamp(20.0, 240.0) as u8).saturating_add(noise);
            rgba[idx + 3] = 255;
        }
    }

    let baseline_png = encode_truecolor_png(&rgba, w, h, false);
    let smart_png = compress_png_smart(&rgba, w, h, 82.0, true);
    assert!(smart_png.png_bytes.len() < baseline_png.len());
    assert!(smart_png.quality_report.ssim > 0.96);

    let smart_jpg = compress_jpeg_smart(&rgba, w, h, 82.0);
    assert!(!smart_jpg.encoded_bytes.is_empty());
    assert!(smart_jpg.quality_report.ssim > 0.94);

    let smart_webp = compress_webp_smart(&rgba, w, h, 82.0);
    assert!(!smart_webp.encoded_bytes.is_empty());
    assert!(smart_webp.quality_report.ssim > 0.95);

    let smart_avif = compress_avif_smart(&rgba, w, h, 82.0);
    assert!(!smart_avif.encoded_bytes.is_empty());
    assert!(smart_avif.quality_report.ssim > 0.94);
}

