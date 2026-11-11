use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tinyimage::benchmark::run_full_benchmark;
use tinyimage::heatmap::generate_delta_e_heatmap;
use tinyimage::metrics::evaluate_quality;
use tinyimage::multi_format::{compress_avif_smart, compress_jpeg_smart, compress_webp_smart};
use tinyimage::png_engine::compress_png_smart;

#[derive(Parser, Debug)]
#[command(
    name = "tinyimage",
    version = "0.1.0",
    about = "Smart perceptual lossy & lossless image compressor (PNG, JPEG, WebP, AVIF) designed to beat TinyPNG"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Compress an image file (defaults to preserving the input format: PNG->PNG, JPEG->JPEG, WebP->WebP, AVIF->AVIF)
    Compress {
        /// Path to the input image (PNG, JPEG, WebP, AVIF)
        input: PathBuf,

        /// Path to the output image (defaults to `<input_stem>.tiny.<ext>`)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Perceptual quality target [1..100] (default: 82 — sweet spot for TinyPNG-beating size & visual fidelity)
        #[arg(short, long, default_value_t = 82.0)]
        quality: f32,

        /// Optional target format override (by default, uses the same format as the input file)
        #[arg(short, long)]
        format: Option<TargetFormat>,

        /// Skip Zopfli optimal DEFLATE for instant, interactive compression
        #[arg(long, default_value_t = false)]
        fast: bool,
    },

    /// Batch compress all images in a directory in parallel
    Batch {
        /// Path to the directory containing images
        dir: PathBuf,

        /// Optional output directory (if omitted, creates `<dir>/optimized`)
        #[arg(short, long)]
        out_dir: Option<PathBuf>,

        /// Perceptual quality target [1..100] (default: 82)
        #[arg(short, long, default_value_t = 82.0)]
        quality: f32,

        /// Recursively traverse subdirectories
        #[arg(short, long, default_value_t = false)]
        recursive: bool,

        /// Skip Zopfli for high-speed batch processing
        #[arg(long, default_value_t = false)]
        fast: bool,
    },

    /// Generate an amplified perceptual difference heatmap between original and compressed images
    Diff {
        /// Path to original image
        original: PathBuf,

        /// Path to compressed image
        compressed: PathBuf,

        /// Path to save the difference heatmap PNG (default: `diff_heatmap.png`)
        #[arg(short, long, default_value = "diff_heatmap.png")]
        output: PathBuf,

        /// Amplification multiplier for Delta E visualization (default: 15.0)
        #[arg(short, long, default_value_t = 15.0)]
        amplification: f32,
    },

    /// Run the full multi-format & ablation benchmark suite and generate `benchmark_report.html`
    Benchmark {
        /// Output directory for benchmark artifacts, test images, and HTML/JSON reports
        #[arg(short, long, default_value = "benchmark_out")]
        out_dir: PathBuf,

        /// Perceptual quality target [1..100]
        #[arg(short, long, default_value_t = 82.0)]
        quality: f32,
    },
}

fn collect_image_files(dir: &Path, recursive: bool, list: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && recursive {
                collect_image_files(&path, recursive, list);
            } else if path.is_file() {
                if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                    let ext = ext.to_ascii_lowercase();
                    if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "avif") {
                        list.push(path);
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum TargetFormat {
    Png,
    Jpg,
    Webp,
    Avif,
}

impl TargetFormat {
    fn from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "png" => Ok(TargetFormat::Png),
            "jpg" | "jpeg" => Ok(TargetFormat::Jpg),
            "webp" => Ok(TargetFormat::Webp),
            "avif" => Ok(TargetFormat::Avif),
            other => bail!(
                "Unsupported image extension '.{}'. Supported formats: png, jpg/jpeg, webp, avif",
                other
            ),
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            TargetFormat::Png => "png",
            TargetFormat::Jpg => "jpg",
            TargetFormat::Webp => "webp",
            TargetFormat::Avif => "avif",
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Compress {
            input,
            output,
            quality,
            format,
            fast,
        } => {
            let input_bytes =
                fs::read(&input).with_context(|| format!("Failed to read {:?}", input))?;
            let orig_size = input_bytes.len();
            let input_fmt = TargetFormat::from_path(&input)?;

            let target_fmt = if let Some(f) = format {
                f
            } else if let Some(ref out_p) = output {
                TargetFormat::from_path(out_p).unwrap_or(input_fmt)
            } else {
                input_fmt
            };

            let out_path = output.unwrap_or_else(|| {
                let stem = input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("output");
                let parent = input.parent().unwrap_or_else(|| Path::new("."));
                parent.join(format!("{}.tiny.{}", stem, target_fmt.extension()))
            });

            let t0 = Instant::now();
            let decoded = image::load_from_memory(&input_bytes)
                .with_context(|| format!("Failed to decode image {:?}", input))?;
            let rgba_img = decoded.to_rgba8();
            let width = rgba_img.width() as usize;
            let height = rgba_img.height() as usize;
            let rgba = rgba_img.into_raw();

            let (mut out_bytes, report, mode_desc) = match target_fmt {
                TargetFormat::Png => {
                    let res = compress_png_smart(&rgba, width, height, quality, !fast);
                    (res.png_bytes, res.quality_report, res.mode_description)
                }
                TargetFormat::Jpg => {
                    let res = compress_jpeg_smart(&rgba, width, height, quality);
                    (res.encoded_bytes, res.quality_report, res.mode_description)
                }
                TargetFormat::Webp => {
                    let res = compress_webp_smart(&rgba, width, height, quality);
                    (res.encoded_bytes, res.quality_report, res.mode_description)
                }
                TargetFormat::Avif => {
                    let res = compress_avif_smart(&rgba, width, height, quality);
                    (res.encoded_bytes, res.quality_report, res.mode_description)
                }
            };

            // Zero-inflation safeguard when input and output formats match
            let mut passthrough = false;
            if target_fmt == input_fmt && out_bytes.len() >= orig_size {
                out_bytes = input_bytes;
                passthrough = true;
            }

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&out_path, &out_bytes)
                .with_context(|| format!("Failed to write {:?}", out_path))?;

            let new_size = out_bytes.len();
            let saved_pct = (1.0 - (new_size as f64 / orig_size as f64)) * 100.0;

            println!("TinyImage Compression Complete:");
            println!("  Input       : {} ({}x{}, {:.2} KB)", input.display(), width, height, orig_size as f64 / 1024.0);
            println!("  Output      : {} ({:.2} KB)", out_path.display(), new_size as f64 / 1024.0);
            println!("  Saved       : {:.1}% ({} bytes -> {} bytes)", saved_pct, orig_size, new_size);
            println!(
                "  Pipeline    : {}{}",
                mode_desc,
                if passthrough { " [Zero-Inflation Passthrough]" } else { "" }
            );
            println!(
                "  Quality     : Oklab-SSIM = {:.4} | PSNR = {:.2} dB | Mean ΔE = {:.4} | P95 ΔE = {:.4}",
                report.ssim, report.psnr_db, report.mean_delta_e, report.p95_delta_e
            );
            println!("  Time        : {:.1} ms", elapsed_ms);
        }

        Commands::Batch {
            dir,
            out_dir,
            quality,
            recursive,
            fast,
        } => {
            if !dir.is_dir() {
                bail!("Specified path '{:?}' is not a directory", dir);
            }
            let target_out = out_dir.unwrap_or_else(|| dir.join("optimized"));
            fs::create_dir_all(&target_out)?;

            let mut image_files = Vec::new();
            collect_image_files(&dir, recursive, &mut image_files);

            if image_files.is_empty() {
                println!("No supported images (png, jpg, webp, avif) found in {:?}", dir);
                return Ok(());
            }

            println!("Processing {} images in parallel...", image_files.len());
            let t0 = Instant::now();

            let summary: Vec<(usize, usize)> = image_files
                .par_iter()
                .filter_map(|in_path| {
                    let fmt = TargetFormat::from_path(in_path).ok()?;
                    let in_bytes = fs::read(in_path).ok()?;
                    let orig_len = in_bytes.len();
                    let decoded = image::load_from_memory(&in_bytes).ok()?;
                    let rgba_img = decoded.to_rgba8();
                    let (w, h) = (rgba_img.width() as usize, rgba_img.height() as usize);
                    let rgba = rgba_img.into_raw();

                    let out_bytes = match fmt {
                        TargetFormat::Png => compress_png_smart(&rgba, w, h, quality, !fast).png_bytes,
                        TargetFormat::Jpg => compress_jpeg_smart(&rgba, w, h, quality).encoded_bytes,
                        TargetFormat::Webp => compress_webp_smart(&rgba, w, h, quality).encoded_bytes,
                        TargetFormat::Avif => compress_avif_smart(&rgba, w, h, quality).encoded_bytes,
                    };

                    let final_bytes = if out_bytes.len() < orig_len { out_bytes } else { in_bytes };
                    let out_path = target_out.join(in_path.file_name().unwrap());
                    let _ = fs::write(&out_path, &final_bytes);
                    Some((orig_len, final_bytes.len()))
                })
                .collect();

            let total_orig: usize = summary.iter().map(|s| s.0).sum();
            let total_comp: usize = summary.iter().map(|s| s.1).sum();
            let saved_pct = (1.0 - (total_comp as f64 / total_orig.max(1) as f64)) * 100.0;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!("\nBatch Optimization Finished:");
            println!("  Images Processed : {}", summary.len());
            println!("  Total Input Size : {:.2} MB", total_orig as f64 / 1_048_576.0);
            println!("  Total Output Size: {:.2} MB", total_comp as f64 / 1_048_576.0);
            println!("  Total Saved      : {:.1}%", saved_pct);
            println!("  Time Elapsed     : {:.1} ms", elapsed_ms);
            println!("  Output Directory : {}", target_out.display());
        }

        Commands::Diff {
            original,
            compressed,
            output,
            amplification,
        } => {
            let orig_bytes = fs::read(&original)
                .with_context(|| format!("Failed to read original {:?}", original))?;
            let comp_bytes = fs::read(&compressed)
                .with_context(|| format!("Failed to read compressed {:?}", compressed))?;

            let img_o = image::load_from_memory(&orig_bytes)
                .with_context(|| "Failed to decode original")?
                .to_rgba8();
            let img_c = image::load_from_memory(&comp_bytes)
                .with_context(|| "Failed to decode compressed")?
                .to_rgba8();

            if img_o.dimensions() != img_c.dimensions() {
                bail!("Dimensions must match: {:?} vs {:?}", img_o.dimensions(), img_c.dimensions());
            }

            let (w, h) = (img_o.width() as usize, img_o.height() as usize);
            let raw_o = img_o.into_raw();
            let raw_c = img_c.into_raw();

            let report = evaluate_quality(&raw_o, &raw_c, w, h);
            let heatmap_png = generate_delta_e_heatmap(&raw_o, &raw_c, w, h, amplification);
            fs::write(&output, &heatmap_png)
                .with_context(|| format!("Failed to write heatmap to {:?}", output))?;

            println!("Perceptual Difference Heatmap Generated:");
            println!("  Heatmap Output : {}", output.display());
            println!("  Amplification  : {:.1}x", amplification);
            println!("  Oklab-SSIM     : {:.4}", report.ssim);
            println!("  PSNR           : {:.2} dB", report.psnr_db);
            println!("  Mean ΔE        : {:.4}", report.mean_delta_e);
            println!("  P95 ΔE         : {:.4}", report.p95_delta_e);
        }

        Commands::Benchmark { out_dir, quality } => {
            let results = run_full_benchmark(&out_dir, quality)?;
            println!(
                "\nBenchmark complete! {} test suites evaluated.",
                results.len()
            );
            println!(
                "Interactive HTML Report: {}",
                out_dir.join("benchmark_report.html").display()
            );
            println!(
                "JSON Metrics Report    : {}",
                out_dir.join("benchmark_results.json").display()
            );
        }
    }

    Ok(())
}
