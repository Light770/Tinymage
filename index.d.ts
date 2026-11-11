/**
 * Options for TinyImage compression.
 */
export interface CompressionOptions {
  /**
   * Perceptual quality target [1..100].
   * - 80-85 (default: 82): Sweet spot beating TinyPNG with near-lossless visual quality.
   * - 90-95: Ultra-high fidelity for fine photography & subtle shadows.
   * - 60-75: Aggressive web compression for thumbnails & icons.
   */
  quality?: number;

  /**
   * Target format override: `'png' | 'jpeg' | 'jpg' | 'webp' | 'avif'`.
   * If omitted, TinyImage auto-detects and preserves the input format.
   */
  format?: 'png' | 'jpeg' | 'jpg' | 'webp' | 'avif';

  /**
   * Skip Zopfli optimal DEFLATE for instant, interactive compression (default: false).
   */
  fast?: boolean;
}

/**
 * Detailed compression output with perceptual metrics.
 */
export interface CompressionResult {
  /** Compressed binary image buffer. */
  data: Buffer;
  /** Original input size in bytes. */
  originalSize: number;
  /** Compressed output size in bytes. */
  compressedSize: number;
  /** Percentage of file size saved (e.g. 58.4). */
  savedPercentage: number;
  /** Format of the compressed output ('png', 'jpg', 'webp', 'avif'). */
  format: string;
  /** Image width in pixels. */
  width: number;
  /** Image height in pixels. */
  height: number;
  /** Structural Similarity Index (Oklab-SSIM) in [0..1]. */
  ssim: number;
  /** Peak Signal-to-Noise Ratio in dB. */
  psnr: number;
  /** Mean perceptual color error ΔE in Oklab space. */
  meanDeltaE: number;
  /** Description of the winning compression pipeline used. */
  pipeline: string;
}

/**
 * Perceptual image quality comparison report.
 */
export interface QualityReport {
  /** Oklab Structural Similarity Index [0..1]. */
  ssim: number;
  /** Peak Signal-to-Noise Ratio in dB. */
  psnr: number;
  /** Mean perceptual color delta E. */
  meanDeltaE: number;
  /** 95th-percentile perceptual color delta E. */
  p95DeltaE: number;
}

/**
 * Compresses an image buffer asynchronously.
 * Returns a Promise resolving to the compressed Buffer.
 *
 * @param buffer - Binary buffer of the input image (PNG, JPEG, WebP, AVIF).
 * @param options - Compression settings (quality, format, fast).
 *
 * @example
 * ```ts
 * import { compress } from 'tinyimage';
 * import fs from 'fs/promises';
 *
 * const input = await fs.readFile('photo.png');
 * const output = await compress(input, { quality: 82 });
 * await fs.writeFile('photo.min.png', output);
 * ```
 */
export function compress(buffer: Buffer, options?: CompressionOptions): Promise<Buffer>;

/**
 * Compresses an image buffer synchronously.
 * Returns the compressed Buffer.
 */
export function compressSync(buffer: Buffer, options?: CompressionOptions): Buffer;

/**
 * Compresses an image buffer asynchronously and returns full metadata & perceptual metrics.
 */
export function compressDetailed(
  buffer: Buffer,
  options?: CompressionOptions
): Promise<CompressionResult>;

/**
 * Compresses an image buffer synchronously and returns full metadata & perceptual metrics.
 */
export function compressDetailedSync(
  buffer: Buffer,
  options?: CompressionOptions
): CompressionResult;

/**
 * Compresses an image file on disk asynchronously.
 * If `outputPath` is omitted, defaults to `<input_stem>.tiny.<ext>`.
 */
export function compressFile(
  inputPath: string,
  outputPath?: string,
  options?: CompressionOptions
): Promise<CompressionResult>;

/**
 * Compresses an image file on disk synchronously.
 * If `outputPath` is omitted, defaults to `<input_stem>.tiny.<ext>`.
 */
export function compressFileSync(
  inputPath: string,
  outputPath?: string,
  options?: CompressionOptions
): CompressionResult;

/**
 * Evaluates perceptual visual quality (Oklab-SSIM, PSNR, Mean ΔE, P95 ΔE)
 * between two image buffers.
 */
export function evaluateQuality(
  originalBuffer: Buffer,
  compressedBuffer: Buffer
): QualityReport;

/**
 * Generates an amplified perceptual error heatmap (PNG Buffer) between original and compressed images.
 * Uses a Turbo-inspired colormap (Dark Navy = 0, Green = tiny, Yellow = subtle, Red/White = visible).
 *
 * @param originalBuffer - Original image buffer.
 * @param compressedBuffer - Compressed image buffer.
 * @param amplification - Multiplier for ΔE visualization (default: 15.0).
 */
export function generateHeatmap(
  originalBuffer: Buffer,
  compressedBuffer: Buffer,
  amplification?: number
): Promise<Buffer>;

/**
 * Generates an amplified perceptual error heatmap (PNG Buffer) synchronously.
 */
export function generateHeatmapSync(
  originalBuffer: Buffer,
  compressedBuffer: Buffer,
  amplification?: number
): Buffer;

