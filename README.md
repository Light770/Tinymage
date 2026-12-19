# TinyMage

> **Smart Perceptual Image Compression Engine (PNG, JPEG, WebP, AVIF) designed to beat TinyPNG in both compression ratio and visual fidelity.**

[![Language: Rust](https://img.shields.io/badge/language-Rust-orange.svg)](https://www.rust-lang.org/)
[![Node.js N-API](https://img.shields.io/badge/Node.js-N--API-green.svg)](https://nodejs.org/)
[![npm package](https://img.shields.io/badge/npm-%40eannestay%2Ftinymage-cb3837.svg)](https://www.npmjs.com/package/@eannestay/tinymage)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## 🌟 Why TinyImage?

TinyPNG revolutionized web graphics by combining `pngquant` (median-cut / Floyd-Steinberg dithering) with `optipng`. However, standard quantizers and dithering schemes have critical limitations:

1. **Mach Banding & Dirty Alpha**: Uniform RGB distance fails to model human eye contrast sensitivity, causing color banding across sky gradients and wasting palette slots on invisible RGB noise in transparent pixels.
2. **Dither Noise Destroys DEFLATE**: Floyd-Steinberg dithering alternates palette indices rapidly across pixels (`A, B, A, B`), which directly breaks LZ77 run-length matches in the DEFLATE compressor.
3. **Format Lock-in**: TinyPNG only optimizes PNG and JPEG.

**TinyImage solves this from first principles:**

- **4D Premultiplied Oklab-Alpha Space**: Perceptually uniform lightness, chroma, and alpha distance where $\Delta E^2$ directly reflects human visual difference.
- **HVS Spatial Masking Map**: Real-time Sobel gradient, Laplacian edge energy, and ramp analysis. Dithering is **disabled in solid colors** (preventing speckle noise and yielding huge LZ77 runs) and **boosted up to 3.8x in smooth gradients** (preventing Mach banding).
- **Principal-Axis Otsu/Wu Variance Partitioning**: 4D covariance power-iteration split followed by sRGB-snapped weighted Lloyd's K-Means.
- **2-Opt TSP Palette Ordering & `tRNS` Truncation**: Palette indices are ordered along a 1D Traveling Salesperson tour in Oklab space, guaranteeing that adjacent gradient steps have $\Delta\text{index} = \pm 1$. All fully opaque colors ($\alpha = 255$) are sorted to the end so the PNG `tRNS` chunk omits them entirely.
- **Non-Accumulating Dead-Zone Dither**: Dither error is zeroed whenever a palette entry falls within the human visual threshold, eliminating periodic dither noise spikes.
- **Multi-Format Competition**: Built-in smart engines for **PNG** (Indexed + Truecolor residual), **JPEG** (psychovisual RDO + adaptive 4:4:4 vs 4:2:0 subsampling), **WebP** (VP8L horizontal-run & color cache optimization), and **AVIF** (ravif AV1 intra with bilateral pre-filtering).

---

## 📊 Benchmark & Ablation Results

Running the built-in benchmark suite (`npm test` or `tinyimage benchmark`):

| Test Asset | Input Format | Baseline Size | Naive 8-Bit (SSIM) | **TinyImage Size** | **Size Saved** | **Oklab-SSIM** | **PSNR** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ui_dashboard_alpha` | PNG | 17.8 KB | 40.4 KB (0.5029) | **6.7 KB** | **-62.2%** | **0.9987** | 54.82 dB |
| `sunset_sky_gradient` | PNG | 44.0 KB | 53.3 KB (0.4063) | **20.3 KB** | **-53.8%** | **0.9873** | 46.19 dB |
| `portrait_skin_bokeh` | PNG | 105.9 KB | 69.7 KB (0.4235) | **48.0 KB** | **-54.7%** | **0.9610** | 41.97 dB |
| `isometric_game_sprite` | PNG | 25.0 KB | 24.3 KB (0.5170) | **13.9 KB** | **-44.2%** | **0.9993** | 58.87 dB |
| `photography_landscape` | JPEG | 81.8 KB | — | **28.2 KB** | **-65.6%** | **0.9383** | 37.34 dB |
| `ecommerce_product` | WebP | 97.8 KB | — | **23.0 KB** | **-76.5%** | **0.9730** | 40.44 dB |
| `ecommerce_product_avif` | AVIF | 97.8 KB | — | **3.3 KB** | **-96.6%** | **1.0000** | 99.90 dB |

---

## 🚀 Node.js / Web Project Quickstart

### Installation

```bash
# In your Node.js project:
npm install tinyimage
```

### TypeScript / ES Modules

```ts
import { compress, compressDetailed, compressFile, evaluateQuality } from 'tinyimage';
import fs from 'fs/promises';

// 1. Simple asynchronous Buffer compression (auto-detects and preserves format)
const inputBuffer = await fs.readFile('hero.png');
const outputBuffer = await compress(inputBuffer, { quality: 82 });
await fs.writeFile('hero.min.png', outputBuffer);

// 2. Format conversion (e.g. PNG to WebP or AVIF)
const webpBuffer = await compress(inputBuffer, { format: 'webp', quality: 80 });

// 3. Detailed compression with perceptual metrics
const result = await compressDetailed(inputBuffer, { quality: 82 });
console.log(`Saved: ${result.savedPercentage}%`);
console.log(`Oklab-SSIM: ${result.ssim} | PSNR: ${result.psnr} dB`);
console.log(`Pipeline: ${result.pipeline}`);

// 4. File-to-file compression
await compressFile('assets/logo.png', 'dist/logo.png', { quality: 85 });

// 5. Measure quality between original and compressed
const report = evaluateQuality(inputBuffer, outputBuffer);
console.log(`Mean ΔE: ${report.meanDeltaE}, P95 ΔE: ${report.p95DeltaE}`);
```

### CommonJS (JavaScript)

```js
const { compress, compressSync, compressFileSync } = require('tinyimage');
const fs = require('fs');

// Synchronous compression for build scripts / CLI tools
const input = fs.readFileSync('icon.png');
const compressed = compressSync(input, { quality: 82 });
fs.writeFileSync('icon.min.png', compressed);

// Express / Fastify image upload middleware
app.post('/upload', async (req, res) => {
  const optimized = await compress(req.file.buffer, { quality: 80 });
  res.type('image/png').send(optimized);
});
```

---

## 🛠️ CLI Usage

TinyImage also provides a high-performance native CLI:

```powershell
# Compress single file (preserves input format)
tinyimage compress photo.png -q 82

# Convert format
tinyimage compress photo.png -o photo.webp

# Fast mode (uses Zlib-9 instead of Zopfli for instant exports)
tinyimage compress photo.png --fast

# Run the full benchmark suite & generate interactive HTML report
tinyimage benchmark --out-dir benchmark_out
```

---

## ⚙️ Configuration Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `quality` | `number` | `82` | Target quality `[1..100]`. `80-85` beats TinyPNG with near-lossless fidelity. |
| `format` | `string` | Auto | Target format: `'png'`, `'jpeg'`, `'jpg'`, `'webp'`, or `'avif'`. If omitted, matches input. |
| `fast` | `boolean` | `false` | When `true`, uses fast Zlib-9 compression instead of Zopfli DEFLATE. |

---

## 📄 License

MIT © Annestay Elie
