const fs = require('fs');
const path = require('path');
const {
  compressSync,
  compress,
  compressDetailed,
  compressFileSync,
  evaluateQuality,
} = require('./index');

async function runTests() {
  console.log('--- Running TinyImage Node.js Package Tests ---\n');

  const testDir = path.join(__dirname, 'benchmark_out', 'inputs');
  const outDir = path.join(__dirname, 'test_output_node');
  if (!fs.existsSync(outDir)) {
    fs.mkdirSync(outDir, { recursive: true });
  }

  // 1. Test PNG Buffer Compression
  const pngPath = path.join(testDir, '01_ui_dashboard_alpha.png');
  if (fs.existsSync(pngPath)) {
    const pngBuf = fs.readFileSync(pngPath);
    console.log(`[Test 1] Compressing PNG buffer (${pngBuf.length} bytes)...`);

    const detailed = await compressDetailed(pngBuf, { quality: 82 });
    console.log(`  -> Format: ${detailed.format}`);
    console.log(`  -> Size: ${detailed.originalSize} B -> ${detailed.compressedSize} B (-${detailed.savedPercentage}%)`);
    console.log(`  -> Quality: SSIM=${detailed.ssim}, PSNR=${detailed.psnr} dB, Mean ΔE=${detailed.meanDeltaE}`);
    console.log(`  -> Pipeline: ${detailed.pipeline}`);

    if (detailed.compressedSize >= detailed.originalSize) {
      throw new Error('PNG compression did not reduce file size');
    }
    if (detailed.ssim < 0.95) {
      throw new Error(`PNG SSIM too low: ${detailed.ssim}`);
    }
    console.log('  ✓ PNG Buffer test passed\n');
  }

  // 2. Test JPEG Buffer Compression & Format Conversion (PNG -> WebP)
  const jpgPath = path.join(testDir, '05_photography_landscape.jpg');
  if (fs.existsSync(jpgPath)) {
    const jpgBuf = fs.readFileSync(jpgPath);
    console.log(`[Test 2] Compressing JPEG buffer (${jpgBuf.length} bytes)...`);

    const compressedJpg = compressSync(jpgBuf, { quality: 80 });
    console.log(`  -> JPEG Size: ${jpgBuf.length} B -> ${compressedJpg.length} B (-${((1 - compressedJpg.length / jpgBuf.length) * 100).toFixed(1)}%)`);

    if (compressedJpg.length >= jpgBuf.length) {
      throw new Error('JPEG compression did not reduce file size');
    }
    console.log('  ✓ JPEG Buffer test passed\n');

    console.log('[Test 3] Format Conversion: JPEG -> WebP...');
    const webpBuf = await compress(jpgBuf, { format: 'webp', quality: 80 });
    console.log(`  -> Converted to WebP: ${webpBuf.length} bytes`);
    if (webpBuf.length === 0) {
      throw new Error('WebP conversion returned empty buffer');
    }
    console.log('  ✓ Conversion test passed\n');
  }

  // 3. Test File Sync Method
  if (fs.existsSync(pngPath)) {
    console.log('[Test 4] File-to-file compression...');
    const outPngPath = path.join(outDir, 'ui_compressed.png');
    const fileRes = compressFileSync(pngPath, outPngPath, { quality: 82 });
    if (!fs.existsSync(outPngPath)) {
      throw new Error(`Output file not created at ${outPngPath}`);
    }
    console.log(`  -> Wrote ${outPngPath} (${fileRes.compressedSize} bytes)`);
    console.log('  ✓ File compression test passed\n');
  }

  // 4. Test evaluateQuality API
  if (fs.existsSync(pngPath)) {
    console.log('[Test 5] Quality Evaluation API...');
    const orig = fs.readFileSync(pngPath);
    const comp = compressSync(orig, { quality: 82 });
    const qReport = evaluateQuality(orig, comp);
    console.log(`  -> Oklab-SSIM: ${qReport.ssim.toFixed(4)}`);
    console.log(`  -> PSNR: ${qReport.psnr.toFixed(2)} dB`);
    console.log(`  -> Mean ΔE: ${qReport.meanDeltaE.toFixed(4)}`);
    console.log(`  -> P95 ΔE: ${qReport.p95DeltaE.toFixed(4)}`);
    if (qReport.ssim < 0.95) {
      throw new Error('Quality report SSIM unexpected');
    }
    console.log('  ✓ Quality Evaluation test passed\n');

    console.log('[Test 6] Perceptual Difference Heatmap Generation...');
    const { generateHeatmapSync } = require('./index');
    const heatmapBuf = generateHeatmapSync(orig, comp, 15.0);
    const heatmapPath = path.join(outDir, 'diff_heatmap.png');
    fs.writeFileSync(heatmapPath, heatmapBuf);
    console.log(`  -> Heatmap written: ${heatmapPath} (${heatmapBuf.length} bytes)`);
    if (heatmapBuf.length === 0) {
      throw new Error('Heatmap buffer is empty');
    }
    console.log('  ✓ Heatmap test passed\n');
  }

  console.log('All TinyImage Node.js tests passed successfully!');
}

runTests().catch(err => {
  console.error('Test failed with error:', err);
  process.exit(1);
});

