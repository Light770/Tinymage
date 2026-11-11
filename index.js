const path = require('path');
const fs = require('fs');

// Locate native binary (.node or .dll)
let nativeBinding = null;
const candidatePaths = [
  path.join(__dirname, 'tinyimage.node'),
  path.join(__dirname, 'target', 'release', 'tinyimage.node'),
  path.join(__dirname, 'target', 'release', 'tinyimage.dll'),
  path.join(__dirname, 'target', 'debug', 'tinyimage.node'),
  path.join(__dirname, 'target', 'debug', 'tinyimage.dll'),
];

for (const p of candidatePaths) {
  if (fs.existsSync(p)) {
    try {
      nativeBinding = require(p);
      break;
    } catch (e) {
      // Continue searching
    }
  }
}

if (!nativeBinding) {
  // Try default require
  try {
    nativeBinding = require('./tinyimage.node');
  } catch (err) {
    throw new Error(
      `Failed to load TinyImage native binary. Please ensure 'tinyimage.node' is present in the package directory. Error: ${err.message}`
    );
  }
}

function normalizeResult(res) {
  if (!res) return res;
  return {
    data: res.data,
    originalSize: res.originalSize,
    compressedSize: res.compressedSize,
    savedPercentage: Number(res.savedPercentage.toFixed(2)),
    format: res.format,
    width: res.width,
    height: res.height,
    ssim: Number(res.ssim.toFixed(4)),
    psnr: Number(res.psnr.toFixed(2)),
    meanDeltaE: Number(res.meanDeltaE.toFixed(4)),
    pipeline: res.pipeline,
  };
}

/**
 * Synchronous buffer compression.
 * @param {Buffer} buffer
 * @param {import('./index').CompressionOptions} [options]
 * @returns {Buffer}
 */
function compressSync(buffer, options) {
  if (!Buffer.isBuffer(buffer)) {
    throw new TypeError('Expected buffer to be an instance of Buffer');
  }
  return nativeBinding.compressSync(buffer, options || {});
}

/**
 * Asynchronous buffer compression.
 * @param {Buffer} buffer
 * @param {import('./index').CompressionOptions} [options]
 * @returns {Promise<Buffer>}
 */
function compress(buffer, options) {
  return new Promise((resolve, reject) => {
    setImmediate(() => {
      try {
        resolve(compressSync(buffer, options));
      } catch (err) {
        reject(err);
      }
    });
  });
}

/**
 * Synchronous detailed buffer compression returning metrics.
 * @param {Buffer} buffer
 * @param {import('./index').CompressionOptions} [options]
 * @returns {import('./index').CompressionResult}
 */
function compressDetailedSync(buffer, options) {
  if (!Buffer.isBuffer(buffer)) {
    throw new TypeError('Expected buffer to be an instance of Buffer');
  }
  const res = nativeBinding.compressDetailedSync(buffer, options || {});
  return normalizeResult(res);
}

/**
 * Asynchronous detailed buffer compression returning metrics.
 * @param {Buffer} buffer
 * @param {import('./index').CompressionOptions} [options]
 * @returns {Promise<import('./index').CompressionResult>}
 */
function compressDetailed(buffer, options) {
  return new Promise((resolve, reject) => {
    setImmediate(() => {
      try {
        resolve(compressDetailedSync(buffer, options));
      } catch (err) {
        reject(err);
      }
    });
  });
}

/**
 * Synchronous file compression on disk.
 * @param {string} inputPath
 * @param {string} [outputPath]
 * @param {import('./index').CompressionOptions} [options]
 * @returns {import('./index').CompressionResult}
 */
function compressFileSync(inputPath, outputPath, options) {
  if (typeof inputPath !== 'string') {
    throw new TypeError('Expected inputPath to be a string');
  }
  const res = nativeBinding.compressFileSync(inputPath, outputPath, options || {});
  return normalizeResult(res);
}

/**
 * Asynchronous file compression on disk.
 * @param {string} inputPath
 * @param {string} [outputPath]
 * @param {import('./index').CompressionOptions} [options]
 * @returns {Promise<import('./index').CompressionResult>}
 */
function compressFile(inputPath, outputPath, options) {
  return new Promise((resolve, reject) => {
    setImmediate(() => {
      try {
        resolve(compressFileSync(inputPath, outputPath, options));
      } catch (err) {
        reject(err);
      }
    });
  });
}

/**
 * Evaluates perceptual quality metrics between two images.
 * @param {Buffer} origBuffer
 * @param {Buffer} compBuffer
 * @returns {import('./index').QualityReport}
 */
function evaluateQuality(origBuffer, compBuffer) {
  return nativeBinding.evaluateQualitySync(origBuffer, compBuffer);
}

/**
 * Generates an amplified perceptual error heatmap (PNG buffer) synchronously.
 * @param {Buffer} origBuffer
 * @param {Buffer} compBuffer
 * @param {number} [amplification]
 * @returns {Buffer}
 */
function generateHeatmapSync(origBuffer, compBuffer, amplification) {
  return nativeBinding.generateHeatmapSync(origBuffer, compBuffer, amplification);
}

/**
 * Generates an amplified perceptual error heatmap (PNG buffer) asynchronously.
 * @param {Buffer} origBuffer
 * @param {Buffer} compBuffer
 * @param {number} [amplification]
 * @returns {Promise<Buffer>}
 */
function generateHeatmap(origBuffer, compBuffer, amplification) {
  return new Promise((resolve, reject) => {
    setImmediate(() => {
      try {
        resolve(generateHeatmapSync(origBuffer, compBuffer, amplification));
      } catch (err) {
        reject(err);
      }
    });
  });
}

module.exports = {
  compress,
  compressSync,
  compressDetailed,
  compressDetailedSync,
  compressFile,
  compressFileSync,
  evaluateQuality,
  generateHeatmap,
  generateHeatmapSync,
};

