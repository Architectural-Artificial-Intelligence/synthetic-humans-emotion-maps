#!/usr/bin/env node

/**
 * 360° Image PANAS Analyzer
 * Converts 360 images to perspective views, then evaluates each with an OpenAI
 * vision model (see gpt.js) using the PANAS scale.
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { Worker } = require('worker_threads');
const { evaluateWithPANAS, MODEL } = require('./gpt');
const { readResults, saveResults } = require('./csv');
const { detectLayout } = require('./converter');

// Configuration
const CONFIG = {
  directions: [
    { name: 'front',      yaw: 0,   pitch: 0  },
    { name: 'right',      yaw: 90,  pitch: 0  },
    { name: 'back',       yaw: 180, pitch: 0  },
    { name: 'left',       yaw: 270, pitch: 0  },
    { name: 'front-up',   yaw: 0,   pitch: 45 },
    { name: 'right-up',   yaw: 90,  pitch: 45 },
    { name: 'back-up',    yaw: 180, pitch: 45 },
    { name: 'left-up',    yaw: 270, pitch: 45 },
  ],
  fov: 90,           // Perspective field of view in degrees
  fisheyeFov: 200,   // Each fisheye lens FOV in degrees (value used for the Insta360 X5 captures)
  outputWidth: 1024,
  outputHeight: 1024,
  imageConcurrency: parsePositiveInt(process.env.PANAS_IMAGE_CONCURRENCY, 2),
  projectionConcurrency: parsePositiveInt(process.env.PANAS_PROJECTION_CONCURRENCY, Math.max(1, Math.min(4, os.cpus().length - 1))),
  llmConcurrency: parsePositiveInt(process.env.PANAS_LLM_CONCURRENCY, 3),
};

// Optional per-image stitch calibration (see scripts/calibrate_stitch.py).
// Unset = original stitch (fixed fisheyeFov, no offsets, hard seam), which
// reproduces the published views exactly.
const STITCH_PARAMS_PATH = process.env.PANAS_STITCH_PARAMS || '';
const STITCH_BLEND_DEG = Number.isFinite(Number.parseFloat(process.env.PANAS_STITCH_BLEND))
  ? Number.parseFloat(process.env.PANAS_STITCH_BLEND)
  : 6;
const STITCH_PARAMS = STITCH_PARAMS_PATH ? JSON.parse(fs.readFileSync(STITCH_PARAMS_PATH, 'utf8')) : null;
const STITCH_KEYS = ['fisheyeFov', 'frontOffsetX', 'frontOffsetY', 'backOffsetX', 'backOffsetY', 'backRoll', 'backGain'];

// How to read the input images:
//   fisheye (default) - treat every image as a dual-fisheye frame (original behaviour,
//                       reproduces the published views, including for the yaakov site
//                       whose inputs are already-stitched panoramas)
//   auto              - detect per image; already-stitched equirectangular panoramas
//                       are used as the panorama directly instead of being re-stitched
//   equirect          - treat every image as an equirectangular panorama
const INPUT_LAYOUT = (process.env.PANAS_INPUT_LAYOUT || 'fisheye').toLowerCase();
if (!['fisheye', 'auto', 'equirect'].includes(INPUT_LAYOUT)) {
  throw new Error(`PANAS_INPUT_LAYOUT must be fisheye, auto or equirect (got "${INPUT_LAYOUT}")`);
}

async function layoutFor(imagePath) {
  if (INPUT_LAYOUT === 'fisheye') return 'dual-fisheye';
  if (INPUT_LAYOUT === 'equirect') return 'equirectangular';
  return detectLayout(imagePath);
}

function stitchOptionsFor(imageFile) {
  if (!STITCH_PARAMS) return { fisheyeFov: CONFIG.fisheyeFov };
  // match on the file stem, so A1.insp uses the values fitted on A1.jpg
  const stem = path.basename(imageFile, path.extname(imageFile));
  const key = Object.keys(STITCH_PARAMS.images || {})
    .find(k => path.basename(k, path.extname(k)) === stem);
  const rec = key ? STITCH_PARAMS.images[key] : STITCH_PARAMS.shared;
  if (!key) console.log(`  No stitch calibration for ${imageFile}; using shared values.`);
  const opts = { blendDeg: STITCH_BLEND_DEG, offsetsRefWidth: STITCH_PARAMS.calibratedWidth || 2048 };
  for (const k of STITCH_KEYS) if (rec && rec[k] !== undefined) opts[k] = rec[k];
  return opts;
}

// PANAS_VIEWS_ONLY=1: build panoramas and perspective views, skip the model calls.
const VIEWS_ONLY = ['1', 'true', 'yes'].includes(String(process.env.PANAS_VIEWS_ONLY || '').toLowerCase());

const CONVERTER_WORKER_PATH = path.join(__dirname, 'converter-worker.js');

function parsePositiveInt(value, fallback) {
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function isGeneratedOutputFile(fileName) {
  const ext = path.extname(fileName).toLowerCase();
  const baseName = path.basename(fileName, ext);
  return baseName.endsWith('_equirectangular') ||
    CONFIG.directions.some(direction => baseName.endsWith(`_${direction.name}`));
}

function isValidAnalysisRow(row) {
  return row &&
    !row.error &&
    row.direction &&
    row.positive_affect_score !== undefined &&
    row.positive_affect_score !== null &&
    row.positive_affect_score !== '';
}

async function runPool(items, limit, task) {
  const results = new Array(items.length);
  let nextIndex = 0;

  const workerCount = Math.min(limit, items.length);
  const workers = Array.from({ length: workerCount }, async () => {
    while (nextIndex < items.length) {
      const index = nextIndex++;
      results[index] = await task(items[index], index);
    }
  });

  await Promise.all(workers);
  return results;
}

function runConverterWorker(workerData) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(CONVERTER_WORKER_PATH, { workerData });

    worker.once('message', msg => {
      if (msg.ok) {
        resolve();
      } else {
        reject(new Error(msg.error || 'Converter worker failed'));
      }
    });

    worker.once('error', reject);
    worker.once('exit', code => {
      if (code !== 0) {
        reject(new Error(`Converter worker exited with code ${code}`));
      }
    });
  });
}

async function processImage(imageFile, { inputFolder, outputFolder, apiKey }) {
  const imagePath = path.join(inputFolder, imageFile);
  const baseName = path.basename(imageFile, path.extname(imageFile));
  const imageOutputDir = path.join(outputFolder, baseName);
  fs.mkdirSync(imageOutputDir, { recursive: true });
  const csvPath = path.join(outputFolder, `${baseName}_panas.csv`);

  console.log(`\n━━━ Processing: ${imageFile} ━━━`);

  const previousResults = readResults(csvPath);
  const analyzedByDirection = new Map();

  for (const row of previousResults) {
    if (isValidAnalysisRow(row)) {
      analyzedByDirection.set(row.direction, row);
    }
  }

  const analyzedDirections = CONFIG.directions.filter(direction => analyzedByDirection.has(direction.name));
  const directionsToAnalyze = CONFIG.directions.filter(direction => !analyzedByDirection.has(direction.name));

  if (directionsToAnalyze.length === 0) {
    console.log(`  Skipping LLM: ${path.basename(csvPath)} already has all ${CONFIG.directions.length} directions.`);
    return CONFIG.directions.map(direction => analyzedByDirection.get(direction.name));
  }

  if (analyzedDirections.length > 0) {
    console.log(`  Reusing ${analyzedDirections.length} existing LLM result(s) from ${path.basename(csvPath)}.`);
  }

  const eqPanoramaPath = path.join(imageOutputDir, `${baseName}_equirectangular.png`);
  const perspectiveImages = [];
  const missingDirections = [];

  for (const direction of directionsToAnalyze) {
    const outFileName = `${baseName}_${direction.name}.png`;
    const outFilePath = path.join(imageOutputDir, outFileName);

    if (fs.existsSync(outFilePath)) {
      perspectiveImages.push({ direction: direction.name, filePath: outFilePath, fileName: outFileName });
    } else {
      missingDirections.push(direction);
    }
  }

  if (missingDirections.length === 0) {
    console.log('  Reusing existing perspective images for all directions that still need LLM analysis.');
  } else {
    if (fs.existsSync(eqPanoramaPath)) {
      console.log(`  Reusing existing panorama: ${path.basename(eqPanoramaPath)}`);
    } else {
      try {
        const layout = await layoutFor(imagePath);
        if (layout === 'equirectangular') {
          console.log('  Input is already an equirectangular panorama; skipping stitching...');
          await runConverterWorker({ task: 'copy-panorama', inputPath: imagePath, outputPath: eqPanoramaPath });
        } else {
          console.log('  Stitching dual-fisheye -> equirectangular panorama...');
          await runConverterWorker({
            task: 'stitch',
            inputPath: imagePath,
            outputPath: eqPanoramaPath,
            options: stitchOptionsFor(imageFile),
          });
        }
        console.log(`    ✓ Panorama saved: ${path.basename(eqPanoramaPath)}`);
      } catch (err) {
        console.error(`    ✗ Stitching failed: ${err.message}`);
        return [];
      }
    }

    console.log(`  Slicing perspective views (${missingDirections.length} missing, ${CONFIG.projectionConcurrency} worker(s))...`);
  }

  const generatedImages = await runPool(missingDirections, CONFIG.projectionConcurrency, async direction => {
    const outFileName = `${baseName}_${direction.name}.png`;
    const outFilePath = path.join(imageOutputDir, outFileName);

    try {
      await runConverterWorker({
        task: 'perspective',
        panoramaPath: eqPanoramaPath,
        outputPath: outFilePath,
        options: {
          yaw: direction.yaw,
          pitch: direction.pitch,
          fov: CONFIG.fov,
          width: CONFIG.outputWidth,
          height: CONFIG.outputHeight,
        },
      });
      console.log(`    ✓ ${direction.name} (yaw:${direction.yaw}° pitch:${direction.pitch}°)`);
      return { direction: direction.name, filePath: outFilePath, fileName: outFileName };
    } catch (err) {
      console.error(`    ✗ Failed ${direction.name}: ${err.message}`);
      return null;
    }
  });

  perspectiveImages.push(...generatedImages.filter(Boolean));

  if (VIEWS_ONLY) {
    console.log(`  Views only: ${perspectiveImages.length}/${directionsToAnalyze.length} view(s) ready, no model calls.`);
    return [];
  }

  const newResults = [];

  if (perspectiveImages.length > 0) {
    if (!apiKey) {
      throw new Error('OpenAI API key required for missing LLM analysis. Pass as argument or set OPENAI_API_KEY env var.');
    }

    console.log(`\n  Evaluating with ${MODEL} (PANAS, ${CONFIG.llmConcurrency} parallel request(s))...`);

    const evaluated = await runPool(perspectiveImages, CONFIG.llmConcurrency, async img => {
      try {
        process.stdout.write(`    Evaluating ${img.direction}... `);
        const panasScores = await evaluateWithPANAS(img.filePath, apiKey);
        console.log(`✓ PA=${panasScores.positive_affect_score} NA=${panasScores.negative_affect_score}`);
        return {
          source_image: imageFile,
          direction: img.direction,
          output_file: img.fileName,
          ...panasScores,
        };
      } catch (err) {
        console.error(`✗ ${img.direction}: ${err.message}`);
        return {
          source_image: imageFile,
          direction: img.direction,
          output_file: img.fileName,
          error: err.message,
        };
      }
    });

    newResults.push(...evaluated);
  }

  const resultByDirection = new Map(analyzedByDirection);
  for (const row of newResults) {
    resultByDirection.set(row.direction, row);
  }

  const imageResults = CONFIG.directions
    .map(direction => resultByDirection.get(direction.name))
    .filter(Boolean);

  saveResults(imageResults, csvPath);
  console.log(`\n  CSV saved: ${path.basename(csvPath)}`);

  const valid = imageResults.filter(r => r.positive_affect_score !== undefined);
  if (valid.length > 0) {
    const avgPA = (valid.reduce((s, r) => s + r.positive_affect_score, 0) / valid.length).toFixed(2);
    const avgNA = (valid.reduce((s, r) => s + r.negative_affect_score, 0) / valid.length).toFixed(2);
    console.log(`  Image Summary -> Avg PA: ${avgPA}, Avg NA: ${avgNA}`);
  }

  return imageResults;
}

async function main() {
  const args = process.argv.slice(2);

  if (args.length < 2) {
    console.error('Usage: node index.js <input-folder> <output-folder> [api-key]');
    console.error('  input-folder:  folder containing 360° images (.insp, .jpg, .jpeg, .png)');
    console.error('  output-folder: folder where perspective images and CSV will be saved');
    console.error('  api-key:       OpenAI API key (or set OPENAI_API_KEY env variable)');
    process.exit(1);
  }

  const inputFolder = path.resolve(args[0]);
  const outputFolder = path.resolve(args[1]);
  const apiKey = args[2] || process.env.OPENAI_API_KEY;

  if (!fs.existsSync(inputFolder)) {
    console.error(`Error: Input folder not found: ${inputFolder}`);
    process.exit(1);
  }

  // Get source 360 image files, ignoring files this script already generated.
  const supportedExt = ['.jpg', '.jpeg', '.png', '.insp'];
  const imageFiles = fs.readdirSync(inputFolder).filter(f => {
    const ext = path.extname(f).toLowerCase();
    return supportedExt.includes(ext) && !isGeneratedOutputFile(f);
  });

  if (imageFiles.length === 0) {
    console.error('No supported image files found in input folder.');
    process.exit(1);
  }

  console.log(`Found ${imageFiles.length} image(s) to process.`);
  console.log(STITCH_PARAMS
    ? `Stitch: calibrated values from ${STITCH_PARAMS_PATH} (blend ±${STITCH_BLEND_DEG}°). Use a fresh output folder: existing panoramas are reused as-is.`
    : 'Stitch: original fixed settings (set PANAS_STITCH_PARAMS to use calibrated values).');
  console.log(`Input layout: ${INPUT_LAYOUT}${INPUT_LAYOUT === 'fisheye' ? ' (every image treated as dual-fisheye; set PANAS_INPUT_LAYOUT=auto to detect panoramas)' : ''}`);
  if (VIEWS_ONLY) console.log('Views only: no model calls (PANAS_VIEWS_ONLY).');
  console.log(`Concurrency: images=${CONFIG.imageConcurrency}, projections=${CONFIG.projectionConcurrency}, llm=${CONFIG.llmConcurrency}\n`);
  fs.mkdirSync(outputFolder, { recursive: true });

  const imageResults = await runPool(imageFiles, CONFIG.imageConcurrency, imageFile =>
    processImage(imageFile, { inputFolder, outputFolder, apiKey })
  );
  const allResults = imageResults.flat();

  // Save combined CSV with all images
  if (allResults.length > 0 && imageFiles.length > 1) {
    const combinedPath = path.join(outputFolder, 'all_images_panas.csv');
    saveResults(allResults, combinedPath);
    console.log(`\n✓ Combined CSV saved: ${combinedPath}`);
  }

  console.log('\n✓ Done!');
}

main().catch(err => {
  console.error('Fatal error:', err);
  process.exit(1);
});
