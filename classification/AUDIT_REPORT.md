# EcoMind AI classifier audit

**Audit date:** 2026-12-04  
**Scope:** image classification and its training/export integration only. The site, navigation, camera workflow, repair guidance, shelf, and other existing features were left intact.

## Executive summary

EcoMind is a static website whose classifier runs in the browser through TensorFlow.js. The checked-in model is a fine-tuned MobileNetV2 with 13 output labels. The current app sends the full image directly to this classifier; there is no COCO-SSD, face detector, or pre-classification object gate in the current prediction path.

The repository's report records 96.34% top-1 accuracy and 95.24% macro F1 on a 1,530-image test split. Those figures are reproducible claims in the checked-in report, but they do not establish performance on new phones, earbuds, tablets, or arbitrary camera images. The split code removes exact duplicates only and has no source/product grouping or near-duplicate check. The raw training archives and image manifest are absent, so this audit cannot independently inspect labels, leakage, image quality, or the measured predictions. A new official ETID-v2 release is available with 14,055 RGB images across 23 classes, but its 4.93 GB archive is not present locally yet.

The most actionable technical issues are: the 24-class target is far beyond the deployed 13-class label set; phones/tablets and headphones/earphones are not separate outputs; confidence is ordinary softmax confidence with no out-of-distribution data; class mappings live in multiple artifacts; and the exporter hardcodes 13 outputs. A report/code mismatch also means the recorded confidence threshold cannot be reproduced from the current training script as written.

## Existing architecture and prediction path

| Area | Observed implementation |
|---|---|
| Website/server | `server.py` is Python's `SimpleHTTPRequestHandler`; it serves files and has no prediction API. |
| Inference | `app.js` loads `model/tfjs/model.json` with TensorFlow.js. The browser uses `tf.browser.fromPixels`, resizes each full frame to 192×192, and runs `model.predict`. Upload and live-camera inference call the same classifier. |
| Network/privacy | The image is processed in the browser; only the TensorFlow.js runtime is loaded from jsDelivr. |
| Architecture | `train_model.py` builds ImageNet MobileNetV2 (`include_top=False`, 192×192), GlobalAveragePooling2D, Dropout(0.3), and a softmax Dense output. It first freezes the feature extractor, then fine-tunes the last 35 backbone layers while freezing BatchNorm layers. |
| Training preprocessing | Images are decoded as RGB, resized to 192×192, and the model applies MobileNetV2 preprocessing (`[-1, 1]`). Training augmentation is horizontal flip, brightness, and contrast. |
| Browser preprocessing | `export_tfjs.py` wraps the backbone with `Rescaling(1/127.5, offset=-1)`. `app.js` passes RGB pixel values in the 0–255 range and resizes them to the model's 192×192 input. The scale transform is intended to match training; square resizing also distorts aspect ratio in both paths. |
| Labels | `model/labels.json`, `model/tfjs/labels.json`, and the training report each contain class information. There is no shared taxonomy file consumed by all stages. |
| Confidence | `app.js` uses the `minimumConfidence` in the TF.js labels. The checked-in value is 0.35. Below threshold, it presents “Not sure yet”; otherwise it uses the top softmax class. |
| Unknown objects | There is no trained unknown class, negative-image evaluation, calibration, or validated OOD detector. Softmax always ranks the 13 known classes. A confidence cutoff alone cannot establish that an image is electronic. |

## Model classes actually present

The deployed label order is: Battery, Cable, Charger, Game controller, Headphones, Keyboard, Laptop, Monitor, Mouse, Pcb, Smartphone, Smartwatch, Speaker.

Implications:

- Tablet is not an independent model output. A user-selected tablet plan is a correction/override, not a tablet prediction.
- Earphones and headphones share one `Headphones` output.
- Power bank is not an output separate from battery.
- Desktop computer, digital camera, chips, RAM, HDD, SSD, fan, generic circuit components, and connectors are not trained outputs.
- The UI must not present those as independently recognized model classes until they are collected and evaluated.

## Training data and reported metrics

`model/training-report.json` names the Electronic Accessories Classification Dataset and ETID and records 10,215 post-deduplication images: 7,155 train, 1,530 validation, 1,530 test. It reports 96.3399% test accuracy and 95.2360% macro F1. The stored per-class test supports include 27 Cable, 58 Charger, 62 Game controller, 60 Headphones, and 64 Smartwatch images; these small supports make the corresponding recall estimates noisy.

The checked-in training code's `split_by_class` function hashes file bytes and removes exact same-label duplicates and exact images assigned to different labels before a seeded, per-class random split. It does not perform perceptual/near-duplicate grouping, record source URLs or product identity, or split by original dataset/source/product. If near-identical source images cross the split, the test estimate can be optimistic. The report and README therefore need to distinguish an internal random-split score from an independently sourced real-world test.

The report says `minimum_confidence: 0.35` and `confidence_target_accuracy: 0.8`. Current `train_model.py` initializes the threshold to 0.55, tests thresholds from 0.50 upward, and targets 90% validation accuracy. That code cannot produce the recorded 0.35 threshold or 0.8 target as written. The report may be from another trainer revision; without the exact source dataset, prior model, and run artifacts, its confidence calibration and previous-model comparison cannot be reproduced.

## Defects and limitations confirmed by source inspection

1. **Output coverage is narrower than the requested scope.** The model has 13 trained outputs, not the 24 requested categories. Two important pairs are merged, and most planned classes have no training support.
2. **Unknown rejection is not solved.** Low confidence reduces harm in some cases, but no unrelated-image evaluation supports a rejection threshold. High softmax confidence on a face or household object remains possible.
3. **Exporter output count is hardcoded.** `export_tfjs.py` creates `Dense(13)`. Adding or removing a class can silently break export or weight mapping unless this is derived from the canonical class manifest and validated against the source model.
4. **Label mapping has multiple copies.** Training output, browser labels, and report can drift. A taxonomy/class manifest should be the input to data loading, evaluation, and export checks.
5. **Data audit capabilities are incomplete.** Training checks exact byte duplicates only. It does not report corrupt files before training, image dimensions, perceptual duplicates, provenance/product groups, or reviewed label concerns.
6. **Preprocessing loses aspect ratio.** All images are stretched to a square. This is consistent between the current training and inference sizes but can change device shape cues. Compare aspect-preserving resize/pad against stretch on the same grouped validation split before changing deployed preprocessing.
7. **Metrics overstate product certainty if shown without scope.** Test metrics cover only the 13 labels and known-class dataset images. They say nothing about OOD false acceptance, tablet recognition, or general camera performance.
8. **No training images are present in the repository.** The Git tree includes model artifacts and the trainer, but no raw, processed, train, validation, or test image folders. New training and independent evaluation cannot run until datasets are obtained and inspected.
9. **Validation/reporting gaps.** No current workflow test script, invalid/corrupt-image validation, camera prediction integration test, latency record, model size record, or unknown rejection metrics were found.

## Recent classification history

- `407eb64 Restore fallback electronics classification` restored the specialist classifier as the final decision path.
- `0487b0c Improve vision screening and readability` added/changed the detector-assisted screening flow.
- `b900df3 Remove prediction rejection filter` removed the secondary COCO-SSD/person gate and restored direct full-frame classifier calls for uploads and camera frames.

The current code is in the desired direct-classification state. Future unknown handling must be validated as part of the classifier/evaluation, not added as an unmeasured hard gate.

## Backup

A pre-redevelopment snapshot is stored under `classification/backups/baseline-2026-12-04/`. It includes `app.js`, both Python model scripts, and the complete `model/` directory (including Keras and TF.js weights, labels, and report). The current source files were not replaced during this audit.

## Reusable pieces

- Existing browser-only TensorFlow.js deployment and no-photo-upload behavior.
- Existing MobileNetV2 transfer-learning setup and Keras model.
- Current direct upload/live-camera `classify` entry point and top-three display.
- Existing report generation for accuracy, macro F1, per-class metrics, and confusion matrix.
- Opt-in user correction/download workflow, which can provide carefully reviewed examples.

## Recommended changes, in order

1. Make the supported label manifest explicit and use it in the trainer, evaluator, report, and exporter; fail export on any output/index mismatch.
2. Obtain the identified datasets and inspect the actual archive layout, labels, license, class counts, provenance, and image quality before using them.
3. Build a reproducible manifest with SHA-256 and perceptual hashes, corruption/dimension checks, class-count report, and source/product groups. Split groups, not individual near-duplicate files.
4. Keep the 13 deployed classes as the baseline. Add a class only when there is reviewed data and enough independent examples. Add tablet and earphones as separate outputs only after the distinct labels are verified.
5. Re-train the baseline on a documented split and evaluate it; test MobileNetV2 and EfficientNetB0 with the same data, augmentations, split, hardware, and latency method.
6. Collect a separate negative/OOD set (faces, animals, food, books, bottles, furniture, clothes, plants, vehicles, and ordinary household objects). Tune calibrated confidence/margin thresholds on validation/OOD data, then report false acceptance and false rejection at fixed coverage.
7. Compare new checkpoints to the current model on an untouched, grouped test set and on a user-camera field set. Promote only with reproducible evidence; keep user correction and the existing action-plan UI.

## Audit boundary

This report is based on checked-in source and metadata. It does not assert a root cause for any individual misprediction because the raw dataset, specific user photos, and inference traces were not available. It does not claim the model has been retrained or independently validated.
