# Classification redevelopment tracker

This plan changes the classifier in place and keeps the current EcoMind website, routes, camera, upload flow, and care features. Baseline snapshot: `backups/baseline-2026-12-04/`.

## Status

| Priority | Phase | Deliverable | Status |
|---|---|---|---|
| P0 | 1. Audit | Source-level audit, current boundaries, confirmed gaps, baseline backup | Complete |
| P0 | 2. Data research/taxonomy | Dataset inventory with verified scope/license status and 24-class taxonomy | Complete (ETID-v2 metadata verified; archives not downloaded) |
| P0 | 3. Dataset acquisition/review | Download/license manifest, source/group IDs, class mapping, visual review | Blocked on acquiring archives; no raw data in repo |
| P0 | 4. Data quality/splits | Corrupt/duplicate/near-duplicate checks and leakage-safe 70/15/15 group split | Not started |
| P1 | 5. Baseline rebuild | Train a reproducible MobileNetV2 baseline from canonical supported classes | Not started; requires reviewed data and runtime |
| P1 | 6. Fine-tune/compare | Fine-tune MobileNetV2; compare EfficientNetB0 using same data and split | Not started |
| P1 | 7. Unknown handling | Calibrated confidence/margin and OOD set; false-accept/false-reject metrics | Not started; requires negative examples |
| P1 | 8. Evaluation | Per-class metrics, confusion matrix, calibration, OOD, size/latency | Not started |
| P1 | 9. Prediction module | Structured result and one class-index source of truth | Not started |
| P1 | 10. Website integration | Preserve current upload/camera/UI contract; connect new model artifacts | Not started |
| P1 | 11. Workflow verification | Upload, live camera, invalid file, unknown, performance and regression checks | Not started |

## Phase 1 — Audit (complete)

**Objective:** establish exact classifier boundaries and preserve a recoverable baseline.  
**Inspected:** `app.js`, `train_model.py`, `export_tfjs.py`, `server.py`, model labels/report/attribution, README, recent Git history.  
**Output:** `AUDIT_REPORT.md` and `backups/baseline-2026-12-04/`.  
**Finding:** browser inference is direct and full-frame today; no backend prediction API or object-filter gate remains.

## Phase 2 — Research and taxonomy (complete for metadata)

**Objective:** determine which public sources are plausible and what the model may claim.  
**Output:** `research/dataset_inventory.csv`, `research/taxonomy.md`, `research/research_notes.md`.  
**Finding:** official ETID V1 is 6,269 images/seven classes; official ETID-v2 is 14,055 images/23 classes and a 4.93 GB ZIP. Keep their versions separate; next inspect V2's internal README and source list.

## Phase 3 — Acquisition and curation

1. Obtain the licensed Mendeley archives and save their original metadata/readmes next to the files.
2. Record per-file source dataset, source image ID, class, license, and product/group ID in a manifest. Do not rehost source images in Git.
3. Inspect actual classes and counts; reject ambiguous/unrelated labels instead of forcing them into the 24-class taxonomy.
4. Use Roboflow object-detection crops only after reviewing per-image/source license, annotation quality, and duplicate overlap with Mendeley sets.
5. Start with only the supported classes with enough clean independent examples. Treat user-submitted correction photos as local opt-in data and manually verify their labels.

## Phase 4 — Cleaning and leakage-safe data split

1. Verify decodability, dimensions, channels, and image mode; produce a CSV of failures and class counts.
2. Compute SHA-256 exact hashes and perceptual hashes; manually review cross-label and near-duplicate clusters.
3. Group every related image from the same source/product/session before splitting. Split groups 70/15/15 with per-class coverage where feasible.
4. Freeze the test manifest before training. Never tune hyperparameters or thresholds against test predictions.
5. Generate contact sheets for each class and an uncertain/low-resolution review queue.

## Phases 5–8 — Train, compare, and evaluate

1. Reproduce a MobileNetV2 baseline and document image size, aspect handling, optimizer, seed, class weights, epochs, dataset manifest hash, and environment.
2. Fine-tune only if validation improves; keep BatchNorm frozen initially. Use early stopping and save the best validation checkpoint.
3. Compare EfficientNetB0 on the same grouped split. Record macro F1, per-class recall, latency on representative hardware, and shipped artifact size.
4. Tune confidence calibration and class-probability margin on validation only. Add unrelated-object data and report OOD false acceptance/false rejection separately from closed-set accuracy.
5. Evaluate once on the frozen grouped test set; publish model card and report, including coverage and limitations.

## Phases 9–11 — Prediction and integration

1. Generate one canonical class manifest consumed by the dataset loader, training, evaluator, exporter, and browser labels. Derive output layer size from it; assert output shape/order on conversion.
2. Return top-3 labels, calibrated confidence, status, and a clear uncertain state from one reusable inference function. Do not fabricate a class or confidence.
3. Preserve existing upload/live-camera behavior, private browser inference, correction controls, and personalized plans. Keep images local.
4. Verify model loading, class order, image errors, upload and live camera, known devices, unknown objects, speed, and layout regression before replacing shipped files.
5. Keep the current model as rollback until the new model meets its agreed quality bar on the frozen tests.

## Beginner-friendly immediate next action

First obtain these two CC BY 4.0 Mendeley archives and extract them outside Git: **Electronic Accessories Classification Dataset** (retains game controller, monitor, speaker, and smartwatch examples needed by the existing 13-class model) and **ETID-v2** (14,055 images/23 classes; the official archive is 4.93 GB). Keep the extracted folders at `classification/dataset/raw/electronic_accessories/` and `classification/dataset/raw/etid_v2/`, or provide their local paths. The next implementation step is to inspect the actual folder layout and README files, then build the manifest/cleaning pipeline. Do not start a 24-class training run until labels and class coverage have been checked.
