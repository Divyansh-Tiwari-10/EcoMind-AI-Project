# Dataset and model research notes

**Checked:** 2026-12-04. Counts below are source metadata, not a claim that archives were downloaded or visually audited.

## Decisions from the source review

### ETID V1 and ETID-v2

The [official Mendeley ETID V1 record](https://data.mendeley.com/datasets/bndsgcspbx/1) reports 6,269 RGB images across seven classes and CC BY 4.0. The [official ETID-v2 record](https://data.mendeley.com/datasets/bndsgcspbx/2) reports 14,055 RGB images across 23 classes, CC BY 4.0, and a 4.93 GB `ETID_v2.zip`. It says 305 images were collected with the project kiosk and the rest compiled from 66 public datasets; the authors report removing duplicates and studio/web product imagery. The V2 page says its archive README contains per-class counts, source datasets, and licenses. V1 and V2 are separately versioned snapshots; use V2 for new experiments after inspecting the archive README and calculating overlap against existing sources. The source API returned HTTP 403 to a direct metadata request, but the official page exposes a direct archive link, so the download check is the next step.

### Roboflow E-Waste Dataset

The [Roboflow project page](https://universe.roboflow.com/electronic-waste-detection/e-waste-dataset-r0ojc) identifies a 19,613-image, 77-class object-detection dataset under CC BY 4.0. Its annotations mix boxes and polygons. The project says much of the collection was cloned from many other public Roboflow datasets. That broad class scope is promising for candidate crops, but the cloning history makes group-level duplicate checks essential; the dataset is not ready to mix blindly into a random image split.

### Hugging Face

The [GIZ Data Lab dataset card](https://huggingface.co/datasets/GIZ/e-waste-dataset-yolo-labels) states CC BY 4.0, 2.83 GB, YOLO labels, and the classes ACs, compressors, computers, fridges, laptops, microwave, TV, and unsure. Its viewer failed to generate a preview during this review. Verify the archive and labels locally before use; “unsure” must not be mapped to a known device class.

Broad waste datasets are not automatically useful here. For example, datasets with only cardboard/glass/metal/paper/plastic/trash labels cannot teach phones versus tablets or drives versus memory modules. Select sources by actual class-level labels and provenance, not by an “e-waste” tag alone.

### Kaggle leads

Kaggle search surfaced a “Mobile Phone Dataset” and “Electronics Object Image Dataset | Computer Parts” on a dataset owner's listing, plus a PC-parts notebook that references a dataset. The accessible pages did not provide enough trustworthy per-dataset class/count/license metadata for inclusion in training. The notebook's own Apache 2.0 license does not license its input dataset. These remain leads in `dataset_inventory.csv`, not approved data.

## Model approach

Keep MobileNetV2 as the first reproducible baseline because the existing 192px browser model already uses it and runs locally. Do not raise model size first. First make splits, labels, and evaluation trustworthy; then compare MobileNetV2 with EfficientNetB0 on the same grouped data. A different architecture cannot fix mislabeled or leaking data.

For unknown-object handling, keep the classifier's direct path and evaluate an explicit uncertainty status using class confidence and top-1/top-2 margin, calibrated only on validation data. Include a separate negative set spanning faces, animals, food, books, bottles, furniture, clothes, plants, vehicles, and household objects. Report false acceptance and coverage. Do not use a face detector as a replacement for this evaluation.

For phone/tablet and headphone/earphone separation, collect and review those labels as separate outputs. Avoid drawing conclusions from web images with repeated product-background templates; use grouped source/product splits and a separately collected camera-photo test.

## Data-use notes

- Preserve each source's attribution and license in a per-image/source manifest.
- Do not add images from archives to Git. Keep data outside the web app and public repository unless redistribution is explicitly permitted and necessary.
- Verify whether licenses allow redistribution of both image files and derived weights; keep notices for data and model artifacts.
- Exact duplicate hashes are insufficient for cloned/resized/compressed images. Add perceptual hashes and source/product grouping, then review borderline clusters.
- Keep the frozen test manifest private from training/tuning code once established.

## Papers and references

- [EWasteNet paper (arXiv)](https://arxiv.org/abs/2311.12823) describes an eight-class E-Waste Vision Dataset and reports 96% for its proposed method. It is a useful architecture/data lead, not evidence for EcoMind's target classes or camera performance.
- [Roboflow project dataset card](https://universe.roboflow.com/electronic-waste-detection/e-waste-dataset-r0ojc) includes its class taxonomy, annotations and license.
- [Hugging Face GIZ dataset card](https://huggingface.co/datasets/GIZ/e-waste-dataset-yolo-labels) includes the stated label names and format.
- [ETID-v2 index entry](https://github.com/AgaMiko/waste-datasets-review#readme) reports 14,055 images/23 classes; verify against an exact primary release before use.
