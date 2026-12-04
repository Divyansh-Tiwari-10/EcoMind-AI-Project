# EcoMind AI

EcoMind helps identify common electronics and plan repair, reuse, or safe recycling. The image stays in the browser. The app runs as a local website and uses a fine-tuned, device-specific image model rather than generic ImageNet label matching.

## Run the app

The public site is published from the `main` branch root at [https://divyansh-tiwari-10.github.io/EcoMind-AI/](https://divyansh-tiwari-10.github.io/EcoMind-AI/). The `.nojekyll` file tells GitHub Pages to serve the static app files directly.

For local use on Windows, double-click [`start_ecomind.bat`](start_ecomind.bat). It starts the local server and opens the website automatically. The server tries ports 8000, 8001, 8080, 8081, then 8765, so use the URL printed in the terminal if port 8000 is busy. Keep the terminal window open while using the app; press **Ctrl+C** in it to stop the server.

You can also open a terminal in this folder and run `python server.py`. Allow camera access when you choose **Open camera**. The camera requires localhost or HTTPS.

Python packages and an API key are not needed to run the app. TensorFlow.js and its browser runtime load from jsDelivr on first use; the trained model files are included under `model/tfjs/`.

## Electronics model

The app fine-tunes an ImageNet-pretrained MobileNetV2 on 13 electronics and e-waste classes: battery, cable, charger, game controller, headphones, keyboard, laptop, monitor, mouse, PCB, smartphone, smartwatch, and speaker. Every image goes directly to the electronics classifier; no pre-filter blocks predictions or changes the image crop. Inference stays in the browser and photos are not uploaded. Since the classifier always chooses among its trained classes, unfamiliar objects can still resemble a device, so confirm the label before using the plan.

Tablet / smart tab is available as a device choice for tailored advice. The bundled specialist classifier does not yet have a separate tablet class and groups phones and tablets together. The result now calls out that ambiguity so you can correct the label. Do not report tablet-specific model accuracy until a representative tablet class has been collected, trained, and evaluated on held-out tablet photos. The trainer can expand the existing classifier head while copying its existing class weights when a new class folder is added; all old classes still need their labeled training images present during retraining.

## Get a useful action plan

Open **Repair & Care** from the sidebar for the full-size, step-by-step plan. After the scan, tell the app what is wrong, what you have already tried, and whether you see warning signs. It gives item-specific checks for common power, charging, pairing, display, sound, performance, and battery-drain problems, then explains the next option if those checks do not help. The plan has progress tracking, a repair-versus-replacement cost comparison, a copyable support summary, and expandable guides for data safety, battery warnings, and repair decisions. The guidance is generated locally from rules; it is not a live repair diagnosis or a verified local service directory.

If the predicted item is wrong, choose the correct class and select **Use this item type**. You can then download that confirmed photo as a labeled training example. This is opt-in: the photo is not uploaded. Add only examples you have correctly labeled to the corresponding class folder when you next train the model.

The training script uses the ordered class list in `classification/class_names.json` and makes deterministic, class-stratified splits from original images: 70% train, 15% validation, and 15% test. It excludes pre-augmented copies and removes exact duplicate or ambiguous images before splitting. It reports test accuracy, macro F1, per-class precision/recall, a confusion matrix, and confidence-threshold coverage in `model/training-report.json`. `--class-balance 0.5` moderately increases the training influence of classes with fewer examples, and `--initial-model model/electronics.keras` fine-tunes an existing EcoMind model instead of downloading ImageNet weights again. The exporter and browser check that their class order matches the canonical list. Before adding a class, update the manifest and collect reviewed images for every active class.

The bundled model now includes one user-confirmed, training-only mouse example and uses a weighted full-frame/center-crop ensemble so a small object is less likely to be overwhelmed by background or a person's face. That one correction is kept out of validation and test data. The current report records **96.8% top-1 accuracy** and **95.7% macro F1** on the same 1,530-image random holdout, a small improvement over the previous checkpoint. This targeted example is not enough to guarantee recognition of every mouse or make a broad real-world accuracy claim. The benchmark removes exact duplicates but does not group near-duplicates or images by source/product; re-evaluate on source/product-grouped data before treating it as representative. The model covers 13 known classes and has no measured unknown-object false-acceptance score. Tablets are not a separate class, and earphones are merged with headphones.

## Re-train

Install Python 3.13 and TensorFlow, and download/extract the datasets from the links below. Both published archives are nested ZIPs. Pass the first dataset's `Original` directory and the extracted ETID class-folder directory to the trainer:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-training.txt
python train_model.py --data "PATH\Electronic Accessories...\Original" "PATH\E-Tadweer Image Dataset (ETID)" --output model
```

To continue from the included model using moderate class balancing (for example, to add your own accurately labeled examples):

```powershell
python train_model.py --data "PATH\Electronic Accessories...\Original" "PATH\E-Tadweer Image Dataset (ETID)" --output model --initial-model model\electronics.keras --head-epochs 0 --fine-tune-epochs 8 --class-balance 0.5
```

To add correctly labeled examples without letting them leak into validation or test metrics, pass their class-folder root with `--training-only "PATH\confirmed-examples"`.

To regenerate the browser model after training, install TensorFlow.js conversion dependencies and run:

```powershell
python -m pip install tensorflowjs==4.22.0 --no-deps
python -m pip install tf-keras==2.20.1 tensorflow-hub jax jaxlib "setuptools<81"
python export_tfjs.py --model model\electronics.keras --labels model\labels.json --output model\tfjs\mouse-correction
Copy-Item model\training-report.json model\tfjs\mouse-correction\training-report.json
```

The training data and large source archives are not included in the Git repository. Download them from the cited dataset records and keep their attribution with any redistributed model or data-derived work.

## Classification redevelopment

The source audit, the 24-class target taxonomy, dataset research, and phased implementation tracker are in [`classification/`](classification/AUDIT_REPORT.md). Training archives and the personal correction photo are intentionally excluded from Git. The browser-ready model and its report are included under `model/tfjs/mouse-correction/` and are loaded directly by the app.

## Training data and attribution

- Aziz, Zisan Md Abdul; Sohag, Md; Mojumdar, Mayen Uddin (2024), [Electronic Accessories Classification Dataset](https://data.mendeley.com/datasets/9njzry9f6m/1), Mendeley Data, V1, DOI: 10.17632/9njzry9f6m.1. It has 4,027 original images across charger, game controller, headphone, keyboard, laptop, monitor, mouse, smartphone, smartwatch, and speaker classes. Licensed CC BY 4.0.
- Sayed, Aya; Hossen, Md Mosarrof; Jano, Tala; Hamila, Ridha; Bensaali, Faycal; Touati, Farid; Varlamis, Iraklis (2026), [E-Tadweer Image Dataset (ETID)](https://data.mendeley.com/datasets/bndsgcspbx/1), Mendeley Data, V1, DOI: 10.17632/bndsgcspbx.1. It has 6,269 images across battery, cable, keyboard, laptop, mobile phone, mouse, and PCB classes. Licensed CC BY 4.0.

The benchmark is a useful starting point, not a guarantee for every phone model, earbud design, background, or camera. Real-world results can differ from the held-out dataset score. A photo also cannot tell whether a device works, verify battery condition, or show hidden damage. Keep the user's category confirmation and battery-safety guidance in place.

## Other features

- Live camera scan, photo upload, and confidence-ranked alternatives.
- Recommendations based on confirmed item type, condition, age, and priority.
- Swollen-battery safety guidance, repair/reuse/recycling actions, and a handoff checklist.
- A locally saved device shelf and an offline rules-based Eco Coach.

There is no verified live recycler directory or claim of measured carbon savings.
