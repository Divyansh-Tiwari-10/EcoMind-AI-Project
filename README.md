# EcoMind AI

EcoMind helps identify common electronics and plan repair, reuse, or safe recycling. The image stays in the browser. The app runs as a local website and uses a fine-tuned, device-specific image model rather than generic ImageNet label matching.

## Run the app

1. Open a terminal in this folder.
2. Run `python server.py` (or `py server.py` on Windows).
3. Open `http://127.0.0.1:8000`.
4. Allow camera access when you choose **Open camera**. The camera requires localhost or HTTPS.

Python packages and an API key are not needed to run the app. TensorFlow.js and its browser runtime load from jsDelivr on first use; the trained model files are included under `model/tfjs/`.

## Electronics model

The app fine-tunes an ImageNet-pretrained MobileNetV2 on 13 electronics and e-waste classes: battery, cable, charger, game controller, headphones, keyboard, laptop, monitor, mouse, PCB, smartphone, smartwatch, and speaker. It shows the most likely classes and abstains with “Not sure yet” below the confidence threshold measured on validation data. Confirm or correct the item before using the plan.

The training script makes deterministic, class-stratified splits from original images: 70% train, 15% validation, and 15% test. It excludes pre-augmented copies. The reported test score is calculated on 1,520 unique held-out photos after removing 23 exact duplicates that appeared across the original splits. The script now hashes and removes exact duplicates before future splits. It reports test accuracy, macro F1, per-class precision/recall, a confusion matrix, and confidence-threshold coverage in `model/training-report.json`.

Current held-out results: **94.7% top-1 accuracy** and **93.0% macro F1**. Recall was 93.9% for smartphones, 98.7% for mice, and 94.9% for headphones (including earphones) in this test split.

## Re-train

Install Python 3.13 and TensorFlow, and download/extract the datasets from the links below. Both published archives are nested ZIPs. Pass the first dataset's `Original` directory and the extracted ETID class-folder directory to the trainer:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-training.txt
python train_model.py --data "PATH\Electronic Accessories...\Original" "PATH\E-Tadweer Image Dataset (ETID)" --output model
```

To regenerate the browser model after training, install TensorFlow.js conversion dependencies and run:

```powershell
python -m pip install tensorflowjs==4.22.0 --no-deps
python -m pip install tf-keras==2.20.1 tensorflow-hub jax jaxlib "setuptools<81"
python export_tfjs.py --model model\electronics.keras --labels model\labels.json --output model\tfjs
```

The training data and large source archives are not included in the Git repository. Download them from the cited dataset records and keep their attribution with any redistributed model or data-derived work.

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
