# EcoMind AI

EcoMind helps identify common electronics and plan repair, reuse, or safe recycling. The image stays in the browser. The app runs as a local website and uses a fine-tuned, device-specific image model rather than generic ImageNet label matching.

## Run the app

1. Open a terminal in this folder.
2. Run `python server.py` (or `py server.py` on Windows).
3. Open `http://127.0.0.1:8000`.
4. Allow camera access when you choose **Open camera**. The camera requires localhost or HTTPS.

Python packages and an API key are not needed to run the app. TensorFlow.js and its browser runtime load from jsDelivr on first use; the trained model files are included under `model/tfjs/`.

## Electronics model

The app fine-tunes an ImageNet-pretrained MobileNetV2 on 13 electronics and e-waste classes: battery, cable, charger, game controller, headphones, keyboard, laptop, monitor, mouse, PCB, smartphone, smartwatch, and speaker. It also runs a second, on-device COCO-SSD object detector before classification: a prominent person/face is rejected, while a recognized electronic object is cropped before classification to reduce background influence. Generic detector labels do not block the specialist classifier. Both models run in the browser; photographs are not uploaded. This screen is a face safeguard, not a complete out-of-scope object detector; unfamiliar objects can still be assigned a trained-class match, so confirm the result. Confirm or correct the item before using the plan.

Tablet / smart tab is available as a device choice for tailored advice. The bundled specialist classifier does not yet have a separate tablet class: when the object detector sees a mobile device, the result explicitly asks the user to distinguish phone from tablet. Do not report tablet-specific model accuracy until a representative tablet class has been collected, trained, and evaluated on held-out tablet photos. The trainer can now expand the existing classifier head while copying its existing class weights when a new class folder is added; all old classes still need their labeled training images present during retraining.

## Get a useful action plan

Open **Repair & Care** from the sidebar for the full-size, step-by-step plan. After the scan, tell the app what is wrong, what you have already tried, and whether you see warning signs. It gives item-specific checks for common power, charging, pairing, display, sound, performance, and battery-drain problems, then explains the next option if those checks do not help. The plan has progress tracking, a repair-versus-replacement cost comparison, a copyable support summary, and expandable guides for data safety, battery warnings, and repair decisions. The guidance is generated locally from rules; it is not a live repair diagnosis or a verified local service directory.

If the predicted item is wrong, choose the correct class and select **Use this item type**. You can then download that confirmed photo as a labeled training example. This is opt-in: the photo is not uploaded. Add only examples you have correctly labeled to the corresponding class folder when you next train the model.

The training script makes deterministic, class-stratified splits from original images: 70% train, 15% validation, and 15% test. It excludes pre-augmented copies and removes exact duplicate or ambiguous images before splitting. It reports test accuracy, macro F1, per-class precision/recall, a confusion matrix, and confidence-threshold coverage in `model/training-report.json`. `--class-balance 0.5` moderately increases the training influence of classes with fewer examples, and `--initial-model model/electronics.keras` fine-tunes an existing EcoMind model instead of downloading ImageNet weights again. Keep the same held-out benchmark when comparing models; only replace the shipped model if the comparison supports it.

Current held-out results: **96.3% top-1 accuracy** and **95.2% macro F1** on 1,530 held-out photos. Recall was 96.9% for smartphones, 100% for mice, 96.7% for headphones (including earphones), and 96.4% for laptops in this split. On this same split, the previous model scored 96.1% accuracy and 95.1% macro F1. These are benchmark results; they do not guarantee a correct label for every real-world photo.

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
