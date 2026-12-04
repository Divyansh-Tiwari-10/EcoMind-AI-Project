# EcoMind AI

An e-waste identification and personal recovery assistant prototype based on the shared project brief.

## Run it

1. Install Python 3 if it is not already installed.
2. Open a terminal in this folder and run `python server.py` (Windows may use `py server.py`).
3. Open `http://127.0.0.1:8000` in a modern browser.
4. Keep an internet connection on for the first load. TensorFlow.js, MobileNet, and the pretrained vision weights are loaded from public CDNs.

No API key or Python packages are needed. The image is classified in the browser and is not sent to the server. Your saved device shelf is stored in the browser's local storage.

## What works

- Pretrained MobileNet image classification with a confidence score and user correction.
- Live camera preview with on-device predictions and still-frame capture. Camera permission is requested only after selecting **Open camera**; localhost or HTTPS is required.
- Recommendations based on the confirmed item, user-selected condition, age, and goal.
- Explicit swollen-battery safety guidance.
- Alternative visual matches, a guided handoff checklist, and a locally saved device shelf with progress filters.
- An in-app Eco Coach for contextual safety, repair, recycling, and data transfer guidance.

## Model limits

The bundled MobileNet model is pretrained on general images, not on an e-waste dataset. It can recognize some familiar electronics, but its result is only a visual hint and may be wrong. Confirm or correct the category before using the advice. A photo cannot tell whether a device powers on or reveal internal damage. This prototype does not provide verified recycler listings, legal compliance advice, or measured carbon savings.

To make this a research-grade e-waste classifier, gather a licensed, representative dataset with consent and clear class labels, then fine-tune and evaluate a dedicated model. Record per-class precision, recall, F1, and a confusion matrix before presenting model performance. Keep user-confirmed functionality and safety checks separate from image predictions.
