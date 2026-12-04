"""Train and evaluate EcoMind's electronics image classifier.

Usage:
  python train_model.py --data "PATH/TO/Dataset/Original" --output model

Only the dataset's Original images are split into train/validation/test sets.
The dataset's pre-generated Augmented directory is intentionally excluded to
avoid leakage from transformed copies of the same source photos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

SEED = 2026
IMAGE_SIZE = (192, 192)
BATCH_SIZE = 24


ALIASES = {
    "smartphone": "Smartphone", "mobile phone": "Smartphone", "mobile": "Smartphone",
    "tablet": "Tablet", "tablet computer": "Tablet", "smart tablet": "Tablet", "smart tab": "Tablet",
    "game-controller": "Game controller", "game controller": "Game controller",
    "headphone": "Headphones", "headphones": "Headphones",
}


def split_by_class(data_roots, expected_classes, training_only_roots=()):
    grouped = {}
    for data_root in data_roots:
        for folder in data_root.iterdir():
            if not folder.is_dir():
                continue
            key = folder.name.strip().lower().replace("_", " ")
            canonical = ALIASES.get(key, folder.name.replace("-", " ").strip().title())
            grouped.setdefault(canonical, []).append(folder)
    discovered_classes = sorted(grouped)
    classes = list(expected_classes)
    missing = sorted(set(classes) - set(discovered_classes))
    unexpected = sorted(set(discovered_classes) - set(classes))
    if missing or unexpected:
        raise SystemExit(f"Dataset classes must match classification/class_names.json. Missing: {missing}; unexpected: {unexpected}")
    if len(classes) < 2:
        raise SystemExit(f"Expected class folders under {data_root}; found {classes}")
    file_hashes = {}
    hash_labels = {}
    for name in classes:
        files = sorted(p for folder in grouped[name] for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).digest()
            file_hashes[path] = digest
            hash_labels.setdefault(digest, set()).add(name)
    ambiguous = {digest for digest, labels in hash_labels.items() if len(labels) > 1}
    seen, duplicate_removed, ambiguous_removed = set(), 0, 0
    deduplicated = {}
    for name in classes:
        unique = []
        for path in sorted(p for folder in grouped[name] for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}):
            digest = file_hashes[path]
            if digest in ambiguous:
                ambiguous_removed += 1
            elif digest in seen:
                duplicate_removed += 1
            else:
                seen.add(digest)
                unique.append(path)
        deduplicated[name] = unique
    unique_files = {name: paths for name, paths in deduplicated.items()}
    train, validation, test = [], [], []
    counts = {}
    for label, name in enumerate(classes):
        files = unique_files[name]
        random.Random(SEED + label).shuffle(files)
        if len(files) < 10:
            raise SystemExit(f"Too few original images for {name}: {len(files)}")
        n_test = max(1, round(len(files) * .15))
        n_val = max(1, round(len(files) * .15))
        test.extend((str(p), label) for p in files[:n_test])
        validation.extend((str(p), label) for p in files[n_test:n_test+n_val])
        train.extend((str(p), label) for p in files[n_test+n_val:])
        counts[name] = len(files)
    rng = random.Random(SEED)
    for part in (train, validation, test):
        rng.shuffle(part)
    training_only_count = 0
    for data_root in training_only_roots:
        for folder in data_root.iterdir():
            if not folder.is_dir():
                continue
            key = folder.name.strip().lower().replace("_", " ")
            canonical = ALIASES.get(key, folder.name.replace("-", " ").strip().title())
            if canonical not in classes:
                raise SystemExit(f"Training-only examples use unsupported class {folder.name!r} under {data_root}")
            for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}):
                train.append((str(path), classes.index(canonical)))
                training_only_count += 1
    return classes, counts, train, validation, test, {
        "same_class_duplicates_removed": duplicate_removed,
        "cross_class_duplicate_images_removed": ambiguous_removed,
        "training_only_examples": training_only_count,
    }


def make_dataset(rows, training=False, class_weights=None):
    paths = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        image = tf.cast(image, tf.float32)
        if training:
            image = tf.image.random_flip_left_right(image, seed=SEED)
            image = tf.image.random_brightness(image, max_delta=12.0, seed=SEED)
            image = tf.image.random_contrast(image, lower=.85, upper=1.15, seed=SEED)
        if class_weights is not None:
            return image, label, tf.gather(class_weights, label)
        return image, label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def classification_metrics(y_true, y_pred, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual), int(predicted)] += 1
    per_class = {}
    for i, name in enumerate(classes):
        tp = int(matrix[i, i])
        precision = tp / max(1, int(matrix[:, i].sum()))
        recall = tp / max(1, int(matrix[i, :].sum()))
        per_class[name] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-12, precision + recall), "support": int(matrix[i, :].sum())}
    return matrix.tolist(), per_class


def main():
    global IMAGE_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, nargs="+", help="One or more dataset Original folders")
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--class-balance", type=float, default=0.0, help="Weight rare classes by inverse frequency raised to this power (0 disables weighting)")
    parser.add_argument("--initial-model", type=Path, help="Continue training from a compatible saved EcoMind Keras model")
    parser.add_argument("--training-only", type=Path, nargs="*", default=[], help="Labeled image roots added only to training; these examples never enter validation or test")
    parser.add_argument("--class-names", type=Path, default=Path("classification/class_names.json"), help="Canonical ordered class list")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    class_config = json.loads(args.class_names.read_text(encoding="utf-8"))
    expected_classes = class_config.get("classes")
    if not isinstance(expected_classes, list) or len(expected_classes) < 2 or len(set(expected_classes)) != len(expected_classes):
        raise SystemExit(f"{args.class_names} must contain at least two unique ordered class names")
    image_size = class_config.get("imageSize", list(IMAGE_SIZE))
    if not isinstance(image_size, list) or len(image_size) != 2 or any(not isinstance(side, int) or side < 1 for side in image_size):
        raise SystemExit(f"{args.class_names} must define imageSize as two positive integers")
    IMAGE_SIZE = tuple(image_size)
    classes, counts, train_rows, val_rows, test_rows, duplicate_stats = split_by_class([p.resolve() for p in args.data], expected_classes, [p.resolve() for p in args.training_only])
    print(f"Classes: {classes}")
    print(f"Original images: {sum(counts.values())}; train {len(train_rows)}, validation {len(val_rows)}, test {len(test_rows)}")

    new_head = False
    if args.initial_model:
        source_model = tf.keras.models.load_model(args.initial_model, compile=False)
        base = source_model.get_layer("mobilenetv2_1.00_192")
        source_labels = args.initial_model.with_name("labels.json")
        if not source_labels.is_file():
            raise SystemExit(f"Cannot safely remap the initial model classes without {source_labels}")
        old_classes = json.loads(source_labels.read_text(encoding="utf-8"))["classes"]
        if len(old_classes) != source_model.output_shape[-1]:
            raise SystemExit("Initial model labels do not match its output layer")
        if old_classes == classes:
            model = source_model
        else:
            inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
            x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
            x = base(x, training=False)
            x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
            x = tf.keras.layers.Dropout(.3, name="dropout")(x)
            head = tf.keras.layers.Dense(len(classes), activation="softmax", name="device_probabilities")
            outputs = head(x)
            model = tf.keras.Model(inputs, outputs, name="ecomind_electronics")
            old_weights, old_bias = source_model.get_layer("device_probabilities").get_weights()
            new_weights, new_bias = head.get_weights()
            for old_index, class_name in enumerate(old_classes):
                if class_name in classes:
                    new_index = classes.index(class_name)
                    new_weights[:, new_index] = old_weights[:, old_index]
                    new_bias[new_index] = old_bias[old_index]
            head.set_weights([new_weights, new_bias])
            base.trainable = False
            new_head = True
    else:
        base = tf.keras.applications.MobileNetV2(input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet")
        base.trainable = False
        inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        x = base(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(.3)(x)
        outputs = tf.keras.layers.Dense(len(classes), activation="softmax", name="device_probabilities")(x)
        model = tf.keras.Model(inputs, outputs, name="ecomind_electronics")
    train_counts = np.bincount([label for _, label in train_rows], minlength=len(classes))
    class_weights = None
    if args.class_balance > 0:
        class_weights = (len(train_rows) / (len(classes) * train_counts)) ** args.class_balance
        class_weights = class_weights / class_weights.mean()
        class_weights = tf.constant(class_weights, dtype=tf.float32)
    train_ds = make_dataset(train_rows, training=True, class_weights=class_weights)
    val_ds = make_dataset(val_rows)
    test_ds = make_dataset(test_rows)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.output / "best.keras", monitor="val_accuracy", save_best_only=True),
    ]
    if not args.initial_model or new_head:
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=callbacks, shuffle=False)

    # Fine-tune the top feature layers at a much smaller learning rate.
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks, shuffle=False)
    model = tf.keras.models.load_model(args.output / "best.keras")

    y_true, probabilities = [], []
    for images, labels in test_ds:
        probabilities.extend(model.predict(images, verbose=0))
        y_true.extend(labels.numpy().tolist())
    probs = np.asarray(probabilities)
    predicted = probs.argmax(axis=1)
    matrix, per_class = classification_metrics(y_true, predicted, classes)
    top1 = float(np.mean(predicted == np.asarray(y_true)))
    # Conservative operating threshold: select the lowest validation confidence
    # threshold whose accepted predictions are at least 90% correct, if attainable.
    val_true, val_probs = [], []
    for images, labels in val_ds:
        val_probs.extend(model.predict(images, verbose=0))
        val_true.extend(labels.numpy().tolist())
    val_probs = np.asarray(val_probs)
    val_pred = val_probs.argmax(axis=1)
    val_conf = val_probs.max(axis=1)
    threshold = .55
    for candidate in np.arange(.50, .96, .01):
        accepted = val_conf >= candidate
        if accepted.any() and np.mean(val_pred[accepted] == np.asarray(val_true)[accepted]) >= .90:
            threshold = float(candidate)
            break
    val_accepted = val_conf >= threshold
    accepted = probs.max(axis=1) >= threshold
    report = {
        "dataset": "Electronic Accessories Classification Dataset and E-Tadweer Image Dataset; original images only, plus explicitly labeled training-only examples when supplied",
        "seed": SEED,
        "class_balance_exponent": args.class_balance,
        "continued_from_existing_model": bool(args.initial_model),
        "image_size": list(IMAGE_SIZE),
        "classes": classes,
        "source_counts": counts,
        "duplicate_images_removed_before_split": duplicate_stats,
        "split": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "test_accuracy": top1,
        "test_macro_f1": float(np.mean([m["f1"] for m in per_class.values()])),
        "test_confusion_matrix": matrix,
        "test_per_class": per_class,
        "minimum_confidence": threshold,
        "confidence_target_accuracy": .90,
        "validation_coverage_at_threshold": float(val_accepted.mean()),
        "test_coverage_at_threshold": float(accepted.mean()),
        "accepted_test_accuracy_at_threshold": float(np.mean(predicted[accepted] == np.asarray(y_true)[accepted])) if accepted.any() else None,
    }
    model.save(args.output / "electronics.keras")
    (args.output / "labels.json").write_text(json.dumps({"classes": classes, "minimumConfidence": threshold, "imageSize": list(IMAGE_SIZE)}, indent=2), encoding="utf-8")
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("test_accuracy", "test_macro_f1", "minimum_confidence", "validation_coverage_at_threshold")}, indent=2))


if __name__ == "__main__":
    main()
