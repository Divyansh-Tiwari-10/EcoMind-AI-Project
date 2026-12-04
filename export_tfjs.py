"""Convert the trained Keras classifier to a browser-loadable TF.js model.

The Python tensorflowjs package currently lists TensorFlow Decision Forests as
a mandatory dependency even though this Keras model does not use it. This
exporter supplies a temporary import stub for that unused optional branch.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import tensorflow as tf
import tf_keras


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("model/electronics.keras"))
    parser.add_argument("--labels", type=Path, default=Path("model/labels.json"))
    parser.add_argument("--class-names", type=Path, default=Path("classification/class_names.json"), help="Canonical ordered class list")
    parser.add_argument("--output", type=Path, default=Path("model/tfjs"))
    args = parser.parse_args()
    class_config = json.loads(args.class_names.read_text(encoding="utf-8"))
    classes = class_config["classes"]
    image_size = tuple(class_config.get("imageSize", [192, 192]))
    if len(image_size) != 2 or any(not isinstance(side, int) or side < 1 for side in image_size):
        raise ValueError(f"{args.class_names} must define imageSize as two positive integers")
    # This import is only used if the model contains TFDF-specific custom ops.
    sys.modules.setdefault("tensorflow_decision_forests", types.ModuleType("tensorflow_decision_forests"))
    from tensorflowjs.converters.keras_h5_conversion import save_keras_model

    source = tf.keras.models.load_model(args.model)
    if source.output_shape[-1] != len(classes):
        raise ValueError(f"Model has {source.output_shape[-1]} outputs but {args.class_names} lists {len(classes)} classes")
    if tuple(source.input_shape[1:]) != (*image_size, 3):
        raise ValueError(f"Model input {source.input_shape[1:]} does not match configured size {(*image_size, 3)}")
    label_config = json.loads(args.labels.read_text(encoding="utf-8"))
    if label_config.get("classes") != classes:
        raise ValueError("Model label order does not match the canonical class list")
    source_backbone = source.get_layer("mobilenetv2_1.00_192")
    backbone = tf_keras.applications.MobileNetV2(
        input_shape=(*image_size, 3), include_top=False, weights=None
    )
    backbone.set_weights(source_backbone.get_weights())
    inputs = tf_keras.Input(shape=(*image_size, 3), name="image")
    x = tf_keras.layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_preprocess")(inputs)
    x = backbone(x, training=False)
    x = tf_keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = tf_keras.layers.Dropout(.3, name="dropout")(x)
    classifier = tf_keras.layers.Dense(len(classes), activation="softmax", name="device_probabilities")
    outputs = classifier(x)
    classifier.set_weights(source.get_layer("device_probabilities").get_weights())
    model = tf_keras.Model(inputs, outputs, name="ecomind_electronics")
    probe = tf.random.uniform((1, *image_size, 3), maxval=255, dtype=tf.float32)
    difference = tf.reduce_max(tf.abs(source(probe, training=False) - model(probe, training=False))).numpy()
    if difference > 1e-4:
        raise RuntimeError(f"Keras 2 export wrapper changed predictions (max difference {difference})")
    save_keras_model(model, str(args.output), weight_shard_size_bytes=4 * 1024 * 1024)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "labels.json").write_text(args.labels.read_text(encoding="utf-8"), encoding="utf-8")
    topology = json.loads((args.output / "model.json").read_text(encoding="utf-8"))
    model_config = topology["modelTopology"].get("model_config", {}).get("config", {})
    print(f"Exported {model_config.get('name', 'electronics classifier')} to {args.output}; max output difference {difference:.2g}")


if __name__ == "__main__":
    main()
