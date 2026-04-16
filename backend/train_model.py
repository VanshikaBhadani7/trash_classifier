"""Train and export the MobileNetV2-based Trash Classifier model."""

from __future__ import annotations

import pathlib

import numpy as np
import tensorflow as tf


def main():
    """Prepare datasets, train the model, evaluate it, and export the trained weights."""
    # Set deterministic behavior for reproducibility.
    seed = 123
    np.random.seed(seed)
    tf.random.set_seed(seed)

    img_size = (224, 224)
    batch_size = 32

    project_root = pathlib.Path(__file__).resolve().parents[1]
    data_root = project_root / "dataset"
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset not found: {data_root}")

    # Discover image classes from dataset directory names.
    class_names = sorted([p.name for p in data_root.iterdir() if p.is_dir()])
    print("classes:", class_names)
    if len(class_names) != 6:
        raise ValueError(f"Expected 6 classes from folders, got {len(class_names)}: {class_names}")

    # Collect image file paths and numeric labels.
    image_paths: list[str] = []
    labels: list[int] = []
    for idx, cname in enumerate(class_names):
        for p in (data_root / cname).glob("*.*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                image_paths.append(str(p))
                labels.append(idx)

    image_paths_np = np.array(image_paths)
    labels_np = np.array(labels)
    print("total images:", len(image_paths_np))

    # Stratify the dataset into train/val/test splits per class.
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in range(len(class_names)):
        idxs = np.where(labels_np == c)[0]
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        train_idx.extend(idxs[:n_train])
        val_idx.extend(idxs[n_train : n_train + n_val])
        test_idx.extend(idxs[n_train + n_val :])

    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)
    print("split sizes:", len(train_idx), len(val_idx), len(test_idx))

    def load_image(path, label):
        """Read and decode an image path, then resize and normalize it."""
        bytes_ = tf.io.read_file(path)
        img = tf.io.decode_image(bytes_, channels=3, expand_animations=False)
        img = tf.image.resize(img, img_size, method="bilinear")
        img = tf.cast(img, tf.float32)
        return img, label

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def preprocess_map(x, y):
        """Apply MobileNetV2 input preprocessing to an image batch."""
        return preprocess(x), y

    def make_ds(paths, labs, training: bool):
        """Create a tf.data.Dataset for training or evaluation."""
        ds = tf.data.Dataset.from_tensor_slices((paths, labs))
        if training:
            ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size)
        ds = ds.map(preprocess_map, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_ds(image_paths_np[train_idx], labels_np[train_idx], training=True)
    val_ds = make_ds(image_paths_np[val_idx], labels_np[val_idx], training=False)
    test_ds = make_ds(image_paths_np[test_idx], labels_np[test_idx], training=False)

    # Build the model using MobileNetV2 base and custom output layers.
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=img_size + (3,), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=img_size + (3,))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_acc", patience=3, restore_best_weights=True),
    ]

    print("Stage 1 training...")
    model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks)

    print("Stage 2 fine-tuning...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

    print("Evaluating...")
    test_loss, test_acc = model.evaluate(test_ds)
    print("test_acc:", float(test_acc))

    # Export the trained model to both Keras and SavedModel formats.
    export_dir = project_root / "Trash_classifier" / "saved_models"
    export_dir.mkdir(parents=True, exist_ok=True)

    keras_path = export_dir / "MobileNetV2_6class.keras"
    savedmodel_path = export_dir / "MobileNetV2_6class_savedmodel"

    model.save(keras_path)
    # Keras 3: use `export()` when saving in SavedModel format.
    model.export(savedmodel_path)

    (export_dir / "classes.txt").write_text("\n".join(class_names), encoding="utf-8")

    print("Saved:", keras_path)
    print("SavedModel:", savedmodel_path)


if __name__ == "__main__":
    main()

