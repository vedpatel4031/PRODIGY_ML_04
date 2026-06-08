# ============================================================
# Data Preprocessing & Loading
# File: src/data_loader.py
# ============================================================

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── CONFIG ──────────────────────────────────────────────────
DATASET_PATH = r"F:\PRODIGY\prodigy_ml_04\dataset\leapGestRecog\leapGestRecog"
IMG_SIZE     = (64, 64)
TEST_SIZE    = 0.15
VAL_SIZE     = 0.15
RANDOM_SEED  = 42


def load_dataset(dataset_path=DATASET_PATH, img_size=IMG_SIZE):
    """
    Walk through all subject/gesture folders,
    load every PNG as a grayscale array, record its label.

    Returns
    -------
    images : np.ndarray  shape (N, H, W, 1)  float32 in [0,1]
    labels : np.ndarray  shape (N,)           string labels
    """
    images, labels = [], []

    for subject in sorted(os.listdir(dataset_path)):
        subject_path = os.path.join(dataset_path, subject)
        if not os.path.isdir(subject_path):
            continue

        for gesture_dir in sorted(os.listdir(subject_path)):
            gesture_path = os.path.join(subject_path, gesture_dir)
            if not os.path.isdir(gesture_path):
                continue

            # Clean label: "01_palm" → "palm"
            label = gesture_dir.split("_", 1)[1]

            for fname in os.listdir(gesture_path):
                if not fname.endswith(".png"):
                    continue
                img_path = os.path.join(gesture_path, fname)
                try:
                    img = (
                        Image.open(img_path)
                             .convert("L")        # grayscale
                             .resize(img_size)    # 64×64
                    )
                    arr = np.array(img, dtype=np.float32) / 255.0
                    images.append(arr)
                    labels.append(label)
                except Exception as e:
                    print(f"  Warning: Skipping {img_path}: {e}")

    images = np.array(images)[..., np.newaxis]  # → (N, 64, 64, 1)
    labels = np.array(labels)
    print(f"Loaded {len(images)} images | {len(np.unique(labels))} classes")
    return images, labels


def preprocess(images, labels):
    """
    Encode labels → integers → one-hot.
    Split into train / validation / test sets.

    Returns
    -------
    splits      : dict  X_train, X_val, X_test, y_train, y_val, y_test
    le          : fitted LabelEncoder
    class_names : list of string class names
    num_classes : int
    """
    # ── Label encoding ──────────────────────────────────────
    le = LabelEncoder()
    labels_int  = le.fit_transform(labels)
    class_names = list(le.classes_)
    num_classes = len(class_names)
    labels_cat  = to_categorical(labels_int, num_classes)

    # ── Train / test split ──────────────────────────────────
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        images, labels_cat,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels_int
    )

    stratify_tv = np.argmax(y_train_val, axis=1)

    # ── Train / validation split ────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=stratify_tv
    )

    print(f"Train   : {X_train.shape[0]} images")
    print(f"Val     : {X_val.shape[0]}   images")
    print(f"Test    : {X_test.shape[0]}  images")
    print(f"Classes : {class_names}")

    splits = dict(
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test,
    )
    return splits, le, class_names, num_classes


def get_augmented_generator(X_train, y_train, batch_size=32):
    """
    Returns a Keras ImageDataGenerator that yields augmented batches.
    Augmentations:
      - Rotation ±15°
      - Width/height shift ±10%
      - Horizontal flip
      - Zoom ±10%
    """
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        horizontal_flip=True,
        zoom_range=0.10,
    )
    datagen.fit(X_train)
    return datagen.flow(X_train, y_train, batch_size=batch_size)
