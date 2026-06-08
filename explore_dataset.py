# ============================================================
# Dataset Exploration
# File: explore_dataset.py
# Run: python explore_dataset.py
# Expected output: class names, image counts, sample grid, bar chart
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict

# ── CONFIG ──────────────────────────────────────────────────
DATASET_PATH = r"F:\PRODIGY\prodigy_ml_04\dataset\leapGestRecog\leapGestRecog"
IMG_SIZE     = (64, 64)

os.makedirs("outputs", exist_ok=True)

# ── STEP 1: Discover gesture classes ────────────────────────
subject_0    = os.path.join(DATASET_PATH, "00")
gesture_dirs = sorted([
    d for d in os.listdir(subject_0)
    if os.path.isdir(os.path.join(subject_0, d))
])

# Strip leading index: "01_palm" → "palm"
class_names = [g.split("_", 1)[1] for g in gesture_dirs]
print(f"Number of gesture classes : {len(class_names)}")
print(f"Class names               : {class_names}")

# ── STEP 2: Count images per class across ALL subjects ──────
class_counts = defaultdict(int)

for subject in os.listdir(DATASET_PATH):
    subject_path = os.path.join(DATASET_PATH, subject)
    if not os.path.isdir(subject_path):
        continue
    for gesture_dir in os.listdir(subject_path):
        gesture_path = os.path.join(subject_path, gesture_dir)
        if os.path.isdir(gesture_path):
            label = gesture_dir.split("_", 1)[1]
            count = len([f for f in os.listdir(gesture_path) if f.endswith(".png")])
            class_counts[label] += count

print("\nImages per class:")
total = 0
for cls, cnt in sorted(class_counts.items()):
    print(f"  {cls:<15} : {cnt}")
    total += cnt
print(f"\nTotal images: {total}")

# ── STEP 3: Display one sample image per class ──────────────
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle("Sample Images — One per Gesture Class", fontsize=14)

for idx, (gesture_dir, class_name) in enumerate(zip(gesture_dirs, class_names)):
    folder        = os.path.join(subject_0, gesture_dir)
    first_img     = sorted(os.listdir(folder))[0]
    img           = Image.open(os.path.join(folder, first_img)).convert("L")
    img_resized   = img.resize(IMG_SIZE)

    ax = axes[idx // 5][idx % 5]
    ax.imshow(img_resized, cmap="gray")
    ax.set_title(class_name, fontsize=11)
    ax.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_images.png", dpi=150)
plt.show()
print("Saved → outputs/sample_images.png")

# ── STEP 4: Class distribution bar chart ─────────────────────
plt.figure(figsize=(10, 5))
plt.bar(class_counts.keys(), class_counts.values(),
        color="steelblue", edgecolor="black")
plt.title("Image Count per Gesture Class")
plt.xlabel("Gesture")
plt.ylabel("Number of Images")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=150)
plt.show()
print("Saved → outputs/class_distribution.png")
