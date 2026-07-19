# predict.py - DEMO: du doan benh cho anh la ca chua moi.
#
# Train model chot (SVM lbp+color) tu cache roi du doan tung anh trong 1 thu muc.
# Neu ten thu muc cha = ten lop (vd Bacterial_spot/...), se in ca do chinh xac.
#
# Chay:  python predict.py <thu_muc_anh>
#        python predict.py demo_images
import os
import sys
import glob
import numpy as np
import cv2
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from config import CONFIG
from src.prepare import load_components
from src.train import get_model
from src.features import preprocess, extract_lbp, extract_color_hist

IMG_DIR = sys.argv[1] if len(sys.argv) > 1 else "demo_images"

# ── 1. Train model chot tu cache (dac trung chot trong config) ──
FF = CONFIG["final_features"]
blocks = [n for n, use in zip(("hog", "lbp", "color"),
          (FF["use_hog"], FF["use_lbp"], FF["use_color"])) if use]
c = load_components()
class_names = [str(x) for x in c["class_names"]]


def combine(split):
    return np.concatenate([c[f"{b}_{split}"] for b in blocks], axis=1)


X_fit = np.concatenate([combine("tr"), combine("va")])
y_fit = np.concatenate([c["y_tr"], c["y_va"]])
model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", get_model(CONFIG["final_model"], **CONFIG["final_params"])),
])
print(f"Training model chot ({CONFIG['final_model']}, {'+'.join(blocks)}) ...")
model.fit(X_fit, y_fit)


# ── 2. Trich dac trung 1 anh (giong het luc train) ──
lbp_params = {"radius": CONFIG["lbp_radius"], "n_points": CONFIG["lbp_n_points"]}


def featurize(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, CONFIG["img_size"])
    proc = preprocess(img)
    parts = []
    if FF["use_hog"]:
        from src.features import extract_hog
        hog_params = {"pixels_per_cell": CONFIG["hog_pixels_per_cell"],
                      "cells_per_block": CONFIG["hog_cells_per_block"],
                      "orientations": CONFIG["hog_orientations"]}
        parts.append(extract_hog(proc["gray_clahe"], **hog_params))
    if FF["use_lbp"]:
        parts.append(extract_lbp(proc["gray_clahe"], **lbp_params))
    if FF["use_color"]:
        parts.append(extract_color_hist(proc["hsv"], bins=CONFIG["color_bins"]))
    return np.concatenate(parts)


def clean(name):  # ten hien thi gon: bo tien to Tomato
    return name.split("___")[-1].removeprefix("Tomato_")


def norm(name):  # chuan hoa de so khop (bo Tomato/dau gach/hoa thuong)
    s = name.split("___")[-1].lower().replace("tomato_", "").replace("tomato", "")
    return s.strip("_").replace("__", "_")


# ── 3. Du doan cho moi anh trong thu muc (loc trung path) ──
exts = ("*.jpg", "*.jpeg", "*.png")
paths, seen = [], set()
for e in exts:
    for p in glob.glob(os.path.join(IMG_DIR, "**", e), recursive=True):
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            paths.append(p)
paths.sort()
if not paths:
    print(f"Khong tim thay anh trong '{IMG_DIR}'")
    sys.exit(1)

print(f"\nDu doan {len(paths)} anh trong '{IMG_DIR}':\n")
print(f"{'file':<28}{'du doan':<26}{'that':<26}{''}")
print("-" * 84)
n_correct, n_labeled = 0, 0
for p in paths:
    x = featurize(p)
    if x is None:
        continue
    pred_idx = model.predict(x.reshape(1, -1))[0]
    pred = class_names[pred_idx]
    truth_dir = os.path.basename(os.path.dirname(p))  # ten thu muc cha
    fname = os.path.basename(p)
    has_truth = any(norm(truth_dir) == norm(cn) for cn in class_names)
    mark = ""
    if has_truth:
        n_labeled += 1
        ok = norm(pred) == norm(truth_dir)
        n_correct += ok
        mark = "OK" if ok else "SAI"
    print(f"{fname:<28}{clean(pred):<26}{clean(truth_dir) if has_truth else '-':<26}{mark}")

if n_labeled:
    print("-" * 84)
    print(f"Do chinh xac tren {n_labeled} anh co nhan: "
          f"{n_correct}/{n_labeled} = {n_correct / n_labeled:.2%}")
