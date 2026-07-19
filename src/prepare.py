# src/prepare.py
# Load ảnh + chia train/val/test + trích đặc trưng (HOG + LBP + Color).
#
# CACHE: trích đặc trưng 1 lần rồi lưu ra cache/features_<hash>.npz.
# Lần sau (cùng config đặc trưng) đọc thẳng cache, khỏi trích lại -> nhanh.
# Lưu RIÊNG 3 khối hog/lbp/color để ablation gộp tùy ý mà không trích lại.
import os
import hashlib
import numpy as np
from config import CONFIG
from src.dataset import load_dataset, split_dataset
from src.features import extract_components_batch

CACHE_DIR = "cache"


def _cache_key(img_size, max_per_class) -> str:
    """Hash các tham số ảnh hưởng đặc trưng -> đổi config thì cache tự đổi file."""
    parts = [
        CONFIG["data_dir"], str(img_size), str(max_per_class),
        str(CONFIG["hog_pixels_per_cell"]), str(CONFIG["hog_cells_per_block"]),
        str(CONFIG["hog_orientations"]),
        str(CONFIG["lbp_radius"]), str(CONFIG["lbp_n_points"]),
        str(CONFIG["color_bins"]),
        str(CONFIG["test_size"]), str(CONFIG["val_size"]), str(CONFIG["random_state"]),
    ]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def load_components(verbose: bool = True) -> dict:
    """
    Trả về (hoặc đọc từ cache) các KHỐI đặc trưng riêng cho từng split:
    hog_tr/lbp_tr/color_tr/y_tr, ... cho va, te, và class_names.
    Luôn trích cả test để cache đầy đủ, dùng lại được cho evaluate_test.
    """
    quick = CONFIG["quick_test"]
    img_size = CONFIG["quick_img_size"] if quick else CONFIG["img_size"]
    max_per_class = CONFIG["quick_per_class"] if quick else None
    cache_path = os.path.join(CACHE_DIR, f"features_{_cache_key(img_size, max_per_class)}.npz")

    if os.path.exists(cache_path):
        if verbose:
            print(f"CACHE HIT: doc dac trung tu {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    if verbose:
        print(f"CACHE MISS: trich dac trung roi luu vao {cache_path}")
        print(f"MODE: {'QUICK TEST (mau nho)' if quick else 'FULL DATASET'}"
              f" | img_size={img_size} | max_per_class={max_per_class}")

    images, labels, class_names = load_dataset(
        CONFIG["data_dir"], img_size, max_per_class=max_per_class
    )
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_dataset(
        images, labels,
        test_size=CONFIG["test_size"],
        val_size=CONFIG["val_size"],
        random_state=CONFIG["random_state"],
    )

    hog_params = {
        "pixels_per_cell": CONFIG["hog_pixels_per_cell"],
        "cells_per_block": CONFIG["hog_cells_per_block"],
        "orientations": CONFIG["hog_orientations"],
    }
    lbp_params = {"radius": CONFIG["lbp_radius"], "n_points": CONFIG["lbp_n_points"]}

    def comp(imgs, desc):
        return extract_components_batch(imgs, hog_params, lbp_params,
                                        CONFIG["color_bins"], desc=desc)

    hog_tr, lbp_tr, color_tr = comp(X_tr, "Train features")
    hog_va, lbp_va, color_va = comp(X_va, "Val features")
    hog_te, lbp_te, color_te = comp(X_te, "Test features")

    data = {
        "hog_tr": hog_tr, "lbp_tr": lbp_tr, "color_tr": color_tr, "y_tr": y_tr,
        "hog_va": hog_va, "lbp_va": lbp_va, "color_va": color_va, "y_va": y_va,
        "hog_te": hog_te, "lbp_te": lbp_te, "color_te": color_te, "y_te": y_te,
        "class_names": np.array(class_names),
    }
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path, **data)
    if verbose:
        print(f"Da luu cache: {cache_path}")
    return data
