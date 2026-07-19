# src/dataset.py
import os
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import cv2
from tqdm import tqdm


def load_dataset(data_dir: str, img_size: tuple, max_per_class: int = None) -> tuple:
    """
    Load tất cả ảnh từ thư mục, mỗi subfolder = 1 class.
    max_per_class: nếu set, chỉ lấy tối đa N ảnh/lớp (dùng cho quick test).
    Returns: (images, labels, class_names)
        - images: np.array shape (N, H, W, 3), dtype uint8
        - labels: np.array shape (N,), dtype int
        - class_names: list[str]
    """
    data_dir = Path(data_dir)
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    print(f"Found {len(class_names)} classes: {class_names}")

    images, labels = [], []

    for class_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        # Windows khong phan biet hoa thuong nen glob("*.jpg") va glob("*.JPG")
        # se khop cung mot file -> dem trung. Duyet 1 lan va loc theo duoi file.
        img_paths = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".png")
        )

        if max_per_class is not None:
            img_paths = img_paths[:max_per_class]

        print(f"  [{class_idx}] {class_name}: {len(img_paths)} images")

        for img_path in tqdm(img_paths, desc=class_name, leave=False):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, img_size)
            images.append(img)
            labels.append(class_idx)

    images = np.array(images, dtype=np.uint8)
    labels = np.array(labels, dtype=int)

    print(f"\nTotal: {len(images)} images, {len(class_names)} classes")
    return images, labels, class_names


def split_dataset(images: np.ndarray, labels: np.ndarray,
                  test_size: float = 0.15, val_size: float = 0.15,
                  random_state: int = 42) -> tuple:
    """
    Stratified split: train / val / test
    val_size là tỷ lệ của toàn bộ data (không phải của train).
    """
    # Tách test trước
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        images, labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )

    # Tách val từ trainval
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_ratio,
        stratify=y_trainval,
        random_state=random_state
    )

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test