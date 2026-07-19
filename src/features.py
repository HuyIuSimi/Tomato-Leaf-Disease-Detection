# src/features.py
import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern
from tqdm import tqdm


# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────

def preprocess(img: np.ndarray) -> dict:
    """
    Input:  img RGB uint8 (H, W, 3)
    Output: dict với các dạng ảnh cần thiết
    """
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # CLAHE trên grayscale — tăng contrast vùng bệnh
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # HSV để extract color histogram
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    return {"gray": gray, "gray_clahe": gray_clahe, "hsv": hsv}


# ──────────────────────────────────────────────
# HOG Feature
# ──────────────────────────────────────────────

def extract_hog(gray: np.ndarray,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                orientations=9) -> np.ndarray:
    """
    HOG = Histogram of Oriented Gradients
    Capture shape và edge của vùng đốm bệnh.
    Input:  grayscale image
    Output: 1D feature vector
    """
    feat = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm='L2-Hys',
        feature_vector=True
    )
    return feat  # shape: (1764,) với 128x128 ảnh, params trên


# ──────────────────────────────────────────────
# LBP Feature
# ──────────────────────────────────────────────

def extract_lbp(gray: np.ndarray,
                radius: int = 3,
                n_points: int = 24) -> np.ndarray:
    """
    LBP = Local Binary Pattern
    Capture texture của bề mặt lá (mịn vs sần sùi vs có đốm).
    Input:  grayscale image
    Output: normalized histogram (1D vector)
    """
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')

    # Số bins = n_points + 2 (uniform LBP)
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp.ravel(),
                           bins=n_bins,
                           range=(0, n_bins),
                           density=True)
    return hist  # shape: (26,) với n_points=24


# ──────────────────────────────────────────────
# Color Histogram Feature (HSV)
# ──────────────────────────────────────────────

def extract_color_hist(hsv: np.ndarray, bins: int = 32) -> np.ndarray:
    """
    Color Histogram trên không gian HSV.
    Capture màu sắc đặc trưng của từng loại bệnh:
      - Vàng/cam: Early Blight
      - Nâu tối: Late Blight
      - Trắng/xám: Powdery mildew
    Input:  HSV image
    Output: concatenated histogram 3 channels (1D vector)
    """
    hists = []
    ranges = [(0, 180), (0, 256), (0, 256)]  # H, S, V ranges in OpenCV

    for ch in range(3):
        hist = cv2.calcHist([hsv], [ch], None, [bins], ranges[ch])
        hist = hist.flatten()
        hist = hist / (hist.sum() + 1e-7)  # normalize
        hists.append(hist)

    return np.concatenate(hists)  # shape: (96,) với bins=32


# ──────────────────────────────────────────────
# Feature extraction (theo khối, để cache và ablation)
# ──────────────────────────────────────────────

def extract_components_batch(images: np.ndarray,
                            hog_params=None, lbp_params=None, color_bins=32,
                            desc="Extracting features") -> tuple:
    """
    Trích RIÊNG 3 khối HOG / LBP / Color (preprocess 1 lần mỗi ảnh).
    Dùng cho cache (gộp lại tùy use_*) và cho ablation đặc trưng.
    Returns: (hog, lbp, color) - mỗi cái là np.array (N, dim_khoi).
    """
    if hog_params is None:
        hog_params = {}
    if lbp_params is None:
        lbp_params = {}

    hog_f, lbp_f, color_f = [], [], []
    for img in tqdm(images, desc=desc):
        proc = preprocess(img)
        hog_f.append(extract_hog(proc["gray_clahe"], **hog_params))
        lbp_f.append(extract_lbp(proc["gray_clahe"], **lbp_params))
        color_f.append(extract_color_hist(proc["hsv"], bins=color_bins))
    return np.array(hog_f), np.array(lbp_f), np.array(color_f)