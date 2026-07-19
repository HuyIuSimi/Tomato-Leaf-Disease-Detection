# config.py
import os
from dotenv import load_dotenv

load_dotenv()  # đọc biến môi trường từ file .env

CONFIG = {
    # Data
    "data_dir": "data/PlantVillage",
    "img_size": (128, 128),
    "test_size": 0.15,
    "val_size": 0.15,
    "random_state": 42,

    # HOG params
    "hog_pixels_per_cell": (24, 24),  # giam chieu HOG (8,8)->97% vector ap dao color
    "hog_cells_per_block": (2, 2),
    "hog_orientations": 9,

    # LBP params
    "lbp_radius": 3,
    "lbp_n_points": 24,  # 8 * radius

    # Color histogram params
    "color_bins": 32,  # per channel

    # Quick test: chạy thử nhanh để verify pipeline + WandB
    "quick_test": False,         # True = mẫu nhỏ chạy nhanh; False = full dataset
    "quick_per_class": 600,      # số ảnh mỗi lớp khi quick_test
    "quick_img_size": (96, 96),  # ảnh nhỏ hơn cho nhanh

    # ── Pipeline config (main.py đọc từ đây, hạn chế hardcode) ──
    # Tham số tốt nhất mỗi model cho bước so sánh (tìm qua tinh chỉnh)
    "model_params": {
        "svm": {"C": 10, "gamma": "scale"},
        "random_forest": {"n_estimators": 200, "max_depth": 20},
        "knn": {"n_neighbors": 3},
        "logistic_regression": {"C": 0.001},
    },
    # Lưới tinh chỉnh SVM (bước tune)
    "svm_C_grid": [1, 10, 100],
    "svm_gamma_grid": ["scale", 0.001, 0.01, 0.1],
    # Cấu hình CHỐT (bước đánh giá test cuối)
    "final_model": "svm",
    "final_params": {"C": 10, "gamma": 0.01},
    "final_features": {"use_hog": False, "use_lbp": True, "use_color": True},
    # Output + logging
    "out_dir": "results",
    "use_wandb": True,

    # WandB (đọc từ .env)
    "wandb_project": os.getenv("WANDB_PROJECT", "plant-disease-detection"),
    "wandb_entity": os.getenv("WANDB_ENTITY") or None,
}