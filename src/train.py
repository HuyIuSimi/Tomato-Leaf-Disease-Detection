# src/train.py
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression


def get_model(model_name: str, **kwargs):
    """Factory function trả về model theo tên."""
    models = {
        "svm": SVC(
            kernel=kwargs.get("kernel", "rbf"),
            C=kwargs.get("C", 10),
            gamma=kwargs.get("gamma", "scale"),
            # probability=True bật Platt scaling (CV nội bộ) -> rất chậm.
            # Ta chỉ cần predict để tính acc/f1 nên mặc định tắt cho nhanh.
            probability=kwargs.get("probability", False),
            class_weight=kwargs.get("class_weight", None),
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", None),
            class_weight=kwargs.get("class_weight", None),
            random_state=42,
            n_jobs=-1
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=kwargs.get("n_neighbors", 5),
            metric=kwargs.get("metric", "euclidean"),
            n_jobs=-1
        ),
        "logistic_regression": LogisticRegression(
            C=kwargs.get("C", 1.0),
            class_weight=kwargs.get("class_weight", None),
            max_iter=1000,
            random_state=42
        ),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose: {list(models.keys())}")
    return models[model_name]
