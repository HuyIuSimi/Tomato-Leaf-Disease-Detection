# src/evaluate.py
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """Vẽ và lưu confusion matrix trên test set."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix (Test Set)")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
