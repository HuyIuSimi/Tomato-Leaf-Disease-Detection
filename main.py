# main.py - PIPELINE END-TO-END (chay full).
#
# Chay TOAN BO tren du lieu (doc dac trung tu cache neu co):
#   1. Thong ke dataset (so anh/lop, chia train/val/test)
#   2. So sanh 4 mo hinh (SVM / RF / KNN / LR) tren ca 3 dac trung
#   3. Ablation dac trung (7 to hop HOG/LBP/Color) voi RF va SVM
#   4. Tune SVM (C x gamma) tren cau hinh dac trung chot
#   5. Chot cuoi: train (train+val), danh gia 1 lan tren TEST + confusion matrix
#
# Moi tham so lay tu config.py. Xuat results/ (json + md + confusion_matrix.png).
#
# Chay: python main.py
import os
import json
import time
import numpy as np
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import CONFIG
from src.prepare import load_components
from src.train import get_model
from src.evaluate import plot_confusion_matrix


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def build(c, split, use_hog, use_lbp, use_color):
    parts = []
    if use_hog:
        parts.append(c[f"hog_{split}"])
    if use_lbp:
        parts.append(c[f"lbp_{split}"])
    if use_color:
        parts.append(c[f"color_{split}"])
    return np.concatenate(parts, axis=1)


def fit_eval(model_name, X_tr, y_tr, X_va, y_va, **kwargs):
    """Fit + do val_acc/val_f1 + train_f1 (overfit) + fit_time."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", get_model(model_name, **kwargs)),
    ])
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    fit_time = time.time() - t0
    tr_pred = pipe.predict(X_tr)
    va_pred = pipe.predict(X_va)
    return {
        "val_acc": accuracy_score(y_va, va_pred),
        "val_f1": f1_score(y_va, va_pred, average="macro"),
        "train_f1": f1_score(y_tr, tr_pred, average="macro"),
        "fit_time": fit_time,
    }, pipe


# ---------------------------------------------------------------
# Load dac trung (cache) + cau hinh chot tu config
# ---------------------------------------------------------------
print("=" * 60)
print("PIPELINE END-TO-END | Phan loai benh la ca chua (PlantVillage)")
print("=" * 60)
c = load_components()
y_tr, y_va, y_te = c["y_tr"], c["y_va"], c["y_te"]
class_names = [str(x) for x in c["class_names"]]
n_classes = len(class_names)
dims = {"hog": c["hog_tr"].shape[1], "lbp": c["lbp_tr"].shape[1],
        "color": c["color_tr"].shape[1]}

# Cau hinh dac trung chot -> flags + nhan (vd "lbp+color")
FF = CONFIG["final_features"]
ff_flags = (int(FF["use_hog"]), int(FF["use_lbp"]), int(FF["use_color"]))
feat_label = "+".join(n for n, use in zip(("hog", "lbp", "color"), ff_flags) if use)

results = {"meta": {}, "dataset": {}, "model_compare": {}, "ablation": {},
           "tune_svm": {}, "final_test": {}}

# ---------------------------------------------------------------
# 1. Dataset / EDA
# ---------------------------------------------------------------
counts_total = Counter(list(y_tr) + list(y_va) + list(y_te))
per_class = {class_names[i]: int(counts_total[i]) for i in range(n_classes)}
n_total = int(sum(per_class.values()))
results["dataset"] = {
    "n_classes": n_classes,
    "n_total": n_total,
    "n_train": int(len(y_tr)),
    "n_val": int(len(y_va)),
    "n_test": int(len(y_te)),
    "img_size": list(CONFIG["img_size"]),
    "per_class": per_class,
    "imbalance_ratio": round(max(per_class.values()) / min(per_class.values()), 2),
    "feature_dims": dims,
}
print(f"\n[1] DATASET: {n_total} anh / {n_classes} lop | "
      f"train={len(y_tr)} val={len(y_va)} test={len(y_te)}")
print(f"    dim: HOG={dims['hog']} LBP={dims['lbp']} Color={dims['color']} "
      f"| all={sum(dims.values())} | {feat_label}={sum(d for d, u in zip(dims.values(), ff_flags) if u)}")
print(f"    imbalance (max/min lop): {results['dataset']['imbalance_ratio']}x")

# ---------------------------------------------------------------
# 2. So sanh 4 mo hinh (ca 3 dac trung HOG+LBP+Color)
# ---------------------------------------------------------------
print("\n[2] SO SANH MO HINH (dac trung: HOG+LBP+Color, best params moi model)")
X_tr_all = build(c, "tr", 1, 1, 1)
X_va_all = build(c, "va", 1, 1, 1)
print(f"    {'model':<20}{'val_acc':<10}{'val_f1':<10}{'train_f1':<10}{'fit(s)':<8}")
for m, params in CONFIG["model_params"].items():
    r, _ = fit_eval(m, X_tr_all, y_tr, X_va_all, y_va, **params)
    results["model_compare"][m] = {**r, "params": params}
    print(f"    {m:<20}{r['val_acc']:<10.4f}{r['val_f1']:<10.4f}"
          f"{r['train_f1']:<10.4f}{r['fit_time']:<8.1f}")

# ---------------------------------------------------------------
# 3. Ablation dac trung (7 to hop) voi RF va SVM
# ---------------------------------------------------------------
print("\n[3] ABLATION DAC TRUNG (val_f1_macro)")
COMBOS = {
    "hog_only": (1, 0, 0), "lbp_only": (0, 1, 0), "color_only": (0, 0, 1),
    "hog+lbp": (1, 1, 0), "hog+color": (1, 0, 1), "lbp+color": (0, 1, 1),
    "all": (1, 1, 1),
}
print(f"    {'combo':<12}{'dim':<7}{'RF_f1':<9}{'SVM_f1':<9}")
for name, (uh, ul, uc) in COMBOS.items():
    X_tr = build(c, "tr", uh, ul, uc)
    X_va = build(c, "va", uh, ul, uc)
    rf, _ = fit_eval("random_forest", X_tr, y_tr, X_va, y_va, **CONFIG["model_params"]["random_forest"])
    sv, _ = fit_eval("svm", X_tr, y_tr, X_va, y_va, **CONFIG["model_params"]["svm"])
    results["ablation"][name] = {
        "dim": int(X_tr.shape[1]), "rf_val_f1": rf["val_f1"], "svm_val_f1": sv["val_f1"],
    }
    print(f"    {name:<12}{X_tr.shape[1]:<7}{rf['val_f1']:<9.4f}{sv['val_f1']:<9.4f}")

# ---------------------------------------------------------------
# 4. Tune SVM (C x gamma) tren dac trung chot
# ---------------------------------------------------------------
print(f"\n[4] TUNE SVM (C x gamma) tren {feat_label} (val_f1_macro)")
X_tr_ff = build(c, "tr", *ff_flags)
X_va_ff = build(c, "va", *ff_flags)
best_tune = {"val_f1": -1}
grid = {}
print(f"    {'C':<7}{'gamma':<9}{'val_acc':<10}{'val_f1':<10}")
for C in CONFIG["svm_C_grid"]:
    for g in CONFIG["svm_gamma_grid"]:
        r, _ = fit_eval("svm", X_tr_ff, y_tr, X_va_ff, y_va, C=C, gamma=g)
        grid[f"C{C}_g{g}"] = {"C": C, "gamma": str(g), **{k: r[k] for k in ("val_acc", "val_f1")}}
        if r["val_f1"] > best_tune["val_f1"]:
            best_tune = {"C": C, "gamma": str(g), "val_acc": r["val_acc"], "val_f1": r["val_f1"]}
        print(f"    {C:<7}{str(g):<9}{r['val_acc']:<10.4f}{r['val_f1']:<10.4f}")
results["tune_svm"] = {"grid": grid, "best": best_tune}
print(f"    -> BEST: C={best_tune['C']} gamma={best_tune['gamma']} "
      f"(val_f1={best_tune['val_f1']:.4f})")

# ---------------------------------------------------------------
# 5. Chot cuoi tren TEST set
# ---------------------------------------------------------------
final_model, final_params = CONFIG["final_model"], CONFIG["final_params"]
print(f"\n[5] CHOT CUOI tren TEST set "
      f"(model={final_model} {final_params} | dac trung={feat_label})")
X_fit = np.concatenate([X_tr_ff, X_va_ff])
y_fit = np.concatenate([y_tr, y_va])
X_te_ff = build(c, "te", *ff_flags)

final_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", get_model(final_model, **final_params)),
])
final_pipe.fit(X_fit, y_fit)
y_pred = final_pipe.predict(X_te_ff)
test_acc = accuracy_score(y_te, y_pred)
test_f1 = f1_score(y_te, y_pred, average="macro")
per_class_f1 = f1_score(y_te, y_pred, average=None)
report_txt = classification_report(y_te, y_pred, target_names=class_names, digits=4)

results["final_test"] = {
    "model": final_model, "params": final_params, "features": feat_label,
    "test_acc": float(test_acc), "test_f1_macro": float(test_f1),
    "per_class_f1": {class_names[i]: float(per_class_f1[i]) for i in range(n_classes)},
}
print(f"    TEST acc={test_acc:.4f} | f1_macro={test_f1:.4f}")
print(report_txt)

# Confusion matrix
out_dir = CONFIG["out_dir"]
os.makedirs(out_dir, exist_ok=True)
cm_path = os.path.join(out_dir, "confusion_matrix.png")
plot_confusion_matrix(y_te, y_pred, class_names, save_path=cm_path)
print(f"    Da luu confusion matrix: {cm_path}")

# ---------------------------------------------------------------
# Xuat results.json + results.md
# ---------------------------------------------------------------
final_dim = sum(d for d, u in zip(dims.values(), ff_flags) if u)
results["meta"] = {
    "best_config": f"SVM (rbf) C={final_params['C']} gamma={final_params['gamma']}, "
                   f"features={feat_label} ({final_dim}d)",
    "test_acc": float(test_acc), "test_f1_macro": float(test_f1),
}
with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)


def md_table(header, rows):
    line = "| " + " | ".join(header) + " |\n"
    line += "|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        line += "| " + " | ".join(str(x) for x in r) + " |\n"
    return line


md = ["# Ket qua pipeline end-to-end (hoc may co dien)\n",
      f"Cau hinh chot: **{results['meta']['best_config']}**  ",
      f"Test accuracy = **{test_acc:.4f}** | Test f1_macro = **{test_f1:.4f}**\n",
      "## 1. Dataset\n",
      f"- {n_total} anh, {n_classes} lop, anh {CONFIG['img_size'][0]}x{CONFIG['img_size'][1]}",
      f"- Split: train {len(y_tr)} / val {len(y_va)} / test {len(y_te)} (stratified, seed {CONFIG['random_state']})",
      f"- Do lech lop (max/min): {results['dataset']['imbalance_ratio']}x",
      f"- Chieu dac trung: HOG={dims['hog']}, LBP={dims['lbp']}, Color={dims['color']}\n",
      "Phan bo lop:\n",
      md_table(["Lop", "So anh"], [[k, v] for k, v in per_class.items()]),
      "## 2. So sanh mo hinh (HOG+LBP+Color)\n",
      md_table(["Model", "val_acc", "val_f1", "train_f1", "fit(s)"],
               [[m, f"{r['val_acc']:.4f}", f"{r['val_f1']:.4f}", f"{r['train_f1']:.4f}",
                 f"{r['fit_time']:.1f}"] for m, r in results["model_compare"].items()]),
      "## 3. Ablation dac trung (val_f1_macro)\n",
      md_table(["Combo", "dim", "RF f1", "SVM f1"],
               [[k, v["dim"], f"{v['rf_val_f1']:.4f}", f"{v['svm_val_f1']:.4f}"]
                for k, v in results["ablation"].items()]),
      f"## 4. Tune SVM ({feat_label})\n",
      md_table(["C", "gamma", "val_acc", "val_f1"],
               [[v["C"], v["gamma"], f"{v['val_acc']:.4f}", f"{v['val_f1']:.4f}"]
                for v in grid.values()]),
      f"\n-> Best: C={best_tune['C']} gamma={best_tune['gamma']} (val_f1={best_tune['val_f1']:.4f})\n",
      "## 5. Ket qua test cuoi (per-class f1)\n",
      md_table(["Lop", "f1"],
               [[class_names[i], f"{per_class_f1[i]:.4f}"] for i in range(n_classes)]),
      f"\n**Test accuracy = {test_acc:.4f} | Test f1_macro = {test_f1:.4f}**\n"]
with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print(f"\nDa xuat: {out_dir}/results.json, {out_dir}/results.md, {out_dir}/confusion_matrix.png")

# ---------------------------------------------------------------
# WandB summary (tuy chon)
# ---------------------------------------------------------------
if CONFIG["use_wandb"]:
    import wandb
    with wandb.init(project=CONFIG["wandb_project"], entity=CONFIG["wandb_entity"],
                    name="pipeline_end2end", config=results["meta"]) as run:
        wandb.log({"test/accuracy": test_acc, "test/f1_macro": test_f1})
        mc = wandb.Table(columns=["model", "val_acc", "val_f1", "train_f1"],
                         data=[[m, r["val_acc"], r["val_f1"], r["train_f1"]]
                               for m, r in results["model_compare"].items()])
        ab = wandb.Table(columns=["combo", "dim", "rf_val_f1", "svm_val_f1"],
                         data=[[k, v["dim"], v["rf_val_f1"], v["svm_val_f1"]]
                               for k, v in results["ablation"].items()])
        wandb.log({"summary/model_compare": mc, "summary/ablation": ab})
        run.summary["test_f1_macro"] = float(test_f1)
        run.summary["test_acc"] = float(test_acc)
    print("Da log WandB run 'pipeline_end2end'.")

print("\nXONG.")
