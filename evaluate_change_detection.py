"""
╔══════════════════════════════════════════════════════════╗
║   Change Detection Evaluation - Full Diagrams & Metrics  ║
║   ResNet18 Siamese Network - Binary Classification       ║
╚══════════════════════════════════════════════════════════╝

Requirements:
    pip install torch torchvision matplotlib seaborn scikit-learn numpy pillow

How to run:
    python evaluate_change_detection.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# ─────────────────────────────────────────────
#  ⚙️  CONFIG — عدّلي المسارات دي
# ─────────────────────────────────────────────
MODEL_PATH   = "model_fixed.pth"          # ← مسار الموديل المحفوظ
DATA_ROOT = r"D:\Master Seminar 15 5 Second\my project changedetection\dataset\train"
BATCH_SIZE   = 16
THRESHOLD    = 0.5                        # threshold للتحويل من logit → label
OUTPUT_DIR   = "evaluation_results"      # الصور هتتحفظ هنا
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
#  🏗️  MODEL DEFINITION
# ─────────────────────────────────────────────
class ChangeModel(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x1, x2):
        f1 = self.encoder(x1)
        f2 = self.encoder(x2)
        diff = torch.cat([f1, f2, torch.abs(f1 - f2)], dim=1)
        return self.fc(diff)


# ─────────────────────────────────────────────
#  📂  DATASET
# ─────────────────────────────────────────────
class ChangeDataset(Dataset):
    def __init__(self, root):
        self.before    = os.path.join(root, "before")
        self.after     = os.path.join(root, "after")
        self.label_dir = os.path.join(root, "label")
        self.files = [
            f for f in os.listdir(self.before)
            if f.lower().endswith((".jpg", ".png"))
        ]
        self.t = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img1 = Image.open(os.path.join(self.before, name)).convert("RGB")
        img2 = Image.open(os.path.join(self.after,  name)).convert("RGB")
        img1, img2 = self.t(img1), self.t(img2)
        label_path = os.path.join(
            self.label_dir, os.path.splitext(name)[0] + ".txt")
        with open(label_path) as f:
            label = float(f.read().strip())
        return img1, img2, torch.tensor([label], dtype=torch.float32)


# ─────────────────────────────────────────────
#  🔮  INFERENCE — get predictions
# ─────────────────────────────────────────────
def run_inference(model, loader, device):
    model.eval()
    all_logits, all_probs, all_preds, all_labels = [], [], [], []

    with torch.no_grad():
        for x1, x2, y in loader:
            x1, x2 = x1.to(device), x2.to(device)
            logits = model(x1, x2).squeeze(1).cpu()
            probs  = torch.sigmoid(logits).numpy()
            preds  = (probs >= THRESHOLD).astype(int)

            all_logits.extend(logits.numpy())
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(y.squeeze(1).numpy().astype(int))

    return (np.array(all_logits), np.array(all_probs),
            np.array(all_preds), np.array(all_labels))


# ─────────────────────────────────────────────
#  🎨  PLOT HELPERS
# ─────────────────────────────────────────────
PALETTE = {
    "bg":      "#0f1117",
    "card":    "#1a1d2e",
    "accent1": "#7c6af7",   # purple
    "accent2": "#06d6a0",   # teal
    "accent3": "#ff6b6b",   # red
    "accent4": "#ffd166",   # yellow
    "text":    "#e8eaf6",
    "muted":   "#6b7280",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["card"],
    "axes.edgecolor":    PALETTE["muted"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "text.color":        PALETTE["text"],
    "grid.color":        "#2a2d3e",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
})


# ═════════════════════════════════════════════
#  📊  1. CONFUSION MATRIX
# ═════════════════════════════════════════════
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["card"])

    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdYlGn",
        linewidths=2, linecolor=PALETTE["bg"],
        xticklabels=["No Change (0)", "Change (1)"],
        yticklabels=["No Change (0)", "Change (1)"],
        ax=ax, annot_kws={"size": 18, "weight": "bold"},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Confusion Matrix", fontsize=16, color=PALETTE["accent1"],
                 fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)

    stats = (f"TN={tn}  FP={fp}\nFN={fn}  TP={tp}\n\n"
             f"Accuracy = {accuracy_score(y_true, y_pred):.3f}")
    ax.text(2.35, 1.0, stats, transform=ax.transAxes,
            fontsize=10, color=PALETTE["accent2"], va="center",
            ha="left", bbox=dict(boxstyle="round,pad=0.5",
                                 facecolor=PALETTE["bg"], alpha=0.8))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "1_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  📈  2. ROC CURVE
# ═════════════════════════════════════════════
def plot_roc_curve(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=PALETTE["accent1"], lw=2.5,
            label=f"AUC = {roc_auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.15, color=PALETTE["accent1"])
    ax.plot([0, 1], [0, 1], ":", color=PALETTE["muted"], lw=1.5,
            label="Random Classifier")

    # Mark best threshold (Youden's J)
    j = tpr - fpr
    best_idx = np.argmax(j)
    ax.scatter(fpr[best_idx], tpr[best_idx], s=120,
               color=PALETTE["accent2"], zorder=5,
               label=f"Best Threshold = {thresholds[best_idx]:.3f}")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Change Detection", fontsize=15,
                 color=PALETTE["accent1"], fontweight="bold")
    ax.legend(loc="lower right", facecolor=PALETTE["bg"],
              edgecolor=PALETTE["muted"])
    ax.grid(True)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "2_roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  📉  3. PRECISION-RECALL CURVE
# ═════════════════════════════════════════════
def plot_pr_curve(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color=PALETTE["accent2"], lw=2.5,
            label=f"AP = {ap:.4f}")
    ax.fill_between(recall, precision, alpha=0.15, color=PALETTE["accent2"])

    baseline = y_true.sum() / len(y_true)
    ax.axhline(baseline, color=PALETTE["accent3"], ls=":",
               lw=1.5, label=f"Baseline = {baseline:.2f}")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=15,
                 color=PALETTE["accent2"], fontweight="bold")
    ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["muted"])
    ax.grid(True)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "3_pr_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  📊  4. PROBABILITY DISTRIBUTION
# ═════════════════════════════════════════════
def plot_probability_distribution(y_true, y_prob):
    fig, ax = plt.subplots(figsize=(9, 5))

    probs_0 = y_prob[y_true == 0]
    probs_1 = y_prob[y_true == 1]

    ax.hist(probs_0, bins=40, alpha=0.7, color=PALETTE["accent2"],
            label="No Change (0)", density=True)
    ax.hist(probs_1, bins=40, alpha=0.7, color=PALETTE["accent3"],
            label="Change (1)", density=True)
    ax.axvline(THRESHOLD, color=PALETTE["accent4"], ls="--", lw=2,
               label=f"Threshold = {THRESHOLD}")

    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Predicted Probability Distribution per Class",
                 fontsize=14, color=PALETTE["accent4"], fontweight="bold")
    ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["muted"])
    ax.grid(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "4_probability_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  📊  5. METRICS BAR CHART
# ═════════════════════════════════════════════
def plot_metrics_bar(y_true, y_pred, y_prob):
    metrics = {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1-Score":  f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC":   auc(*roc_curve(y_true, y_prob)[:2]),
        "Avg Prec":  average_precision_score(y_true, y_prob),
    }

    names  = list(metrics.keys())
    values = list(metrics.values())
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
              PALETTE["accent4"], "#ff9f43", "#a29bfe"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=colors, width=0.55,
                  edgecolor=PALETTE["bg"], linewidth=1.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=PALETTE["text"])

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Evaluation Metrics Summary", fontsize=15,
                 color=PALETTE["text"], fontweight="bold")
    ax.grid(True, axis="y")
    ax.axhline(1.0, color=PALETTE["muted"], ls="--", lw=1)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "5_metrics_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")
    return metrics


# ═════════════════════════════════════════════
#  🌡️  6. THRESHOLD ANALYSIS
# ═════════════════════════════════════════════
def plot_threshold_analysis(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.99, 100)
    accs, f1s, precs, recs = [], [], [], []

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        accs.append(accuracy_score(y_true, preds))
        f1s.append(f1_score(y_true, preds, zero_division=0))
        precs.append(precision_score(y_true, preds, zero_division=0))
        recs.append(recall_score(y_true, preds, zero_division=0))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, accs,  color=PALETTE["accent1"], lw=2, label="Accuracy")
    ax.plot(thresholds, f1s,   color=PALETTE["accent2"], lw=2, label="F1-Score")
    ax.plot(thresholds, precs, color=PALETTE["accent3"], lw=2, label="Precision")
    ax.plot(thresholds, recs,  color=PALETTE["accent4"], lw=2, label="Recall")

    best_t = thresholds[np.argmax(f1s)]
    ax.axvline(best_t, color="white", ls="--", lw=1.5,
               label=f"Best F1 Threshold = {best_t:.2f}")
    ax.axvline(THRESHOLD, color=PALETTE["muted"], ls=":",
               lw=1.5, label=f"Current Threshold = {THRESHOLD}")

    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Metrics vs Decision Threshold", fontsize=14,
                 color=PALETTE["text"], fontweight="bold")
    ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["muted"], fontsize=9)
    ax.grid(True)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "6_threshold_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  🔢  7. CLASS DISTRIBUTION
# ═════════════════════════════════════════════
def plot_class_distribution(y_true, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for ax, data, title, color in zip(
        axes,
        [y_true, y_pred],
        ["True Label Distribution", "Predicted Label Distribution"],
        [PALETTE["accent1"], PALETTE["accent2"]]
    ):
        vals, counts = np.unique(data, return_counts=True)
        labels = ["No Change (0)" if v == 0 else "Change (1)" for v in vals]
        wedge_colors = [PALETTE["accent2"], PALETTE["accent3"]]

        wedges, texts, autotexts = ax.pie(
            counts, labels=labels, autopct="%1.1f%%",
            colors=wedge_colors[:len(vals)],
            wedgeprops=dict(edgecolor=PALETTE["bg"], linewidth=2),
            textprops=dict(color=PALETTE["text"], fontsize=10)
        )
        for at in autotexts:
            at.set_fontsize(12); at.set_fontweight("bold")

        ax.set_title(title, fontsize=12, color=color, fontweight="bold")
        ax.set_facecolor(PALETTE["card"])

    fig.suptitle("Class Distribution — True vs Predicted",
                 fontsize=14, color=PALETTE["text"], y=1.02)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "7_class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  🔍  8. ERROR ANALYSIS — FP & FN
# ═════════════════════════════════════════════
def plot_error_breakdown(y_true, y_pred, y_prob):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: error breakdown stacked
    categories = ["True Positives\n(Correct)", "True Negatives\n(Correct)",
                  "False Positives\n(Type I Error)", "False Negatives\n(Type II Error)"]
    counts = [tp, tn, fp, fn]
    colors = [PALETTE["accent2"], PALETTE["accent1"],
              PALETTE["accent3"], PALETTE["accent4"]]

    bars = axes[0].barh(categories, counts, color=colors,
                        edgecolor=PALETTE["bg"], linewidth=1.5)
    for bar, cnt in zip(bars, counts):
        axes[0].text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                     str(cnt), va="center", fontsize=12, fontweight="bold")
    axes[0].set_title("Prediction Breakdown", fontsize=13,
                      color=PALETTE["text"], fontweight="bold")
    axes[0].set_xlabel("Count", fontsize=11)
    axes[0].grid(True, axis="x")

    # Right: confidence of errors
    fp_probs = y_prob[(y_true == 0) & (y_pred == 1)]
    fn_probs = y_prob[(y_true == 1) & (y_pred == 0)]

    if len(fp_probs): axes[1].hist(fp_probs, bins=20, alpha=0.7,
                                    color=PALETTE["accent3"], label=f"FP (n={len(fp_probs)})")
    if len(fn_probs): axes[1].hist(fn_probs, bins=20, alpha=0.7,
                                    color=PALETTE["accent4"], label=f"FN (n={len(fn_probs)})")
    axes[1].axvline(THRESHOLD, color="white", ls="--", lw=1.5,
                    label=f"Threshold={THRESHOLD}")
    axes[1].set_title("Confidence of Misclassifications", fontsize=13,
                      color=PALETTE["text"], fontweight="bold")
    axes[1].set_xlabel("Predicted Probability", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].legend(facecolor=PALETTE["bg"])
    axes[1].grid(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "8_error_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ═════════════════════════════════════════════
#  📋  9. FULL SUMMARY DASHBOARD
# ═════════════════════════════════════════════
def plot_summary_dashboard(y_true, y_pred, y_prob, metrics):
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor(PALETTE["bg"])
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Confusion Matrix ──
    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
                xticklabels=["No Change", "Change"],
                yticklabels=["No Change", "Change"],
                ax=ax1, linewidths=1, linecolor=PALETTE["bg"],
                annot_kws={"size": 13, "weight": "bold"},
                cbar=False)
    ax1.set_title("Confusion Matrix", fontsize=11,
                  color=PALETTE["accent1"], fontweight="bold")
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")

    # ── ROC Curve ──
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color=PALETTE["accent1"], lw=2,
             label=f"AUC={roc_auc:.3f}")
    ax2.plot([0, 1], [0, 1], ":", color=PALETTE["muted"])
    ax2.fill_between(fpr, tpr, alpha=0.1, color=PALETTE["accent1"])
    ax2.set_title("ROC Curve", fontsize=11,
                  color=PALETTE["accent1"], fontweight="bold")
    ax2.legend(fontsize=9, facecolor=PALETTE["bg"])
    ax2.grid(True); ax2.set_xlim([0,1]); ax2.set_ylim([0,1.02])

    # ── PR Curve ──
    ax3 = fig.add_subplot(gs[0, 2])
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    ax3.plot(rec, prec, color=PALETTE["accent2"], lw=2,
             label=f"AP={ap:.3f}")
    ax3.fill_between(rec, prec, alpha=0.1, color=PALETTE["accent2"])
    ax3.set_title("Precision-Recall", fontsize=11,
                  color=PALETTE["accent2"], fontweight="bold")
    ax3.legend(fontsize=9, facecolor=PALETTE["bg"])
    ax3.grid(True); ax3.set_xlim([0,1]); ax3.set_ylim([0,1.02])

    # ── Probability Distribution ──
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.hist(y_prob[y_true == 0], bins=35, alpha=0.7,
             color=PALETTE["accent2"], label="No Change (0)", density=True)
    ax4.hist(y_prob[y_true == 1], bins=35, alpha=0.7,
             color=PALETTE["accent3"], label="Change (1)", density=True)
    ax4.axvline(THRESHOLD, color=PALETTE["accent4"],
                ls="--", lw=2, label=f"Threshold={THRESHOLD}")
    ax4.set_title("Probability Distribution", fontsize=11,
                  color=PALETTE["accent4"], fontweight="bold")
    ax4.legend(fontsize=9, facecolor=PALETTE["bg"])
    ax4.grid(True)

    # ── Metrics Bar ──
    ax5 = fig.add_subplot(gs[1, 2])
    names  = list(metrics.keys())
    values = list(metrics.values())
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
              PALETTE["accent4"], "#ff9f43", "#a29bfe"]
    bars = ax5.bar(names, values, color=colors, edgecolor=PALETTE["bg"])
    for bar, val in zip(bars, values):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax5.set_ylim(0, 1.2); ax5.set_title("Metrics", fontsize=11,
                                          color=PALETTE["text"], fontweight="bold")
    ax5.tick_params(axis="x", labelrotation=35, labelsize=7)
    ax5.grid(True, axis="y")

    # ── Threshold Analysis ──
    ax6 = fig.add_subplot(gs[2, :])
    thresholds = np.linspace(0.01, 0.99, 100)
    accs = [accuracy_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    f1s  = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    precs= [precision_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]
    recs = [recall_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in thresholds]

    ax6.plot(thresholds, accs,  color=PALETTE["accent1"], lw=2, label="Accuracy")
    ax6.plot(thresholds, f1s,   color=PALETTE["accent2"], lw=2, label="F1-Score")
    ax6.plot(thresholds, precs, color=PALETTE["accent3"], lw=2, label="Precision")
    ax6.plot(thresholds, recs,  color=PALETTE["accent4"], lw=2, label="Recall")
    ax6.axvline(THRESHOLD, color="white", ls="--", lw=1.5)
    ax6.set_title("Metrics vs Decision Threshold", fontsize=11,
                  color=PALETTE["text"], fontweight="bold")
    ax6.legend(facecolor=PALETTE["bg"], fontsize=9, ncol=4)
    ax6.grid(True); ax6.set_xlim([0,1]); ax6.set_ylim([0,1.05])

    fig.suptitle("🛰  Change Detection — Evaluation Dashboard",
                 fontsize=17, fontweight="bold", color=PALETTE["text"], y=1.01)

    path = os.path.join(OUTPUT_DIR, "9_full_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# ─────────────────────────────────────────────
#  🖨️  PRINT REPORT
# ─────────────────────────────────────────────
def print_report(y_true, y_pred, metrics):
    print("\n" + "═"*55)
    print("  📋  CLASSIFICATION REPORT")
    print("═"*55)
    print(classification_report(y_true, y_pred,
                                 target_names=["No Change", "Change"]))
    print("═"*55)
    print("  📊  SUMMARY METRICS")
    print("═"*55)
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print("═"*55 + "\n")


# ─────────────────────────────────────────────
#  🚀  MAIN
# ─────────────────────────────────────────────
def main():
    print("🔍 Loading data …")
    dataset = ChangeDataset(DATA_ROOT)

    # Use full dataset for evaluation (or last 20% as validation split)
    _, val_data = random_split(
        dataset,
        [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))],
        generator=torch.Generator().manual_seed(42)
    )
    loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    print("🔍 Loading model …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥  Device: {device}")

    model = ChangeModel().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("✅ Model loaded successfully!")

    print("\n⚙️  Running inference …")
    logits, probs, preds, labels = run_inference(model, loader, device)

    print(f"\n📊 Validation samples : {len(labels)}")
    print(f"   Positive (Change)  : {labels.sum():.0f} ({100*labels.mean():.1f}%)")
    print(f"   Negative (No Chg)  : {(1-labels).sum():.0f} ({100*(1-labels.mean()):.1f}%)")

    print("\n🎨 Generating diagrams …\n")
    plot_confusion_matrix(labels, preds)
    plot_roc_curve(labels, probs)
    plot_pr_curve(labels, probs)
    plot_probability_distribution(labels, probs)
    metrics = plot_metrics_bar(labels, preds, probs)
    plot_threshold_analysis(labels, probs)
    plot_class_distribution(labels, preds)
    plot_error_breakdown(labels, preds, probs)
    plot_summary_dashboard(labels, preds, probs, metrics)

    print_report(labels, preds, metrics)

    print(f"🎉 All diagrams saved to: ./{OUTPUT_DIR}/")
    print("\nDiagrams generated:")
    print("  1️⃣  Confusion Matrix")
    print("  2️⃣  ROC Curve")
    print("  3️⃣  Precision-Recall Curve")
    print("  4️⃣  Probability Distribution")
    print("  5️⃣  Metrics Bar Chart")
    print("  6️⃣  Threshold Analysis")
    print("  7️⃣  Class Distribution (Pie Charts)")
    print("  8️⃣  Error Analysis (FP & FN)")
    print("  9️⃣  Full Summary Dashboard")


if __name__ == "__main__":
    main()
