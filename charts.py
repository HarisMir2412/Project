"""
Matplotlib Analytics & Pixel Comparison Visualizations
------------------------------------------------------
Dark-themed, publication-quality charts for:
- Accuracy / Precision / Recall / F1 / Mean IoU model comparisons
- Confidence & IoU threshold sweeps + Precision-Recall curve
- IoU distribution histogram & TP/FP/FN outcome breakdown
- Single-image pixel intensity histograms, RGB vs CLAHE comparison,
  horizontal/vertical Sobel energy profiles, ROI vs background stats,
  and pixel difference heatmap
- Multi-frame video analytics timeline
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional

# Ensure writable Matplotlib cache directory (fast startup, no permission warnings)
_MPL_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "matplotlib")
os.makedirs(_MPL_CACHE, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CACHE)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from detector import DetectionResult

# Sleek dark palette matching the Gradio UI
BG = "#0b0f19"
PANEL = "#111827"
GRID = "#1f2937"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
ACCENT = "#00e6a8"      # emerald/teal (Hybrid Improved)
ACCENT2 = "#38bdf8"     # sky blue (Classical)
ACCENT3 = "#fb7185"     # rose/coral (Baseline)
AMBER = "#fbbf24"
VIOLET = "#a78bfa"


def _style_ax(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.8, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#374151")
    ax.tick_params(colors=MUTED, labelsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5, labelpad=6)


def _new_fig(figsize=(12, 4.8), nrows=1, ncols=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=BG)
    fig.subplots_adjust(wspace=0.28, hspace=0.38)
    return fig, axes


# ---------------------------------------------------------------------------
# 1. Dataset Evaluation Charts (from real held-out archive-3 test split)
# ---------------------------------------------------------------------------

def plot_model_comparison(metrics: Dict):
    fig, ax = _new_fig(figsize=(11.5, 4.9))
    _style_ax(
        ax,
        title="Detector Performance Comparison — Held-Out Test Set (IoU ≥ 0.50)",
        ylabel="Score (%)",
    )

    metric_keys = ["accuracy", "precision", "recall", "f1", "mean_best_iou"]
    labels = ["Image Accuracy", "Precision", "Recall", "F1 Score", "Mean Best IoU"]
    x = np.arange(len(labels))
    w = 0.25

    methods = [
        ("baseline", "Baseline (Canny + Morph)", ACCENT3),
        ("classical", "Classical (Sobel-X + BlackHat)", ACCENT2),
        ("hybrid", f"Improved Hybrid + Refine (conf ≥ {metrics.get('best_conf_threshold', 0.45)})", ACCENT),
    ]

    for i, (key, label, color) in enumerate(methods):
        m = metrics["methods"][key]
        vals = [m[k] * 100.0 for k in metric_keys]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, label=label, color=color, edgecolor="none", zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() * 0.5,
                min(104.0, v + 1.8),
                f"{v:.1f}%",
                ha="center", va="bottom",
                color=TEXT, fontsize=8.0, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT, fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.legend(
        loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155",
        labelcolor=TEXT, fontsize=8.8,
    )
    ds = metrics.get("dataset", {})
    fig.text(
        0.5, 0.01,
        f"Evaluated on {ds.get('test_images', 0)} unseen test images from archive-3 "
        f"({ds.get('train_images', 0)} train / {ds.get('test_images', 0)} test split, zero data leakage)",
        ha="center", color=MUTED, fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def plot_threshold_sweeps(metrics: Dict):
    fig, (ax1, ax2) = _new_fig(figsize=(12.4, 4.7), nrows=1, ncols=2)

    # Left: Confidence threshold sweep on Hybrid detector
    cs = metrics["conf_sweep"]
    confs = [r["conf"] for r in cs]
    _style_ax(ax1, "Accuracy, Precision, Recall & F1 vs Confidence", "Confidence Threshold", "Score (%)")
    ax1.plot(confs, [r["accuracy"] * 100 for r in cs], "-o", color=AMBER, lw=2.2, ms=4.5, label="Image Accuracy")
    ax1.plot(confs, [r["precision"] * 100 for r in cs], "-s", color=ACCENT2, lw=2.0, ms=4, label="Precision")
    ax1.plot(confs, [r["recall"] * 100 for r in cs], "-^", color=VIOLET, lw=2.0, ms=4, label="Recall")
    ax1.plot(confs, [r["f1"] * 100 for r in cs], "-o", color=ACCENT, lw=2.6, ms=5, label="F1 Score")

    bc = metrics.get("best_conf_threshold", 0.45)
    ax1.axvline(bc, color=ACCENT, ls="--", lw=1.3, alpha=0.8)
    ax1.text(bc + 0.015, 10, f"Best F1\n@{bc:.2f}", color=ACCENT, fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    # Right: IoU threshold sweep comparing all 3 methods (F1 & Accuracy)
    sw = metrics["iou_sweep"]
    ious = [r["iou"] for r in sw]
    _style_ax(ax2, "F1 Score vs IoU Overlap Threshold", "IoU Threshold", "F1 Score (%)")
    ax2.plot(ious, [r["hybrid_f1"] * 100 for r in sw], "-o", color=ACCENT, lw=2.6, ms=5, label="Hybrid Improved (F1)")
    ax2.plot(ious, [r["hybrid_acc"] * 100 for r in sw], "--", color=ACCENT, lw=1.6, alpha=0.75, label="Hybrid Improved (Acc)")
    ax2.plot(ious, [r["classical_f1"] * 100 for r in sw], "-s", color=ACCENT2, lw=2.0, ms=4, label="Classical Sobel-X+BH (F1)")
    ax2.plot(ious, [r["baseline_f1"] * 100 for r in sw], "-^", color=ACCENT3, lw=2.0, ms=4, label="Baseline Canny+Morph (F1)")
    ax2.axvline(0.50, color=AMBER, ls=":", lw=1.4, alpha=0.9)
    ax2.text(0.51, 95, "IoU = 0.50", color=AMBER, fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    fig.tight_layout()
    return fig


def plot_iou_and_outcomes(metrics: Dict):
    fig, (ax1, ax2, ax3) = _new_fig(figsize=(14.0, 4.4), nrows=1, ncols=3)

    # Panel 1: Best-IoU Distribution Histogram
    _style_ax(ax1, "Best IoU Distribution per Test Image", "Best IoU with Ground Truth", "Image Count")
    base_ious = metrics["methods"]["baseline"]["best_ious"]
    hyb_ious = metrics["methods"]["hybrid"]["best_ious"]
    bins = np.linspace(0.0, 1.0, 16)
    ax1.hist(base_ious, bins=bins, color=ACCENT3, alpha=0.55, edgecolor=BG, label="Baseline")
    ax1.hist(hyb_ious, bins=bins, color=ACCENT, alpha=0.72, edgecolor=BG, label="Hybrid Improved")
    ax1.axvline(0.50, color=AMBER, ls="--", lw=1.5, label="IoU = 0.50")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    # Panel 2: Precision-Recall Curve from confidence sweep
    cs = metrics["conf_sweep"]
    recs = [r["recall"] * 100 for r in cs]
    precs = [r["precision"] * 100 for r in cs]
    order = np.argsort(recs)
    recs_s = [recs[i] for i in order]
    precs_s = [precs[i] for i in order]
    _style_ax(ax2, "Precision–Recall Curve (Hybrid)", "Recall (%)", "Precision (%)")
    ax2.fill_between(recs_s, precs_s, color=ACCENT, alpha=0.16)
    ax2.plot(recs_s, precs_s, "-o", color=ACCENT, lw=2.3, ms=4.5, label="Hybrid PR")
    bm = metrics["methods"]["baseline"]
    cm = metrics["methods"]["classical"]
    ax2.scatter([bm["recall"] * 100], [bm["precision"] * 100], s=110, color=ACCENT3, zorder=5, edgecolor="white", label="Baseline")
    ax2.scatter([cm["recall"] * 100], [cm["precision"] * 100], s=110, color=ACCENT2, zorder=5, edgecolor="white", label="Classical")
    ax2.set_xlim(0, 102)
    ax2.set_ylim(0, 102)
    ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    # Panel 3: TP / FP / FN Grouped Outcome Comparison
    _style_ax(ax3, "Detection Outcomes (TP / FP / FN)", "", "Plate Count")
    cats = ["True Positives", "False Positives", "False Negatives"]
    xk = np.arange(3)
    w = 0.25
    for i, (k, lbl, col) in enumerate([
        ("baseline", "Baseline", ACCENT3),
        ("classical", "Classical", ACCENT2),
        ("hybrid", "Hybrid Improved", ACCENT),
    ]):
        m = metrics["methods"][k]
        vals = [m["tp"], m["fp"], m["fn"]]
        bars = ax3.bar(xk + (i - 1) * w, vals, w * 0.9, color=col, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax3.text(bar.get_x() + bar.get_width() * 0.5, v + 1.5, str(v), ha="center", va="bottom", color=TEXT, fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xk)
    ax3.set_xticklabels(cats, color=TEXT, fontsize=8.8)
    ax3.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.0)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Per-Image Pixel Comparison Charts
# ---------------------------------------------------------------------------

def plot_pixel_comparison(res: DetectionResult):
    """2×2 dashboard comparing image pixels before/after enhancement & plate ROI vs background."""
    fig, ((ax1, ax2), (ax3, ax4)) = _new_fig(figsize=(12.6, 8.2), nrows=2, ncols=2)

    gray = res.gray
    clahe = res.clahe
    rgb = res.original_rgb
    sobelx = res.sobelx

    # 1. RGB & Grayscale vs CLAHE pixel intensity histogram
    _style_ax(ax1, "Pixel Intensity Distribution: Raw vs CLAHE & RGB", "Pixel Intensity (0–255)", "Density (%)")
    bins = np.arange(0, 257, 4)
    centers = bins[:-1] + 2
    for ch, col, lbl in ((0, "#f87171", "Red"), (1, "#4ade80", "Green"), (2, "#60a5fa", "Blue")):
        h, _ = np.histogram(rgb[:, :, ch], bins=bins)
        ax1.plot(centers, h / h.sum() * 100, color=col, lw=1.2, alpha=0.55, label=lbl)
    hg, _ = np.histogram(gray, bins=bins)
    hc, _ = np.histogram(clahe, bins=bins)
    ax1.fill_between(centers, hg / hg.sum() * 100, color=MUTED, alpha=0.20, label="Gray (Raw)")
    ax1.plot(centers, hc / hc.sum() * 100, color=ACCENT, lw=2.2, label="Gray (CLAHE)")
    ax1.legend(ncol=3, loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=7.6)

    # 2. Row-wise & Column-wise Sobel-X edge energy profile (shows plate peak!)
    _style_ax(ax2, "Horizontal & Vertical Pixel Gradient Profile", "Normalized Axis Position (0–1)", "Mean Sobel-X Energy")
    row_prof = sobelx.mean(axis=1)
    col_prof = sobelx.mean(axis=0)
    y_norm = np.linspace(0, 1, len(row_prof))
    x_norm = np.linspace(0, 1, len(col_prof))
    ax2.plot(x_norm, col_prof, color=ACCENT2, lw=1.9, label="Column Energy (X-axis)")
    ax2.plot(y_norm, row_prof, color=AMBER, lw=1.9, label="Row Energy (Y-axis)")
    if res.boxes:
        ih, iw = res.original_rgb.shape[:2]
        bx, by, bw, bh = res.boxes[0]
        ax2.axvspan(bx / iw, (bx + bw) / iw, color=ACCENT, alpha=0.18, label="Plate 1 X-span")
        ax2.axvspan(by / ih, (by + bh) / ih, color=VIOLET, alpha=0.14, label="Plate 1 Y-span")
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=7.8)

    # 3. Plate ROI vs Whole Image Pixel Distribution
    _style_ax(ax3, "Plate ROI vs Full Image Pixel Comparison", "Pixel Intensity (0–255)", "Density (%)")
    if res.crops_rgb:
        crop_gray = cv2.cvtColor(res.crops_rgb[0], cv2.COLOR_RGB2GRAY)
        h_all, _ = np.histogram(gray, bins=bins)
        h_roi, _ = np.histogram(crop_gray, bins=bins)
        ax3.fill_between(centers, h_all / h_all.sum() * 100, color=ACCENT2, alpha=0.28, label=f"Full Image (μ={gray.mean():.1f}, σ={gray.std():.1f})")
        ax3.plot(centers, h_roi / h_roi.sum() * 100, color=ACCENT, lw=2.3, label=f"Plate 1 ROI (μ={crop_gray.mean():.1f}, σ={crop_gray.std():.1f})")
        ax3.axvline(crop_gray.mean(), color=ACCENT, ls="--", lw=1.2)
        ax3.axvline(gray.mean(), color=ACCENT2, ls="--", lw=1.2)
    else:
        h_all, _ = np.histogram(gray, bins=bins)
        ax3.fill_between(centers, h_all / h_all.sum() * 100, color=ACCENT2, alpha=0.35, label="Full Image (no plate detected)")
    ax3.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.0)

    # 4. Pixel Enhancement Difference Heatmap |CLAHE - Gray|
    diff = np.abs(clahe.astype(np.float32) - gray.astype(np.float32))
    mse = float(np.mean(diff ** 2))
    psnr = 20.0 * math.log10(255.0 / math.sqrt(mse)) if mse > 1e-6 else 99.9
    im = ax4.imshow(diff, cmap="inferno")
    ax4.set_title(f"Pixel Enhancement Map |CLAHE − Raw|  (MSE={mse:.1f}, PSNR={psnr:.1f} dB)", color=TEXT, fontsize=10.8, fontweight="bold", pad=8)
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_color("#374151")
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.set_label("Δ Intensity", color=MUTED, fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_stage_pixel_stats(res: DetectionResult):
    """1×3 comparison of Mean, Std (Contrast), and Active Pixel Ratio across CV pipeline stages."""
    fig, axes = _new_fig(figsize=(13.2, 4.0), nrows=1, ncols=3)
    stages = [
        ("Raw Gray", res.gray, MUTED),
        ("CLAHE", res.clahe, ACCENT2),
        ("BlackHat", res.blackhat, VIOLET),
        ("Sobel-X", res.sobelx, AMBER),
        ("Canny", res.edges, ACCENT3),
        ("Morph", res.morph, ACCENT),
    ]
    names = [s[0] for s in stages]
    colors = [s[2] for s in stages]
    means = [float(s[1].mean()) for s in stages]
    stds = [float(s[1].std()) for s in stages]
    active = [float((s[1] > 50).mean() * 100.0) for s in stages]

    for ax, vals, title, yl in (
        (axes[0], means, "Mean Pixel Intensity by Stage", "Intensity (0–255)"),
        (axes[1], stds, "Pixel Contrast (Std Dev) by Stage", "Std Dev"),
        (axes[2], active, "Active Pixels (>50) by Stage", "Share of Image (%)"),
    ):
        _style_ax(ax, title, "", yl)
        bars = ax.bar(names, vals, color=colors, width=0.62, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.025 + 0.3, f"{v:.1f}", ha="center", va="bottom", color=TEXT, fontsize=8.2, fontweight="bold")
        ax.tick_params(axis="x", rotation=22, labelsize=8.5, colors=TEXT)
        ax.set_ylim(0, max(vals) * 1.22 + 1)

    fig.tight_layout()
    return fig


def plot_dataset_pixel_summary(metrics: Dict):
    """Summary chart comparing dataset-wide Raw vs CLAHE pixel statistics."""
    ps = metrics.get("pixel_stats_summary", {})
    fig, (ax1, ax2) = _new_fig(figsize=(10.6, 3.8), nrows=1, ncols=2)

    _style_ax(ax1, "Average Image Brightness & Contrast (Test Set)", "", "Pixel Value (0–255)")
    cats = ["Mean Intensity", "Contrast (Std Dev)"]
    x = np.arange(2)
    w = 0.32
    raw_v = [ps.get("orig_mean_avg", 0), ps.get("orig_std_avg", 0)]
    cl_v = [ps.get("clahe_mean_avg", 0), ps.get("clahe_std_avg", 0)]
    b1 = ax1.bar(x - w / 2, raw_v, w * 0.9, color=ACCENT2, label="Raw Grayscale", zorder=3)
    b2 = ax1.bar(x + w / 2, cl_v, w * 0.9, color=ACCENT, label="CLAHE Enhanced", zorder=3)
    for b in (*b1, *b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() * 0.5, h + 1.8, f"{h:.1f}", ha="center", va="bottom", color=TEXT, fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, color=TEXT, fontsize=9.5)
    ax1.set_ylim(0, max(raw_v + cl_v, default=100) * 1.25)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.5)

    _style_ax(ax2, "Why Sobel-X + BlackHat Works: Edge Energy Ratio", "", "Relative Sobel-X Density")
    ratio = ps.get("plate_edge_ratio_avg", 1.0)
    bars = ax2.bar(["Whole Image (avg)", "Inside Plate GT (avg)"], [1.0, ratio], color=[MUTED, ACCENT], width=0.52, zorder=3)
    for b, v in zip(bars, [1.0, ratio]):
        ax2.text(b.get_x() + b.get_width() * 0.5, v + 0.08, f"{v:.2f}×", ha="center", va="bottom", color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, max(2.0, ratio * 1.32))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Video Detection Timeline Charts
# ---------------------------------------------------------------------------

def plot_video_analytics(video_info: Dict):
    tl = video_info["timeline"]
    ts = tl["time_s"]
    fig, ((ax1, ax2), (ax3, ax4)) = _new_fig(figsize=(12.6, 7.2), nrows=2, ncols=2)

    _style_ax(ax1, "Plate Confidence Over Video Time", "Time (s)", "Confidence (%)")
    confs = [c * 100.0 for c in tl["max_conf"]]
    ax1.fill_between(ts, confs, color=ACCENT, alpha=0.18)
    ax1.plot(ts, confs, color=ACCENT, lw=2.2, label="Max Plate Confidence")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    _style_ax(ax2, "Per-Frame Pixel Brightness & Edge Density", "Time (s)", "Intensity / Edge %")
    ax2.plot(ts, tl["mean_pixel"], color=ACCENT2, lw=2.0, label="Mean Pixel Intensity")
    ax2.plot(ts, [e * 4.0 for e in tl["edge_density"]], color=AMBER, lw=1.8, label="Edge Density (×4%)")
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    _style_ax(ax3, "Frame-to-Frame Motion vs Plate Area", "Time (s)", "Metric")
    ax3.plot(ts, tl["frame_diff"], color=VIOLET, lw=2.0, label="Pixel Motion |ΔI|")
    ax3.plot(ts, tl["plate_area_pct"], color=ACCENT, lw=2.0, label="Plate Area (% of frame)")
    ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    _style_ax(ax4, "Detected Plate Count per Analyzed Frame", "Time (s)", "Plates Detected")
    ax4.step(ts, tl["detections"], where="mid", color=ACCENT2, lw=2.2)
    ax4.fill_between(ts, tl["detections"], step="mid", color=ACCENT2, alpha=0.20)
    ax4.set_ylim(-0.2, max(tl["detections"], default=1) + 1.0)

    fig.tight_layout()
    return fig
