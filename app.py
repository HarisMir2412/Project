
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from charts import (
    plot_dataset_pixel_summary,
    plot_iou_and_outcomes,
    plot_model_comparison,
    plot_pixel_comparison,
    plot_stage_pixel_stats,
    plot_threshold_sweeps,
    plot_video_analytics,
)
from detector import (
    create_demo_video,
    detect_plates_rgb,
    process_video,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(BASE_DIR, "metrics", "eval_results.json")
IMG_DIR = os.path.join(BASE_DIR, "archive-3", "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_metrics() -> Optional[Dict]:
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_example_images() -> List[str]:
    preferred = [
        "Cars0.png", "Cars1.png", "Cars4.png", "Cars10.png",
        "Cars15.png", "Cars20.png", "Cars25.png", "Cars30.png",
    ]
    paths = [os.path.join(IMG_DIR, name) for name in preferred if os.path.exists(os.path.join(IMG_DIR, name))]
    return paths[:6]


def _kpi_html(cards: List[Tuple[str, str, str, str]]) -> str:
    """Render sleek responsive KPI metric cards. Each tuple: (label, value, sub, accent)."""
    items = []
    for label, value, sub, accent in cards:
        items.append(
            f"""
            <div class="pv-kpi" style="border-top: 3px solid {accent};">
              <div class="pv-kpi-label">{label}</div>
              <div class="pv-kpi-value" style="color: {accent};">{value}</div>
              <div class="pv-kpi-sub">{sub}</div>
            </div>
            """
        )
    return f'<div class="pv-kpi-grid">{"".join(items)}</div>'


def _hero_html(metrics: Optional[Dict]) -> str:
    if metrics:
        hm = metrics["methods"]["hybrid"]
        bm = metrics["methods"]["baseline"]
        ds = metrics["dataset"]
        badges = (
            f'<span class="pv-badge pv-badge-teal">F1 Score: {hm["f1"]*100:.1f}% (vs {bm["f1"]*100:.1f}% baseline)</span>'
            f'<span class="pv-badge pv-badge-blue">Image Accuracy: {hm["accuracy"]*100:.1f}%</span>'
            f'<span class="pv-badge pv-badge-violet">Mean Best IoU: {hm["mean_best_iou"]:.3f}</span>'
            f'<span class="pv-badge pv-badge-amber">Evaluated on {ds["test_images"]} Unseen Test Images</span>'
        )
    else:
        badges = '<span class="pv-badge pv-badge-amber">Run evaluate.py to compute dataset metrics</span>'

    return f"""
    <div class="pv-hero">
      <div class="pv-hero-eyebrow">COMPUTER VISION LAB FINAL PROJECT</div>
      <div class="pv-hero-title">PlateVision <span>Studio</span></div>
      <div class="pv-hero-desc">
        High-precision license plate detection powered by <b>Multi-Stage Morphological CV</b>
        (CLAHE · BlackHat/TopHat · Sobel-X · Canny), <b>Haar/HOG/Stroke Scoring</b>,
        and <b>Tight Border Refinement</b> — with real-time <b>Video Tracking</b> and
        <b>Matplotlib Pixel &amp; Accuracy Analytics</b>.
      </div>
      <div class="pv-badges">{badges}</div>
    </div>
    """


def _metrics_summary_html(metrics: Optional[Dict]) -> str:
    if not metrics:
        return "<div class='pv-callout'>No evaluation file found yet. Run <code>python evaluate.py</code> first.</div>"
    hm = metrics["methods"]["hybrid"]
    cm = metrics["methods"]["classical"]
    bm = metrics["methods"]["baseline"]
    return _kpi_html([
        ("Hybrid Image Accuracy", f"{hm['accuracy']*100:.1f}%", f"Baseline: {bm['accuracy']*100:.1f}%  (+{(hm['accuracy']-bm['accuracy'])*100:.1f} pp)", "#00e6a8"),
        ("Hybrid F1 Score", f"{hm['f1']*100:.1f}%", f"Classical: {cm['f1']*100:.1f}% · Base: {bm['f1']*100:.1f}%", "#38bdf8"),
        ("Precision / Recall", f"{hm['precision']*100:.1f}% / {hm['recall']*100:.1f}%", f"TP={hm['tp']} · FP={hm['fp']} · FN={hm['fn']}", "#a78bfa"),
        ("Mean Best IoU", f"{hm['mean_best_iou']:.3f}", f"Baseline: {bm['mean_best_iou']:.3f}  (tighter fit)", "#fbbf24"),
    ])


def _metrics_table(metrics: Optional[Dict]) -> pd.DataFrame:
    if not metrics:
        return pd.DataFrame()
    rows = []
    labels = {
        "baseline": "Baseline (Canny + Morph)",
        "classical": "Classical (Sobel-X + BlackHat)",
        "hybrid": f"Improved Hybrid + Refine (conf ≥ {metrics['best_conf_threshold']})",
    }
    for key in ("baseline", "classical", "hybrid"):
        m = metrics["methods"][key]
        rows.append({
            "Detector": labels[key],
            "Image Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Precision (%)": round(m["precision"] * 100, 2),
            "Recall (%)": round(m["recall"] * 100, 2),
            "F1 Score (%)": round(m["f1"] * 100, 2),
            "Mean Best IoU": round(m["mean_best_iou"], 3),
            "Mean TP IoU": round(m["mean_tp_iou"], 3),
            "TP": m["tp"],
            "FP": m["fp"],
            "FN": m["fn"],
        })
    return pd.DataFrame(rows)


def _close_old(fig):
    if fig is not None:
        try:
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Gradio Callbacks
# ---------------------------------------------------------------------------

def run_image_detection(
    img_rgb: Optional[np.ndarray],
    mode_label: str,
    conf_thr: float,
    max_plates: int,
    refine_on: bool,
):
    if img_rgb is None:
        empty_df = pd.DataFrame()
        return (
            None, None, None, [], [],
            _kpi_html([("Status", "Upload Image", "Choose a car photo or click an example below", "#fbbf24")]),
            empty_df, None, None, None,
        )

    mode_map = {
        "Hybrid (Multi-Stage + GBDT + Refine)": "hybrid",
        "Classical (Sobel-X + BlackHat)": "classical",
        "Baseline (Original Canny + Morph)": "baseline",
    }
    mode = mode_map.get(mode_label, "hybrid")

    res = detect_plates_rgb(
        img_rgb,
        conf_threshold=float(conf_thr),
        max_detections=int(max_plates),
        mode=mode,
        refine=bool(refine_on),
    )

    # Save annotated PNG for download
    out_png = os.path.join(OUTPUT_DIR, "detected_plate_latest.png")
    Image.fromarray(res.annotated_rgb).save(out_png, format="PNG")

    # Detection info table
    h_img, w_img = res.original_rgb.shape[:2]
    rows = []
    for i, (x, y, w, h) in enumerate(res.boxes):
        sc = res.scores[i] if i < len(res.scores) else 1.0
        crop = res.crops_rgb[i] if i < len(res.crops_rgb) else None
        mean_i = float(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).mean()) if crop is not None and crop.size else 0.0
        rows.append({
            "Plate": f"Plate {i+1}",
            "X": x, "Y": y, "Width": w, "Height": h,
            "Aspect Ratio": round(w / max(1.0, float(h)), 2),
            "Area (%)": round((w * h) / float(w_img * h_img) * 100.0, 2),
            "Confidence (%)": round(sc * 100.0, 1),
            "Mean Pixel": round(mean_i, 1),
        })
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Plate", "X", "Y", "Width", "Height", "Aspect Ratio", "Area (%)", "Confidence (%)", "Mean Pixel"])

    top_conf = f"{max(res.scores)*100:.1f}%" if res.scores else "—"
    kpi = _kpi_html([
        ("Plates Detected", f"{len(res.boxes)}", f"Baseline found: {len(res.baseline_boxes)}", "#00e6a8" if res.boxes else "#fb7185"),
        ("Top Confidence", top_conf, f"Threshold: {conf_thr*100:.0f}%", "#38bdf8"),
        ("Latency", f"{res.processing_ms:.0f} ms", f"{res.num_proposals} proposals evaluated", "#a78bfa"),
        ("Active Engine", mode.capitalize(), f"Refine: {'ON' if refine_on else 'OFF'}", "#fbbf24"),
    ])

    crops_gallery = [(c, f"Plate {i+1} · {res.scores[i]*100:.0f}%") for i, c in enumerate(res.crops_rgb)]
    pipeline_gallery = [
        (res.gray, "1 · Grayscale"),
        (res.clahe, "2 · CLAHE Enhanced"),
        (res.blackhat, "3 · BlackHat Morph"),
        (res.sobelx, "4 · Sobel-X Vertical Edges"),
        (res.edges, "5 · Canny Edges"),
        (res.morph, "6 · Morphological Plate Mask"),
    ]

    fig_pix = plot_pixel_comparison(res)
    slider_pair = (res.baseline_rgb, res.annotated_rgb)

    return (
        slider_pair,
        res.annotated_rgb,
        res.baseline_rgb,
        crops_gallery,
        pipeline_gallery,
        kpi,
        df,
        fig_pix,
        out_png,
        res.original_rgb,
    )


def run_video_detection(
    video_path: Optional[str],
    mode_label: str,
    conf_thr: float,
    frame_skip: int,
    smooth_alpha: float,
    max_frames: int,
    progress=gr.Progress(),
):
    if not video_path:
        return (
            None, None, None, None,
            _kpi_html([("Status", "Upload Video", "Upload an MP4/MOV/AVI or generate the dataset demo video", "#fbbf24")]),
            None,
        )

    mode_map = {
        "Hybrid (Multi-Stage + GBDT + Refine)": "hybrid",
        "Classical (Sobel-X + BlackHat)": "classical",
        "Baseline (Original Canny + Morph)": "baseline",
    }
    mode = mode_map.get(mode_label, "hybrid")
    out_vid = os.path.join(OUTPUT_DIR, f"plate_video_{int(time.time())}.webm")

    def _cb(frac, desc):
        progress(frac, desc=desc)

    info = process_video(
        video_path=video_path,
        output_path=out_vid,
        conf_threshold=float(conf_thr),
        max_detections=3,
        frame_skip=int(frame_skip),
        smooth_alpha=float(smooth_alpha),
        mode=mode,
        max_frames=int(max_frames),
        progress_cb=_cb,
    )

    peak_conf = max(info["timeline"]["max_conf"], default=0.0) * 100.0
    kpi = _kpi_html([
        ("Frames Processed", f"{info['frames_total']}", f"{info['frames_analyzed']} analyzed (skip={frame_skip})", "#38bdf8"),
        ("Detection Coverage", f"{info['detection_rate']*100:.1f}%", f"{info['frames_with_plates']} frames with plates", "#00e6a8"),
        ("Peak Confidence", f"{peak_conf:.1f}%", f"Smoothing α = {smooth_alpha:.2f}", "#a78bfa"),
        ("Video Specs", f"{info['width']}×{info['height']}", f"{info['fps']:.1f} FPS · {mode.upper()}", "#fbbf24"),
    ])
    fig_vid = plot_video_analytics(info)
    return (
        info["output_path"],
        info["best_snapshot_rgb"],
        info["best_crop_rgb"],
        fig_vid,
        kpi,
        info["output_path"],
    )


def handle_generate_demo_video():
    demo_path = os.path.join(OUTPUT_DIR, "demo_vehicles.webm")
    return create_demo_video(demo_path, max_cars=5)


def run_pixel_lab(img_rgb: Optional[np.ndarray], mode_choice: str):
    if img_rgb is None:
        return None, None, None
    res = detect_plates_rgb(img_rgb, conf_threshold=0.45, max_detections=3, mode="hybrid", refine=True)
    fig_stages = plot_stage_pixel_stats(res)
    fig_pix = plot_pixel_comparison(res)
    right_map = {
        "CLAHE Enhanced": cv2.cvtColor(res.clahe, cv2.COLOR_GRAY2RGB),
        "Sobel-X Edges": cv2.cvtColor(res.sobelx, cv2.COLOR_GRAY2RGB),
        "BlackHat Morph": cv2.cvtColor(res.blackhat, cv2.COLOR_GRAY2RGB),
        "Morph Mask": cv2.cvtColor(res.morph, cv2.COLOR_GRAY2RGB),
        "Final Tight Border": res.annotated_rgb,
    }
    right_img = right_map.get(mode_choice, res.annotated_rgb)
    return (res.original_rgb, right_img), fig_stages, fig_pix


def refresh_metrics_tab():
    m = load_metrics()
    if not m:
        return _metrics_summary_html(None), pd.DataFrame(), None, None, None, None
    return (
        _metrics_summary_html(m),
        _metrics_table(m),
        plot_model_comparison(m),
        plot_threshold_sweeps(m),
        plot_iou_and_outcomes(m),
        plot_dataset_pixel_summary(m),
    )


# ---------------------------------------------------------------------------
# Custom CSS & Theme
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --pv-bg: #070b14;
  --pv-card: #0f172a;
  --pv-border: #1e293b;
  --pv-accent: #00e6a8;
  --pv-accent2: #38bdf8;
}

body, .gradio-container {
  background: radial-gradient(circle at 12% 0%, rgba(0, 230, 168, 0.08), transparent 38%),
              radial-gradient(circle at 88% 4%, rgba(56, 189, 248, 0.09), transparent 36%),
              var(--pv-bg) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  color: #e5e7eb !important;
}

.gradio-container {
  max-width: 1420px !important;
  margin: 0 auto !important;
  padding: 16px 24px 36px 24px !important;
}

.pv-hero {
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(11, 18, 32, 0.92));
  border: 1px solid rgba(0, 230, 168, 0.22);
  border-radius: 18px;
  padding: 24px 28px;
  margin-bottom: 14px;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
}

.pv-hero-eyebrow {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.16em;
  color: #00e6a8;
  margin-bottom: 6px;
}

.pv-hero-title {
  font-size: 32px;
  font-weight: 800;
  color: #f8fafc;
  letter-spacing: -0.02em;
  line-height: 1.15;
}

.pv-hero-title span {
  background: linear-gradient(90deg, #00e6a8, #38bdf8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.pv-hero-desc {
  margin-top: 8px;
  font-size: 14px;
  color: #94a3b8;
  max-width: 900px;
  line-height: 1.55;
}

.pv-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}

.pv-badge {
  font-size: 12px;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 999px;
  border: 1px solid transparent;
}
.pv-badge-teal { background: rgba(0, 230, 168, 0.12); color: #00e6a8; border-color: rgba(0, 230, 168, 0.32); }
.pv-badge-blue { background: rgba(56, 189, 248, 0.12); color: #38bdf8; border-color: rgba(56, 189, 248, 0.32); }
.pv-badge-violet { background: rgba(167, 139, 250, 0.12); color: #c4b5fd; border-color: rgba(167, 139, 250, 0.32); }
.pv-badge-amber { background: rgba(251, 191, 36, 0.12); color: #fcd34d; border-color: rgba(251, 191, 36, 0.32); }

.pv-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
  margin: 6px 0 14px 0;
}

.pv-kpi {
  background: linear-gradient(180deg, #111827, #0b1220);
  border: 1px solid #1f2937;
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25);
}

.pv-kpi-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #94a3b8;
  font-weight: 600;
}

.pv-kpi-value {
  font-size: 24px;
  font-weight: 800;
  margin: 4px 0 2px 0;
  letter-spacing: -0.02em;
}

.pv-kpi-sub {
  font-size: 11.5px;
  color: #64748b;
}

.pv-section-card {
  background: rgba(15, 23, 42, 0.65);
  border: 1px solid #1e293b;
  border-radius: 14px;
  padding: 14px;
}

.pv-callout {
  background: rgba(251, 191, 36, 0.10);
  border: 1px solid rgba(251, 191, 36, 0.30);
  color: #fde68a;
  border-radius: 12px;
  padding: 12px 16px;
  font-size: 13.5px;
}

/* Polished primary button */
button.primary {
  background: linear-gradient(90deg, #00e6a8, #06b6d4) !important;
  color: #06131a !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 10px !important;
  box-shadow: 0 6px 20px rgba(0, 230, 168, 0.28) !important;
}
button.primary:hover {
  filter: brightness(1.06);
  transform: translateY(-1px);
}

/* Clean Tabs */
.tabs > .tab-nav {
  border-bottom: 1px solid #1e293b !important;
  gap: 6px;
}
.tabs > .tab-nav button {
  font-weight: 600 !important;
  border-radius: 10px 10px 0 0 !important;
  padding: 10px 18px !important;
}
.tabs > .tab-nav button.selected {
  color: #00e6a8 !important;
  border-bottom: 2px solid #00e6a8 !important;
  background: rgba(0, 230, 168, 0.08) !important;
}

footer { opacity: 0.55; }
"""


# ---------------------------------------------------------------------------
# Build Gradio App
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    metrics = load_metrics()
    default_conf = 0.80
    examples = get_example_images()

    with gr.Blocks(title="PlateVision Studio · Number Plate Detection", analytics_enabled=False) as demo:
        gr.HTML(_hero_html(metrics))

        with gr.Tabs():
            # ===============================================================
            # TAB 1: IMAGE DETECTION
            # ===============================================================
            with gr.Tab("🖼️ Image Detection"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes=["pv-section-card"]):
                        img_input = gr.Image(
                            type="numpy",
                            label="Upload Vehicle Image",
                            sources=["upload", "clipboard"],
                            height=280,
                        )
                        mode_dd = gr.Dropdown(
                            choices=[
                                "Hybrid (Multi-Stage + GBDT + Refine)",
                                "Classical (Sobel-X + BlackHat)",
                                "Baseline (Original Canny + Morph)",
                            ],
                            value="Hybrid (Multi-Stage + GBDT + Refine)",
                            label="Detection Engine",
                        )
                        with gr.Row():
                            conf_sl = gr.Slider(
                                0.10, 0.95, value=default_conf, step=0.02,
                                label="Confidence Threshold",
                            )
                            max_sl = gr.Slider(1, 5, value=3, step=1, label="Max Plates")
                        refine_chk = gr.Checkbox(
                            value=True,
                            label="Tight Border Refinement (Sobel-X trim + micro-search)",
                        )
                        detect_btn = gr.Button("🚀 Detect Number Plate", variant="primary", size="lg")
                        dl_img = gr.File(label="Download Annotated PNG", interactive=False)

                        if examples:
                            gr.Examples(
                                examples=examples,
                                inputs=img_input,
                                label="Sample Vehicles (archive-3 dataset)",
                                examples_per_page=6,
                            )

                    with gr.Column(scale=8):
                        img_kpi = gr.HTML(
                            _kpi_html([
                                ("Ready", "Upload or Click Example", "Side-by-side comparison vs baseline", "#00e6a8"),
                            ])
                        )
                        compare_slider = gr.ImageSlider(
                            label="Interactive Before / After — Drag Slider (Left: Baseline Canny · Right: Fixed Tight Border)",
                            height=360,
                        )
                        with gr.Row():
                            out_fixed = gr.Image(label="Fixed Border Output", height=230)
                            out_base = gr.Image(label="Baseline Output (Original)", height=230)

                        with gr.Row():
                            crops_gal = gr.Gallery(
                                label="Zoomed Cropped Plate ROIs",
                                columns=3,
                                height=160,
                                object_fit="contain",
                            )
                            det_table = gr.Dataframe(
                                label="Detected Coordinates & Pixel Stats",
                                interactive=False,
                                wrap=True,
                            )

                gr.Markdown("### 🔧 Preprocessing Pipeline Stages")
                pipe_gal = gr.Gallery(
                    label="Step-by-Step CV Transformation",
                    columns=6,
                    height=180,
                    object_fit="contain",
                )

                gr.Markdown("### 📈 Live Image Pixel Comparison (Matplotlib)")
                img_pixel_plot = gr.Plot(label="RGB / Gray / CLAHE Histograms, Sobel Energy & Enhancement Map")

            # ===============================================================
            # TAB 2: VIDEO DETECTION
            # ===============================================================
            with gr.Tab("🎬 Video Detection"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes=["pv-section-card"]):
                        vid_input = gr.Video(
                            label="Upload Vehicle Video (MP4 / MOV / AVI / WebM)",
                            height=250,
                        )
                        demo_vid_btn = gr.Button("🎞️ Generate Sample Video from Dataset", variant="secondary")
                        vid_mode = gr.Dropdown(
                            choices=[
                                "Hybrid (Multi-Stage + GBDT + Refine)",
                                "Classical (Sobel-X + BlackHat)",
                                "Baseline (Original Canny + Morph)",
                            ],
                            value="Hybrid (Multi-Stage + GBDT + Refine)",
                            label="Video Detection Engine",
                        )
                        with gr.Row():
                            vid_conf = gr.Slider(0.10, 0.95, value=default_conf, step=0.02, label="Confidence Threshold")
                            vid_skip = gr.Slider(1, 6, value=2, step=1, label="Process Every Nth Frame")
                        with gr.Row():
                            vid_smooth = gr.Slider(0.20, 0.95, value=0.65, step=0.05, label="Temporal Smoothing α")
                            vid_maxf = gr.Slider(40, 450, value=180, step=10, label="Max Frames")
                        vid_btn = gr.Button("▶️ Run Video Plate Detection", variant="primary", size="lg")
                        dl_vid = gr.File(label="Download Annotated Video", interactive=False)

                    with gr.Column(scale=8):
                        vid_kpi = gr.HTML(
                            _kpi_html([
                                ("Video Mode", "Ready", "Temporal IoU tracking keeps borders rock-solid", "#38bdf8"),
                            ])
                        )
                        vid_output = gr.Video(label="Annotated Output Video", height=360)
                        with gr.Row():
                            vid_snap = gr.Image(label="Highest-Confidence Frame Snapshot", height=220)
                            vid_crop = gr.Image(label="Best Cropped Plate ROI", height=220)

                gr.Markdown("### 📊 Video Timeline & Pixel Analytics (Matplotlib)")
                vid_plot = gr.Plot(label="Per-Frame Confidence, Pixel Intensity, Motion & Plate Count")

            # ===============================================================
            # TAB 3: METRICS & GRAPHS (ACCURACY / F1 / IOU)
            # ===============================================================
            with gr.Tab("📊 Accuracy & F1 Metrics"):
                with gr.Row():
                    gr.Markdown(
                        "### Real Evaluation on Held-Out `archive-3` Test Set (80/20 Image Split, Zero Leakage)"
                    )
                    refresh_btn = gr.Button("🔄 Refresh Charts", size="sm", scale=0)

                metrics_kpi = gr.HTML(_metrics_summary_html(metrics))
                metrics_df = gr.Dataframe(
                    value=_metrics_table(metrics),
                    label="Full Detector Benchmark Table (IoU ≥ 0.50, max 3 boxes/image)",
                    interactive=False,
                )
                m_plot_comp = gr.Plot(
                    value=plot_model_comparison(metrics) if metrics else None,
                    label="Accuracy / Precision / Recall / F1 / Mean Best IoU Comparison",
                )
                m_plot_sweeps = gr.Plot(
                    value=plot_threshold_sweeps(metrics) if metrics else None,
                    label="Confidence & IoU Threshold Sweeps",
                )
                m_plot_iou = gr.Plot(
                    value=plot_iou_and_outcomes(metrics) if metrics else None,
                    label="IoU Distribution, Precision–Recall Curve & TP/FP/FN Breakdown",
                )
                m_plot_pixsum = gr.Plot(
                    value=plot_dataset_pixel_summary(metrics) if metrics else None,
                    label="Dataset-Wide Raw vs CLAHE Pixel & Edge Ratio Comparison",
                )

            # ===============================================================
            # TAB 4: PIXEL & PIPELINE LAB
            # ===============================================================
            with gr.Tab("🔬 Pixel & Pipeline Lab"):
                with gr.Row():
                    with gr.Column(scale=4, elem_classes=["pv-section-card"]):
                        lab_img = gr.Image(
                            type="numpy",
                            label="Image to Inspect",
                            sources=["upload", "clipboard"],
                            height=250,
                        )
                        lab_stage = gr.Radio(
                            choices=[
                                "CLAHE Enhanced",
                                "Sobel-X Edges",
                                "BlackHat Morph",
                                "Morph Mask",
                                "Final Tight Border",
                            ],
                            value="CLAHE Enhanced",
                            label="Compare Original vs Stage",
                        )
                        lab_btn = gr.Button("🔍 Inspect Pixels", variant="primary")
                        if examples:
                            gr.Examples(
                                examples=examples[:4],
                                inputs=lab_img,
                                label="Quick Samples",
                            )
                    with gr.Column(scale=8):
                        lab_slider = gr.ImageSlider(
                            label="Original vs Selected Stage (Drag Divider)",
                            height=380,
                        )
                lab_stage_plot = gr.Plot(label="Stage-by-Stage Mean, Contrast (Std Dev) & Active Pixel Share")
                lab_pix_plot = gr.Plot(label="Deep Pixel Histogram, Gradient Profile & Enhancement Map")

        # -------------------------------------------------------------------
        # Event Wiring
        # -------------------------------------------------------------------
        detect_btn.click(
            fn=run_image_detection,
            inputs=[img_input, mode_dd, conf_sl, max_sl, refine_chk],
            outputs=[
                compare_slider, out_fixed, out_base, crops_gal, pipe_gal,
                img_kpi, det_table, img_pixel_plot, dl_img, lab_img,
            ],
        )
        img_input.change(
            fn=run_image_detection,
            inputs=[img_input, mode_dd, conf_sl, max_sl, refine_chk],
            outputs=[
                compare_slider, out_fixed, out_base, crops_gal, pipe_gal,
                img_kpi, det_table, img_pixel_plot, dl_img, lab_img,
            ],
        )

        demo_vid_btn.click(fn=handle_generate_demo_video, outputs=[vid_input])
        vid_btn.click(
            fn=run_video_detection,
            inputs=[vid_input, vid_mode, vid_conf, vid_skip, vid_smooth, vid_maxf],
            outputs=[vid_output, vid_snap, vid_crop, vid_plot, vid_kpi, dl_vid],
        )

        refresh_btn.click(
            fn=refresh_metrics_tab,
            outputs=[metrics_kpi, metrics_df, m_plot_comp, m_plot_sweeps, m_plot_iou, m_plot_pixsum],
        )

        lab_btn.click(
            fn=run_pixel_lab,
            inputs=[lab_img, lab_stage],
            outputs=[lab_slider, lab_stage_plot, lab_pix_plot],
        )
        lab_stage.change(
            fn=run_pixel_lab,
            inputs=[lab_img, lab_stage],
            outputs=[lab_slider, lab_stage_plot, lab_pix_plot],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    ).set(
        body_background_fill="#070b14",
        block_background_fill="#0f172a",
        block_border_color="#1e293b",
        block_label_text_color="#cbd5e1",
        body_text_color="#e5e7eb",
        input_background_fill="#0b1220",
        input_border_color="#334155",
    )
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=theme,
        css=CUSTOM_CSS,
        inbrowser=False,
        inbrowser=True,
        show_error=True,
        allowed_paths=[OUTPUT_DIR, IMG_DIR],
    )
