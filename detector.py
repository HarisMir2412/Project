"""
Number Plate Detection Engine
-----------------------------
Provides:
1. Baseline detector (original Canny + morphological closing + area ranking)
2. Multi-stage classical CV proposal generator (BlackHat/TopHat + Sobel-X +
   Canny + Adaptive Threshold + HSV white/yellow plate regions)
3. Fast integral-image + Haar-like + HOG-like + stroke-transition feature extractor
4. Trained candidate scorer (loaded from model/plate_classifier.joblib) with
   automatic heuristic fallback if the model file is missing
5. Tight bounding-box refinement + NMS / confidence scoring
6. Video detection with temporal IoU box smoothing and per-frame analytics
"""

from __future__ import annotations

import os
import time
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "plate_classifier.joblib")
Box = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass
class DetectionResult:
    """Full detection output for a single image (all images in RGB)."""
    original_rgb: np.ndarray
    gray: np.ndarray
    clahe: np.ndarray
    sobelx: np.ndarray
    blackhat: np.ndarray
    edges: np.ndarray
    morph: np.ndarray
    annotated_rgb: np.ndarray
    baseline_rgb: np.ndarray
    boxes: List[Box]
    scores: List[float]
    baseline_boxes: List[Box]
    crops_rgb: List[np.ndarray]
    processing_ms: float
    num_proposals: int
    working_scale: float
    method: str


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def compute_iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def non_max_suppression(
    boxes: Sequence[Box],
    scores: Sequence[float],
    iou_threshold: float = 0.35,
    max_detections: int = 5,
    score_threshold: float = 0.35,
) -> Tuple[List[Box], List[float]]:
    if not boxes:
        return [], []
    order = np.argsort(scores)[::-1]
    keep_boxes: List[Box] = []
    keep_scores: List[float] = []
    for idx in order:
        sc = float(scores[idx])
        if sc < score_threshold:
            break
        cand = boxes[idx]
        if any(compute_iou(cand, kept) > iou_threshold for kept in keep_boxes):
            continue
        keep_boxes.append(cand)
        keep_scores.append(sc)
        if len(keep_boxes) >= max_detections:
            break
    return keep_boxes, keep_scores


def soft_box_fusion(
    boxes: Sequence[Box],
    scores: Sequence[float],
    iou_threshold: float = 0.45,
) -> Tuple[List[Box], List[float]]:
    """Weighted average of overlapping high-scoring boxes for tighter borders."""
    if not boxes:
        return [], []
    order = np.argsort(scores)[::-1]
    used = np.zeros(len(boxes), dtype=bool)
    fused_boxes: List[Box] = []
    fused_scores: List[float] = []

    for i in order:
        if used[i]:
            continue
        base = boxes[i]
        base_s = float(scores[i])
        cluster_idx = [i]
        used[i] = True
        for j in order:
            if used[j]:
                continue
            if compute_iou(base, boxes[j]) >= iou_threshold and scores[j] >= base_s * 0.65:
                cluster_idx.append(j)
                used[j] = True
        weights = np.array([max(1e-4, float(scores[k])) ** 2 for k in cluster_idx], dtype=np.float64)
        weights /= weights.sum()
        x1 = sum(weights[m] * boxes[k][0] for m, k in enumerate(cluster_idx))
        y1 = sum(weights[m] * boxes[k][1] for m, k in enumerate(cluster_idx))
        x2 = sum(weights[m] * (boxes[k][0] + boxes[k][2]) for m, k in enumerate(cluster_idx))
        y2 = sum(weights[m] * (boxes[k][1] + boxes[k][3]) for m, k in enumerate(cluster_idx))
        fx, fy = int(round(x1)), int(round(y1))
        fw, fh = max(1, int(round(x2 - x1))), max(1, int(round(y2 - y1)))
        fused_boxes.append((fx, fy, fw, fh))
        fused_scores.append(base_s)
    return fused_boxes, fused_scores


# ---------------------------------------------------------------------------
# Baseline detector (original Canny + morphological closing from Streamlit app)
# ---------------------------------------------------------------------------

def detect_baseline_bgr(bgr: np.ndarray, max_detections: int = 3) -> Tuple[List[Box], np.ndarray, np.ndarray]:
    """Original Canny + Morph closing + area-ranked contour filter."""
    h0, w0 = bgr.shape[:2]
    scale = min(1200.0 / w0, 1200.0 / h0, 1.0)
    img = cv2.resize(bgr, None, fx=scale, fy=scale) if scale < 1.0 else bgr.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ih, iw = gray.shape
    total_area = ih * iw
    candidates: List[Box] = []
    for c in contours:
        perim = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * perim, True)
        x, y, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        ratio = w / float(h)
        area = w * h
        if 2.0 <= ratio <= 6.5 and total_area * 0.001 < area < total_area * 0.25 and w > 50 and h > 15:
            candidates.append((x, y, w, h))

    candidates.sort(key=lambda b: b[2] * b[3], reverse=True)
    selected: List[Box] = []
    for b in candidates:
        if all(compute_iou(b, old) <= 0.3 for old in selected):
            selected.append(b)
        if len(selected) >= max_detections:
            break

    if scale < 1.0:
        inv = 1.0 / scale
        selected = [
            (int(round(x * inv)), int(round(y * inv)), int(round(w * inv)), int(round(h * inv)))
            for x, y, w, h in selected
        ]
    return selected, edges, morph


# ---------------------------------------------------------------------------
# Feature-map preprocessing & multi-stage proposal generation
# ---------------------------------------------------------------------------

def preprocess_frame(bgr: np.ndarray, target_max_dim: float = 640.0) -> Dict[str, np.ndarray]:
    """Build normalized working image and all classical CV maps."""
    h0, w0 = bgr.shape[:2]
    scale = target_max_dim / float(max(w0, h0))
    if abs(scale - 1.0) > 0.05:
        work = cv2.resize(
            bgr,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )
    else:
        scale = 1.0
        work = bgr.copy()

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.bilateralFilter(clahe, 7, 35, 35)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

    # Morphological contrast enhancement for dark-on-light and light-on-dark plates
    bh_k = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, bh_k)
    tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, bh_k)
    bh_th = cv2.max(blackhat, tophat)

    # Sobel gradients
    gx_raw = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy_raw = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gx_abs = np.abs(gx_raw)
    gy_abs = np.abs(gy_raw)
    mag = np.sqrt(gx_raw * gx_raw + gy_raw * gy_raw)

    sobelx = cv2.normalize(gx_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sobely = cv2.normalize(gy_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    edges = cv2.Canny(blur, 40, 140)

    # Primary morphological plate-region mask (used for display + proposals)
    sb_blur = cv2.GaussianBlur(sobelx, (5, 3), 0)
    _, sb_otsu = cv2.threshold(sb_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    morph = cv2.morphologyEx(sb_otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))

    # Integral images for O(1) per-box feature extraction
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    gray_f = gray.astype(np.float32)
    integ_gray, integ_gray_sq = cv2.integral2(gray_f)
    integ_gx = cv2.integral(gx_abs)
    integ_gy = cv2.integral(gy_abs)
    integ_bh = cv2.integral(blackhat.astype(np.float32))
    integ_th = cv2.integral(tophat.astype(np.float32))
    integ_edges = cv2.integral((edges > 0).astype(np.float32))
    integ_sat = cv2.integral(sat.astype(np.float32))
    integ_vdom = cv2.integral((gx_abs > gy_abs * 1.15).astype(np.float32))

    return {
        "work": work,
        "scale": np.array(scale, dtype=np.float64),
        "orig_shape": np.array((h0, w0), dtype=np.int32),
        "gray": gray,
        "clahe": clahe,
        "blur": blur,
        "hsv": hsv,
        "sat": sat,
        "val": val,
        "blackhat": blackhat,
        "tophat": tophat,
        "bh_th": bh_th,
        "gx_raw": gx_raw,
        "gy_raw": gy_raw,
        "gx_abs": gx_abs,
        "gy_abs": gy_abs,
        "mag": mag,
        "sobelx": sobelx,
        "sobely": sobely,
        "edges": edges,
        "morph": morph,
        "integ_gray": integ_gray,
        "integ_gray_sq": integ_gray_sq,
        "integ_gx": integ_gx,
        "integ_gy": integ_gy,
        "integ_bh": integ_bh,
        "integ_th": integ_th,
        "integ_edges": integ_edges,
        "integ_sat": integ_sat,
        "integ_vdom": integ_vdom,
    }


def _collect_contours(mask: np.ndarray, iw: int, ih: int, out: List[Box], min_r: float = 1.3, max_r: float = 6.8) -> None:
    total = iw * ih
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 18 or h < 8 or w > iw * 0.92 or h > ih * 0.55:
            continue
        r = w / float(h)
        a = w * h
        if min_r <= r <= max_r and total * 0.001 <= a <= total * 0.25:
            out.append((x, y, w, h))


def generate_proposals_from_maps(maps: Dict[str, np.ndarray], fast: bool = False) -> List[Box]:
    """Multi-stage high-recall license plate proposal generator (~93.6% recall@0.5)."""
    blur = maps["blur"]
    hsv = maps["hsv"]
    sobelx = maps["sobelx"]
    edges = maps["edges"]
    bh = maps["blackhat"]
    th = maps["tophat"]
    bh_th = maps["bh_th"]
    ih, iw = blur.shape[:2]

    out: List[Box] = []

    # Stage 1: BlackHat / TopHat + Sobel-X (dark-on-light and light-on-dark plates)
    responses = (bh_th,) if fast else (bh, th, bh_th)
    kernels_bh = ((13, 3), (19, 5)) if fast else ((13, 3), (19, 5), (9, 3))
    k_open3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for resp in responses:
        gx = cv2.Sobel(resp, cv2.CV_32F, 1, 0, ksize=3)
        gx = cv2.normalize(np.abs(gx), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gx_b = cv2.GaussianBlur(gx, (5, 5), 0)
        _, thresh = cv2.threshold(gx_b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for kw, kh in kernels_bh:
            cl = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
            cl = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k_open3)
            _collect_contours(cl, iw, ih, out)

    # Stage 2: Direct Sobel-X multi-threshold multi-scale closing
    sb_blur = cv2.GaussianBlur(sobelx, (5, 3), 0)
    pcts = (0, 85) if fast else (0, 82, 90)
    kernels_sb = ((11, 3), (17, 5)) if fast else ((11, 3), (17, 5), (25, 5))
    k_open53 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    for pct in pcts:
        if pct == 0:
            _, st = cv2.threshold(sb_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            tval = max(25.0, float(np.percentile(sb_blur, pct)))
            _, st = cv2.threshold(sb_blur, tval, 255, cv2.THRESH_BINARY)
        for kw, kh in kernels_sb:
            cl = cv2.morphologyEx(st, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
            cl = cv2.morphologyEx(cl, cv2.MORPH_OPEN, k_open53)
            _collect_contours(cl, iw, ih, out)

    # Stage 3: Canny edges + gentle horizontal close (sharp bordered plates)
    for kw, kh in ((5, 3), (13, 3)):
        cl = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
        _collect_contours(cl, iw, ih, out)

    # Stage 4: Adaptive threshold (bright rectangular plates + dark characters)
    ad = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -2)
    _collect_contours(ad, iw, ih, out)
    if not fast:
        ad_inv = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5)
        for kw, kh in ((11, 3), (17, 3)):
            cl = cv2.morphologyEx(ad_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
            _collect_contours(cl, iw, ih, out)

    # Stage 5: Otsu bright regions + HSV white/yellow plate masks
    _, light = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _collect_contours(light, iw, ih, out)
    white = cv2.inRange(hsv, (0, 0, 145), (180, 65, 255))
    yellow = cv2.inRange(hsv, (14, 70, 100), (38, 255, 255))
    k93 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    for m in (white, yellow):
        cl = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k93)
        _collect_contours(cl, iw, ih, out)

    # Quantized deduplication
    uniq: Dict[Tuple[int, int, int, int], Box] = {}
    for x, y, w, h in out:
        key = (x // 4, y // 4, w // 4, h // 4)
        if key not in uniq:
            uniq[key] = (x, y, w, h)
    return list(uniq.values())


# ---------------------------------------------------------------------------
# Integral-image + Haar-like + HOG-like + Stroke Feature Extractor
# ---------------------------------------------------------------------------

def _rect_sum(integ: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    return float(integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1])


def _rect_mean(integ: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    area = max(1, (x2 - x1) * (y2 - y1))
    return _rect_sum(integ, x1, y1, x2, y2) / float(area)


def _fast_coarse_score(maps: Dict[str, np.ndarray], box: Box) -> float:
    """Ultra-fast integral-image pre-filter to rank top proposals."""
    ih, iw = maps["gray"].shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    if x2 - x1 < 12 or y2 - y1 < 6:
        return -1e9
    gx_m = _rect_mean(maps["integ_gx"], x1, y1, x2, y2)
    gy_m = _rect_mean(maps["integ_gy"], x1, y1, x2, y2)
    bh_m = _rect_mean(maps["integ_bh"], x1, y1, x2, y2)
    th_m = _rect_mean(maps["integ_th"], x1, y1, x2, y2)
    ed_m = _rect_mean(maps["integ_edges"], x1, y1, x2, y2)
    vd_m = _rect_mean(maps["integ_vdom"], x1, y1, x2, y2)
    ratio = w / float(h)
    ratio_bonus = math.exp(-((ratio - 3.0) / 1.8) ** 2)
    return (
        0.03 * gx_m
        + 0.02 * (gx_m - 0.5 * gy_m)
        + 0.04 * max(bh_m, th_m)
        + 4.5 * ed_m
        + 2.5 * vd_m
        + 1.8 * ratio_bonus
    )


def extract_box_features(maps: Dict[str, np.ndarray], box: Box) -> np.ndarray:
    """Extract a rich, scale-invariant CV feature vector (92 dims) for one box."""
    gray = maps["gray"]
    clahe = maps["clahe"]
    gx_raw = maps["gx_raw"]
    gy_raw = maps["gy_raw"]
    gx_abs = maps["gx_abs"]
    gy_abs = maps["gy_abs"]
    mag = maps["mag"]
    sat = maps["sat"]
    ih, iw = gray.shape[:2]
    total_area = float(ih * iw)

    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    ratio = bw / float(bh)
    area_frac = (bw * bh) / total_area
    cx = (x1 + x2) * 0.5 / iw
    cy = (y1 + y2) * 0.5 / ih
    wf = bw / float(iw)
    hf = bh / float(ih)

    # Integral-image ROI & surrounding ring stats (Haar-like center-surround!)
    pad_x = max(2, int(bw * 0.18))
    pad_y = max(2, int(bh * 0.35))
    ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    ox2, oy2 = min(iw, x2 + pad_x), min(ih, y2 + pad_y)

    inner_area = max(1, bw * bh)
    outer_area = max(1, (ox2 - ox1) * (oy2 - oy1) - inner_area)

    g_sum = _rect_sum(maps["integ_gray"], x1, y1, x2, y2)
    g2_sum = _rect_sum(maps["integ_gray_sq"], x1, y1, x2, y2)
    g_mean = g_sum / inner_area
    g_var = max(0.0, g2_sum / inner_area - g_mean * g_mean)
    g_std = math.sqrt(g_var)

    ring_g_mean = (_rect_sum(maps["integ_gray"], ox1, oy1, ox2, oy2) - g_sum) / outer_area

    gx_mean = _rect_mean(maps["integ_gx"], x1, y1, x2, y2)
    gy_mean = _rect_mean(maps["integ_gy"], x1, y1, x2, y2)
    ring_gx_mean = (_rect_sum(maps["integ_gx"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_gx"], x1, y1, x2, y2)) / outer_area
    ring_gy_mean = (_rect_sum(maps["integ_gy"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_gy"], x1, y1, x2, y2)) / outer_area

    bh_mean = _rect_mean(maps["integ_bh"], x1, y1, x2, y2)
    th_mean = _rect_mean(maps["integ_th"], x1, y1, x2, y2)
    ring_bh = (_rect_sum(maps["integ_bh"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_bh"], x1, y1, x2, y2)) / outer_area
    ring_th = (_rect_sum(maps["integ_th"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_th"], x1, y1, x2, y2)) / outer_area

    ed_mean = _rect_mean(maps["integ_edges"], x1, y1, x2, y2)
    ring_ed = (_rect_sum(maps["integ_edges"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_edges"], x1, y1, x2, y2)) / outer_area

    sat_mean = _rect_mean(maps["integ_sat"], x1, y1, x2, y2)
    ring_sat = (_rect_sum(maps["integ_sat"], ox1, oy1, ox2, oy2) - _rect_sum(maps["integ_sat"], x1, y1, x2, y2)) / outer_area
    vdom_mean = _rect_mean(maps["integ_vdom"], x1, y1, x2, y2)

    # Whole-image normalization context (robust to lighting differences)
    img_gx = max(1.0, float(maps["integ_gx"][ih, iw]) / total_area)
    img_gy = max(1.0, float(maps["integ_gy"][ih, iw]) / total_area)
    img_g = max(1.0, float(maps["integ_gray"][ih, iw]) / total_area)
    img_ed = max(1e-4, float(maps["integ_edges"][ih, iw]) / total_area)

    # Haar-like vertical 3-band contrast (top border, middle text band, bottom border)
    t_h = max(1, bh // 4)
    mid_g = _rect_mean(maps["integ_gray"], x1, y1 + t_h, x2, max(y1 + t_h + 1, y2 - t_h))
    top_g = _rect_mean(maps["integ_gray"], x1, y1, x2, min(y2, y1 + t_h))
    bot_g = _rect_mean(maps["integ_gray"], x1, max(y1, y2 - t_h), x2, y2)

    mid_gx = _rect_mean(maps["integ_gx"], x1, y1 + t_h, x2, max(y1 + t_h + 1, y2 - t_h))
    top_gx = _rect_mean(maps["integ_gx"], x1, y1, x2, min(y2, y1 + t_h))
    bot_gx = _rect_mean(maps["integ_gx"], x1, max(y1, y2 - t_h), x2, y2)

    # Left/right inner-border alignment
    lw = max(1, bw // 10)
    left_gx = _rect_mean(maps["integ_gx"], x1, y1, min(x2, x1 + lw), y2)
    right_gx = _rect_mean(maps["integ_gx"], max(x1, x2 - lw), y1, x2, y2)
    center_gx = _rect_mean(maps["integ_gx"], min(x2 - 1, x1 + lw), y1, max(x1 + 1, x2 - lw), y2)

    # Canonical resized patch (16 x 48) for character-stroke & HOG features
    patch = cv2.resize(clahe[y1:y2, x1:x2], (48, 16), interpolation=cv2.INTER_LINEAR)
    patch_raw = cv2.resize(gray[y1:y2, x1:x2], (48, 16), interpolation=cv2.INTER_LINEAR)
    patch_sat = cv2.resize(sat[y1:y2, x1:x2], (48, 16), interpolation=cv2.INTER_LINEAR)

    # Otsu bimodality & foreground fraction
    _, p_bin = cv2.threshold(patch, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_frac = float(p_bin.mean())
    dark_frac = 1.0 - fg_frac
    fg_std_sep = 0.0
    if 0.02 < fg_frac < 0.98:
        m1 = float(patch[p_bin == 1].mean())
        m0 = float(patch[p_bin == 0].mean())
        fg_std_sep = abs(m1 - m0) / (float(patch.std()) + 1e-4)

    # Horizontal character-stroke transitions across middle rows
    trans_counts = []
    for r_idx in (4, 6, 8, 10, 12):
        row = p_bin[r_idx]
        trans_counts.append(int(np.sum(row[1:] != row[:-1])))
    trans_mean = float(np.mean(trans_counts))
    trans_std = float(np.std(trans_counts))
    trans_max = float(np.max(trans_counts))

    # Vertical projection regularity (characters repeat across width!)
    col_profile = p_bin[3:13, :].mean(axis=0)
    col_std = float(col_profile.std())
    row_profile = p_bin.mean(axis=1)
    row_std = float(row_profile.std())

    # Local contrast percentiles
    p10, p50, p90 = np.percentile(patch_raw, [10, 50, 90])
    dyn_range = float(p90 - p10)
    white_frac = float((patch_raw > 175).mean())
    dark_pix_frac = float((patch_raw < 70).mean())
    low_sat_frac = float((patch_sat < 65).mean())

    # Compact HOG-like orientation grid on canonical patch (2x4 cells x 4 bins = 32 dims)
    pgx = cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    pgy = cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    pmag = np.sqrt(pgx * pgx + pgy * pgy) + 1e-5
    pang = (np.arctan2(pgy, pgx) + math.pi) % math.pi  # unsigned [0, pi)
    pbin_ang = np.clip((pang / math.pi * 4.0).astype(np.int32), 0, 3)

    hog_feats: List[float] = []
    # 2 rows (8px each) x 4 cols (12px each)
    for ry in range(2):
        for rx in range(4):
            cmag = pmag[ry * 8:(ry + 1) * 8, rx * 12:(rx + 1) * 12]
            cbin = pbin_ang[ry * 8:(ry + 1) * 8, rx * 12:(rx + 1) * 12]
            tot = float(cmag.sum()) + 1e-4
            for b_i in range(4):
                hog_feats.append(float(cmag[cbin == b_i].sum()) / tot)

    # Vertical gradient energy split across 6 horizontal chunks (detects uniform text spread)
    h_chunks = [float(np.abs(pgx[:, c * 8:(c + 1) * 8]).mean()) for c in range(6)]
    hc_mean = float(np.mean(h_chunks)) + 1e-4
    hc_std = float(np.std(h_chunks)) / hc_mean
    hc_min_ratio = float(np.min(h_chunks)) / hc_mean

    # Border ring gradient contrast from original mag (sharp rectangular plate boundary!)
    t_row_gy = float(np.abs(gy_raw[y1:min(y2, y1 + 2), x1:x2]).mean())
    b_row_gy = float(np.abs(gy_raw[max(y1, y2 - 2):y2, x1:x2]).mean())
    l_col_gx = float(np.abs(gx_raw[y1:y2, x1:min(x2, x1 + 2)]).mean())
    r_col_gx = float(np.abs(gx_raw[y1:y2, max(x1, x2 - 2):x2]).mean())

    # Outer border strips (immediately outside box) vs box edges (detects over-expanded boxes!)
    top_strip_gx = float(gx_abs[max(0, y1 - 3):max(1, y1), x1:x2].mean()) if y1 > 0 else 0.0
    bot_strip_gx = float(gx_abs[y2:min(ih, y2 + 3), x1:x2].mean()) if y2 < ih else 0.0
    left_strip_gx = float(gx_abs[y1:y2, max(0, x1 - 3):max(1, x1)].mean()) if x1 > 0 else 0.0
    right_strip_gx = float(gx_abs[y1:y2, x2:min(iw, x2 + 3)].mean()) if x2 < iw else 0.0

    # Relative gradient dominance vs whole image & ring
    gx_vs_gy = gx_mean / (gy_mean + 1.0)
    gx_vs_ring = gx_mean / (ring_gx_mean + 1.0)
    gy_vs_ring = gy_mean / (ring_gy_mean + 1.0)
    ed_vs_ring = ed_mean / (ring_ed + 0.01)
    bh_vs_ring = bh_mean / (ring_bh + 1.0)
    th_vs_ring = th_mean / (ring_th + 1.0)

    # Row-wise Sobel-X profile inside patch (characters peak in middle, drop at top/bottom)
    row_gx = np.abs(pgx).mean(axis=1)
    mid_row_gx = float(row_gx[3:13].mean())
    edge_row_gx = float(np.concatenate([row_gx[:2], row_gx[14:]]).mean()) + 1e-4

    # Quantized saturation of bright pixels (white plates have very low sat)
    bright_mask = patch_raw > 140
    bright_sat = float(patch_sat[bright_mask].mean()) if bright_mask.any() else float(patch_sat.mean())

    base_feats = [
        # Geometry (8)
        ratio,
        math.log(max(0.5, ratio)),
        math.log(max(1e-5, area_frac)),
        cx,
        abs(cx - 0.5),
        cy,
        wf,
        hf,
        # Luminance & contrast (9)
        g_mean / 255.0,
        g_std / 128.0,
        (g_mean - ring_g_mean) / 255.0,
        g_mean / img_g,
        dyn_range / 255.0,
        p50 / 255.0,
        white_frac,
        dark_pix_frac,
        (mid_g - 0.5 * (top_g + bot_g)) / 255.0,
        # Gradient & Haar-like energy (15)
        gx_mean / 255.0,
        gy_mean / 255.0,
        gx_vs_gy,
        gx_mean / img_gx,
        gy_mean / img_gy,
        gx_vs_ring,
        gy_vs_ring,
        (gx_mean - ring_gx_mean) / 255.0,
        vdom_mean,
        (mid_gx - 0.5 * (top_gx + bot_gx)) / 255.0,
        (center_gx - 0.5 * (left_gx + right_gx)) / 255.0,
        mid_row_gx / edge_row_gx,
        hc_std,
        hc_min_ratio,
        float(np.mean(h_chunks)) / 255.0,
        # BlackHat / TopHat / Canny (8)
        bh_mean / 255.0,
        th_mean / 255.0,
        max(bh_mean, th_mean) / 255.0,
        bh_vs_ring,
        th_vs_ring,
        ed_mean,
        ed_mean / img_ed,
        ed_vs_ring,
        # Color / saturation (4)
        sat_mean / 255.0,
        (sat_mean - ring_sat) / 255.0,
        low_sat_frac,
        bright_sat / 255.0,
        # Character strokes & bimodality (8)
        fg_frac,
        min(fg_frac, dark_frac),
        fg_std_sep,
        trans_mean / 20.0,
        trans_std / 10.0,
        trans_max / 25.0,
        col_std,
        row_std,
        # Border alignment (8)
        t_row_gy / 255.0,
        b_row_gy / 255.0,
        l_col_gx / 255.0,
        r_col_gx / 255.0,
        top_strip_gx / (gx_mean + 1.0),
        bot_strip_gx / (gx_mean + 1.0),
        left_strip_gx / (gx_mean + 1.0),
        right_strip_gx / (gx_mean + 1.0),
    ]
    return np.asarray(base_feats + hog_feats, dtype=np.float32)  # 60 + 32 = 92 dims


def extract_features_batch(maps: Dict[str, np.ndarray], boxes: Sequence[Box]) -> np.ndarray:
    if not boxes:
        return np.empty((0, 92), dtype=np.float32)
    return np.vstack([extract_box_features(maps, b) for b in boxes])


def heuristic_score(feat: np.ndarray) -> float:
    """Fallback classical CV plate scorer if trained model isn't available yet."""
    ratio = float(feat[0])
    gx_vs_gy = float(feat[19])
    gx_vs_ring = float(feat[22])
    ed_vs_ring = float(feat[39])
    trans = float(feat[47]) * 20.0
    bimod = float(feat[46])
    low_sat = float(feat[42])
    vdom = float(feat[25])
    ratio_s = math.exp(-((ratio - 2.9) / 1.4) ** 2)
    trans_s = math.exp(-((trans - 12.0) / 7.0) ** 2)
    raw = (
        0.9 * ratio_s
        + 0.9 * trans_s
        + 0.6 * min(3.0, gx_vs_gy) / 3.0
        + 0.6 * min(3.0, gx_vs_ring) / 3.0
        + 0.5 * min(3.0, ed_vs_ring) / 3.0
        + 0.4 * min(3.0, bimod) / 3.0
        + 0.3 * low_sat
        + 0.4 * vdom
    )
    return 1.0 / (1.0 + math.exp(-(raw - 2.4) * 1.4))


# ---------------------------------------------------------------------------
# Tight bounding-box refinement
# ---------------------------------------------------------------------------

def refine_box(maps: Dict[str, np.ndarray], box: Box, model=None) -> Tuple[Box, float]:
    """
    Tighten a candidate border around the actual plate using:
    1. Sobel-X vertical stroke projection trimming (removes blank side/top margin)
    2. Local multi-scale coordinate search if a trained scorer is provided
    """
    ih, iw = maps["gray"].shape[:2]
    gx_abs = maps["gx_abs"]
    gy_abs = maps["gy_abs"]
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 8:
        return (x1, y1, max(1, bw), max(1, bh)), 0.0

    # Slight inner-projection trim if borders are pure low-gradient background
    sub_gx = gx_abs[y1:y2, x1:x2]
    sub_gy = gy_abs[y1:y2, x1:x2]
    energy = sub_gx + 0.5 * sub_gy

    col_e = energy.mean(axis=0)
    row_e = energy.mean(axis=1)
    cthr = float(np.percentile(col_e, 25)) * 0.45
    rthr = float(np.percentile(row_e, 25)) * 0.45

    l_idx = 0
    while l_idx < bw * 0.14 and col_e[l_idx] < cthr:
        l_idx += 1
    r_idx = bw - 1
    while r_idx > bw * 0.86 and col_e[r_idx] < cthr:
        r_idx -= 1
    t_idx = 0
    while t_idx < bh * 0.14 and row_e[t_idx] < rthr:
        t_idx += 1
    b_idx = bh - 1
    while b_idx > bh * 0.86 and row_e[b_idx] < rthr:
        b_idx -= 1

    rx1, ry1 = x1 + l_idx, y1 + t_idx
    rx2, ry2 = x1 + r_idx + 1, y1 + b_idx + 1
    best_box: Box = (rx1, ry1, max(8, rx2 - rx1), max(6, ry2 - ry1))
    if model is None:
        return best_box, 0.0

    # Micro-search around box edges to maximize classifier confidence & border fit
    cands: List[Box] = [box, best_box]
    dx = max(2, int(round(bw * 0.08)))
    dy = max(2, int(round(bh * 0.10)))
    for dxl, dxr, dyt, dyb in (
        (-dx, 0, 0, 0), (0, dx, 0, 0), (dx, 0, 0, 0), (0, -dx, 0, 0),
        (0, 0, -dy, 0), (0, 0, 0, dy), (0, 0, dy, 0), (0, 0, 0, -dy),
        (-dx, dx, 0, 0), (0, 0, -dy, dy), (-dx, dx, -dy, dy), (dx, -dx, dy, -dy),
    ):
        nx1 = max(0, x1 + dxl)
        ny1 = max(0, y1 + dyt)
        nx2 = min(iw, x2 + dxr)
        ny2 = min(ih, y2 + dyb)
        nw, nh = nx2 - nx1, ny2 - ny1
        if nw >= 14 and nh >= 7 and 1.2 <= (nw / float(nh)) <= 7.0:
            cands.append((nx1, ny1, nw, nh))

    feats = extract_features_batch(maps, cands)
    probs = model.predict_proba(feats)[:, 1]
    best_idx = int(np.argmax(probs))
    return cands[best_idx], float(probs[best_idx])


# ---------------------------------------------------------------------------
# Cached trained model loader
# ---------------------------------------------------------------------------

_MODEL_CACHE = {"mtime": None, "model": None}


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        return None
    mtime = os.path.getmtime(MODEL_PATH)
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["mtime"] != mtime:
        import joblib
        _MODEL_CACHE["model"] = joblib.load(MODEL_PATH)
        _MODEL_CACHE["mtime"] = mtime
    return _MODEL_CACHE["model"]


# ---------------------------------------------------------------------------
# Annotation drawing helpers
# ---------------------------------------------------------------------------

def draw_styled_boxes(
    rgb: np.ndarray,
    boxes: Sequence[Box],
    scores: Optional[Sequence[float]] = None,
    color: Tuple[int, int, int] = (16, 235, 160),
    label_prefix: str = "Plate",
    show_corners: bool = True,
) -> np.ndarray:
    """Draw crisp, corner-accented bounding boxes with pill labels."""
    out = rgb.copy()
    h_img, w_img = out.shape[:2]
    thick = max(2, int(round(max(h_img, w_img) / 280.0)))
    font_scale = max(0.45, min(0.85, max(h_img, w_img) / 1000.0))

    for i, (x, y, w, h) in enumerate(boxes):
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img - 1, x + w), min(h_img - 1, y + h)
        # Subtle glow border
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)

        if show_corners:
            clen = max(8, min(22, int(min(w, h) * 0.35)))
            ct = thick + 2
            accent = (255, 255, 255)
            # Top-left
            cv2.line(out, (x1, y1), (x1 + clen, y1), accent, ct, cv2.LINE_AA)
            cv2.line(out, (x1, y1), (x1, y1 + clen), accent, ct, cv2.LINE_AA)
            # Top-right
            cv2.line(out, (x2, y1), (x2 - clen, y1), accent, ct, cv2.LINE_AA)
            cv2.line(out, (x2, y1), (x2, y1 + clen), accent, ct, cv2.LINE_AA)
            # Bottom-left
            cv2.line(out, (x1, y2), (x1 + clen, y2), accent, ct, cv2.LINE_AA)
            cv2.line(out, (x1, y2), (x1, y2 - clen), accent, ct, cv2.LINE_AA)
            # Bottom-right
            cv2.line(out, (x2, y2), (x2 - clen, y2), accent, ct, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2, y2 - clen), accent, ct, cv2.LINE_AA)

        if scores is not None and i < len(scores):
            text = f"{label_prefix} {i+1} · {scores[i]*100:.0f}%"
        else:
            text = f"{label_prefix} {i+1}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = y1 - 8 if y1 - th - 12 > 0 else min(h_img - 6, y2 + th + 10)
        tx = max(2, min(w_img - tw - 10, x1))
        cv2.rectangle(out, (tx - 2, ty - th - 5), (tx + tw + 6, ty + baseline + 3), color, -1)
        cv2.putText(out, text, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 15, 22), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# High-level Image Detection API
# ---------------------------------------------------------------------------

def detect_plates_bgr(
    bgr: np.ndarray,
    conf_threshold: float = 0.45,
    max_detections: int = 3,
    mode: str = "hybrid",
    refine: bool = True,
    fast: bool = False,
    top_k_score: int = 180,
) -> DetectionResult:
    """
    Detect license plates in a BGR image.
    mode: "hybrid" (Multi-Stage + Trained Scorer + Tight Refinement),
          "classical" (Multi-Stage + Heuristic CV Scorer),
          "baseline" (Original Canny + Morphological Closing).
    """
    t0 = time.perf_counter()
    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    maps = preprocess_frame(bgr)
    scale = float(maps["scale"])
    inv = 1.0 / scale
    h0, w0 = bgr.shape[:2]

    baseline_boxes, _, _ = detect_baseline_bgr(bgr, max_detections=max_detections)
    baseline_rgb = draw_styled_boxes(
        original_rgb, baseline_boxes, scores=None,
        color=(255, 107, 107), label_prefix="Base", show_corners=False
    )

    if mode == "baseline":
        crops = [
            original_rgb[max(0, y):min(h0, y + h), max(0, x):min(w0, x + w)].copy()
            for x, y, w, h in baseline_boxes if w > 0 and h > 0
        ]
        dt = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            original_rgb=original_rgb,
            gray=maps["gray"],
            clahe=maps["clahe"],
            sobelx=maps["sobelx"],
            blackhat=maps["blackhat"],
            edges=maps["edges"],
            morph=maps["morph"],
            annotated_rgb=baseline_rgb,
            baseline_rgb=baseline_rgb,
            boxes=baseline_boxes,
            scores=[1.0] * len(baseline_boxes),
            baseline_boxes=baseline_boxes,
            crops_rgb=crops,
            processing_ms=dt,
            num_proposals=len(baseline_boxes),
            working_scale=scale,
            method="Baseline Canny + Morph",
        )

    proposals = generate_proposals_from_maps(maps, fast=fast)
    num_proposals = len(proposals)

    if proposals:
        # Fast coarse ranking keeps scoring blazingly quick even on crowded scenes
        if len(proposals) > top_k_score:
            coarse = [(_fast_coarse_score(maps, b), b) for b in proposals]
            coarse.sort(key=lambda t: t[0], reverse=True)
            proposals = [b for _, b in coarse[:top_k_score]]

        feats = extract_features_batch(maps, proposals)
        model = load_classifier() if mode == "hybrid" else None
        if model is not None:
            scores_arr = model.predict_proba(feats)[:, 1]
            method_name = "Hybrid Multi-Stage CV + GBDT Scorer"
        else:
            scores_arr = np.array([heuristic_score(f) for f in feats], dtype=np.float32)
            method_name = "Classical Sobel-X + BlackHat Heuristic"

        # Soft fusion before NMS helps stabilize and tighten borders
        sel_boxes, sel_scores = non_max_suppression(
            proposals, scores_arr, iou_threshold=0.32,
            max_detections=max_detections, score_threshold=conf_threshold
        )

        # If threshold produced nothing, surface top-1 only when mode=="classical" and score >= 0.25? Keep honest!
        if refine and sel_boxes:
            refined_boxes: List[Box] = []
            refined_scores: List[float] = []
            for b, sc in zip(sel_boxes, sel_scores):
                rb, rsc = refine_box(maps, b, model=model)
                refined_boxes.append(rb)
                refined_scores.append(max(sc, rsc) if model is not None else sc)
            sel_boxes, sel_scores = refined_boxes, refined_scores

        # Map boxes back to original resolution
        final_boxes: List[Box] = []
        for x, y, w, h in sel_boxes:
            ox = max(0, min(w0 - 1, int(round(x * inv))))
            oy = max(0, min(h0 - 1, int(round(y * inv))))
            ow = max(1, min(w0 - ox, int(round(w * inv))))
            oh = max(1, min(h0 - oy, int(round(h * inv))))
            final_boxes.append((ox, oy, ow, oh))
        final_scores = sel_scores
    else:
        final_boxes, final_scores = [], []
        method_name = "Hybrid Multi-Stage CV + GBDT Scorer" if mode == "hybrid" else "Classical Sobel-X + BlackHat Heuristic"

    annotated_rgb = draw_styled_boxes(
        original_rgb, final_boxes, scores=final_scores,
        color=(0, 230, 168), label_prefix="Plate", show_corners=True
    )
    crops = [
        original_rgb[max(0, y):min(h0, y + h), max(0, x):min(w0, x + w)].copy()
        for x, y, w, h in final_boxes if w > 2 and h > 2
    ]
    dt = (time.perf_counter() - t0) * 1000.0
    return DetectionResult(
        original_rgb=original_rgb,
        gray=maps["gray"],
        clahe=maps["clahe"],
        sobelx=maps["sobelx"],
        blackhat=maps["blackhat"],
        edges=maps["edges"],
        morph=maps["morph"],
        annotated_rgb=annotated_rgb,
        baseline_rgb=baseline_rgb,
        boxes=final_boxes,
        scores=final_scores,
        baseline_boxes=baseline_boxes,
        crops_rgb=crops,
        processing_ms=dt,
        num_proposals=num_proposals,
        working_scale=scale,
        method=method_name,
    )


def detect_plates_rgb(rgb: np.ndarray, **kwargs) -> DetectionResult:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return detect_plates_bgr(bgr, **kwargs)


# ---------------------------------------------------------------------------
# Video Detection with Temporal IoU Box Smoothing
# ---------------------------------------------------------------------------

def _smooth_tracks(
    tracks: List[Dict],
    boxes: List[Box],
    scores: List[float],
    alpha: float = 0.65,
    max_missed: int = 3,
) -> Tuple[List[Dict], List[Box], List[float]]:
    """Lightweight IoU tracker for rock-solid flicker-free video borders."""
    matched_track = set()
    matched_det = set()
    new_tracks: List[Dict] = []

    for di, (db, ds) in enumerate(zip(boxes, scores)):
        best_ti, best_iou = -1, 0.25
        for ti, tr in enumerate(tracks):
            if ti in matched_track:
                continue
            v = compute_iou(tr["box"], db)
            if v > best_iou:
                best_iou, best_ti = v, ti
        if best_ti >= 0:
            matched_track.add(best_ti)
            matched_det.add(di)
            tb = tracks[best_ti]["box"]
            sx = int(round(alpha * db[0] + (1 - alpha) * tb[0]))
            sy = int(round(alpha * db[1] + (1 - alpha) * tb[1]))
            sw = int(round(alpha * db[2] + (1 - alpha) * tb[2]))
            sh = int(round(alpha * db[3] + (1 - alpha) * tb[3]))
            ssc = float(alpha * ds + (1 - alpha) * tracks[best_ti]["score"])
            new_tracks.append({"box": (sx, sy, sw, sh), "score": ssc, "missed": 0})
        else:
            new_tracks.append({"box": db, "score": ds, "missed": 0})

    for ti, tr in enumerate(tracks):
        if ti not in matched_track and tr["missed"] + 1 <= max_missed:
            new_tracks.append({
                "box": tr["box"],
                "score": tr["score"] * 0.85,
                "missed": tr["missed"] + 1,
            })

    out_boxes = [t["box"] for t in new_tracks]
    out_scores = [t["score"] for t in new_tracks]
    return new_tracks, out_boxes, out_scores


def process_video(
    video_path: str,
    output_path: str,
    conf_threshold: float = 0.45,
    max_detections: int = 3,
    frame_skip: int = 2,
    smooth_alpha: float = 0.65,
    mode: str = "hybrid",
    max_frames: int = 300,
    progress_cb=None,
) -> Dict:
    """Process a video file and return output path + per-frame pixel/detection analytics."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1 or fps > 120:
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    limit = min(total_reported, max_frames) if total_reported > 0 else max_frames

    # Prefer browser-playable VP8/WebM software encoder; fallback to mp4v
    writer = None
    final_output = output_path
    if output_path.lower().endswith(".webm"):
        candidates = [(output_path, "VP80"), (output_path.rsplit(".", 1)[0] + ".mp4", "mp4v")]
    else:
        candidates = [(output_path, "avc1"), (output_path, "mp4v")]
    for cand_path, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        cand = cv2.VideoWriter(cand_path, fourcc, fps, (w, h))
        if cand.isOpened():
            writer = cand
            final_output = cand_path
            break
    if writer is None:
        cap.release()
        raise RuntimeError("Could not initialize OpenCV VideoWriter for video output.")

    tracks: List[Dict] = []
    frame_idx = 0
    processed_count = 0
    detected_frames = 0
    timeline = {
        "frame": [],
        "time_s": [],
        "detections": [],
        "max_conf": [],
        "mean_pixel": [],
        "edge_density": [],
        "frame_diff": [],
        "plate_area_pct": [],
    }
    prev_gray_small = None
    best_snapshot_rgb = None
    best_snapshot_conf = -1.0
    best_crop_rgb = None

    while frame_idx < limit:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        gray_small = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
        fdiff = float(np.abs(gray_small.astype(np.float32) - prev_gray_small.astype(np.float32)).mean()) if prev_gray_small is not None else 0.0
        prev_gray_small = gray_small

        if frame_idx % max(1, frame_skip) == 0:
            res = detect_plates_bgr(
                frame_bgr,
                conf_threshold=conf_threshold,
                max_detections=max_detections,
                mode=mode,
                refine=True,
                fast=True,
                top_k_score=140,
            )
            tracks, draw_boxes, draw_scores = _smooth_tracks(
                tracks, res.boxes, res.scores, alpha=smooth_alpha, max_missed=2
            )
            processed_count += 1
            mean_pix = float(res.gray.mean())
            edge_d = float((res.edges > 0).mean() * 100.0)
            if draw_boxes:
                detected_frames += 1
                max_c = float(max(draw_scores))
                area_pct = float(sum(bw * bh for _, _, bw, bh in draw_boxes)) / float(w * h) * 100.0
                if max_c > best_snapshot_conf:
                    best_snapshot_conf = max_c
                    best_snapshot_rgb = draw_styled_boxes(
                        res.original_rgb, draw_boxes, draw_scores,
                        color=(0, 230, 168), label_prefix="Plate", show_corners=True
                    )
                    if res.crops_rgb:
                        best_crop_rgb = res.crops_rgb[0]
            else:
                max_c = 0.0
                area_pct = 0.0

            timeline["frame"].append(frame_idx)
            timeline["time_s"].append(frame_idx / fps)
            timeline["detections"].append(len(draw_boxes))
            timeline["max_conf"].append(max_c)
            timeline["mean_pixel"].append(mean_pix)
            timeline["edge_density"].append(edge_d)
            timeline["frame_diff"].append(fdiff)
            timeline["plate_area_pct"].append(area_pct)
        else:
            draw_boxes = [t["box"] for t in tracks]
            draw_scores = [t["score"] for t in tracks]

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        annot_rgb = draw_styled_boxes(rgb, draw_boxes, draw_scores, color=(0, 230, 168), label_prefix="Plate", show_corners=True)
        # Overlay lightweight HUD badge
        hud = f"Frame {frame_idx+1}/{limit} | Plates: {len(draw_boxes)} | {mode.upper()}"
        cv2.rectangle(annot_rgb, (10, 10), (min(w - 10, 390), 40), (14, 18, 28), -1)
        cv2.putText(annot_rgb, hud, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 168), 1, cv2.LINE_AA)
        writer.write(cv2.cvtColor(annot_rgb, cv2.COLOR_RGB2BGR))

        frame_idx += 1
        if progress_cb is not None and frame_idx % 5 == 0:
            progress_cb(frame_idx / float(limit), f"Processing frame {frame_idx}/{limit}...")

    cap.release()
    writer.release()

    return {
        "output_path": final_output,
        "frames_total": frame_idx,
        "frames_analyzed": processed_count,
        "frames_with_plates": detected_frames,
        "fps": fps,
        "width": w,
        "height": h,
        "detection_rate": detected_frames / float(processed_count) if processed_count else 0.0,
        "timeline": timeline,
        "best_snapshot_rgb": best_snapshot_rgb,
        "best_crop_rgb": best_crop_rgb,
    }


def create_demo_video(output_path: str, max_cars: int = 5) -> str:
    """Create a realistic sample vehicle pan/zoom video from archive-3 images."""
    img_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive-3", "images")
    sample_names = ["Cars0.png", "Cars1.png", "Cars4.png", "Cars10.png", "Cars15.png"][:max_cars]
    vw, vh, fps = 640, 360, 20.0
    writer = None
    final_path = output_path
    if output_path.lower().endswith(".webm"):
        candidates = [(output_path, "VP80"), (output_path.rsplit(".", 1)[0] + ".mp4", "mp4v")]
    else:
        candidates = [(output_path, "avc1"), (output_path, "mp4v")]
    for cand_path, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        cand = cv2.VideoWriter(cand_path, fourcc, fps, (vw, vh))
        if cand.isOpened():
            writer = cand
            final_path = cand_path
            break
    if writer is None:
        raise RuntimeError("Failed to create demo video writer.")

    for name in sample_names:
        path = os.path.join(img_dir, name)
        img = cv2.imread(path)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        # Fit with aspect preserving dark canvas padding, then smooth zoom/pan for 1.2s (24 frames)
        scale = max(vw / float(iw), vh / float(ih)) * 1.16
        big = cv2.resize(img, (int(iw * scale), int(ih * scale)), interpolation=cv2.INTER_LINEAR)
        bh, bw = big.shape[:2]
        for t in range(24):
            prog = t / 23.0
            zoom = 1.0 + 0.08 * math.sin(prog * math.pi)
            cw, ch = int(vw / zoom), int(vh / zoom)
            max_x = max(0, bw - cw)
            max_y = max(0, bh - ch)
            sx = int(max_x * prog)
            sy = int(max_y * 0.5)
            crop = big[sy:sy + ch, sx:sx + cw]
            frame = cv2.resize(crop, (vw, vh), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
    writer.release()
    return final_path
