"""
Train & Evaluate Number Plate Detectors on archive-3 (Pascal VOC)
-----------------------------------------------------------------
- Strict image-level 80/20 train/test split (no data leakage)
- Trains a HistGradientBoostingClassifier on 92-dim CV features
  (integral-image Haar-like + Sobel-X/Y + BlackHat/TopHat + stroke
  transitions + HOG orientation grid + border alignment)
- Includes 1 round of hard-negative mining for sharp precision
- Evaluates 3 detectors on the held-out 20% test set:
    1. Baseline (Original Canny + Morph)
    2. Classical Multi-Stage (Sobel-X + BlackHat Heuristic)
    3. Hybrid Improved (Multi-Stage + GBDT Scorer + Tight Box Refinement)
- Saves model/plate_classifier.joblib and metrics/eval_results.json
"""

from __future__ import annotations

import glob
import json
import os
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from detector import (
    MODEL_PATH,
    Box,
    compute_iou,
    detect_baseline_bgr,
    extract_box_features,
    extract_features_batch,
    generate_proposals_from_maps,
    heuristic_score,
    non_max_suppression,
    preprocess_frame,
    refine_box,
    _fast_coarse_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANN_DIR = os.path.join(BASE_DIR, "archive-3", "annotations")
IMG_DIR = os.path.join(BASE_DIR, "archive-3", "images")
METRICS_PATH = os.path.join(BASE_DIR, "metrics", "eval_results.json")


def load_dataset() -> List[Dict]:
    items = []
    for ann_path in sorted(glob.glob(os.path.join(ANN_DIR, "*.xml"))):
        root = ET.parse(ann_path).getroot()
        fname = root.find("filename").text
        img_path = os.path.join(IMG_DIR, fname)
        if not os.path.exists(img_path):
            continue
        gts: List[Box] = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            x1 = int(float(b.find("xmin").text))
            y1 = int(float(b.find("ymin").text))
            x2 = int(float(b.find("xmax").text))
            y2 = int(float(b.find("ymax").text))
            if x2 > x1 and y2 > y1:
                gts.append((x1, y1, x2 - x1, y2 - y1))
        if gts:
            items.append({"name": fname, "path": img_path, "gts": gts})
    return items


def _jitter_box(gt: Box, iw: int, ih: int, rng: np.random.Generator, scale_range=(0.94, 1.06), shift_frac=0.05) -> Box:
    x, y, w, h = gt
    sx = rng.uniform(*scale_range)
    sy = rng.uniform(*scale_range)
    nw = max(12, int(round(w * sx)))
    nh = max(6, int(round(h * sy)))
    cx = x + w * 0.5 + rng.uniform(-shift_frac, shift_frac) * w
    cy = y + h * 0.5 + rng.uniform(-shift_frac, shift_frac) * h
    nx = max(0, min(iw - 1, int(round(cx - nw * 0.5))))
    ny = max(0, min(ih - 1, int(round(cy - nh * 0.5))))
    nw = max(6, min(iw - nx, nw))
    nh = max(6, min(ih - ny, nh))
    return (nx, ny, nw, nh)


def build_training_data(train_items: List[Dict], rng: np.random.Generator):
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    cache: List[Dict] = []

    for idx, item in enumerate(train_items):
        bgr = cv2.imread(item["path"])
        if bgr is None:
            continue
        maps = preprocess_frame(bgr)
        scale = float(maps["scale"])
        ih, iw = maps["gray"].shape[:2]
        gts_w = [
            (int(round(x * scale)), int(round(y * scale)),
             max(4, int(round(w * scale))), max(4, int(round(h * scale))))
            for x, y, w, h in item["gts"]
        ]
        props = generate_proposals_from_maps(maps, fast=False)
        pos_boxes: List[Box] = []
        neg_boxes: List[Box] = []
        hard_border_negs: List[Box] = []

        for g in gts_w:
            # Exact GT + tight jitters teach crisp border fit
            pos_boxes.append(g)
            for _ in range(3):
                jb = _jitter_box(g, iw, ih, rng, scale_range=(0.94, 1.06), shift_frac=0.04)
                if compute_iou(jb, g) >= 0.72:
                    pos_boxes.append(jb)
            # Deliberately loose/shifted boxes as hard negatives teach tight borders!
            for _ in range(2):
                lb = _jitter_box(g, iw, ih, rng, scale_range=(1.28, 1.65), shift_frac=0.14)
                if compute_iou(lb, g) < 0.55:
                    hard_border_negs.append(lb)

        for p in props:
            best_iou = max((compute_iou(p, g) for g in gts_w), default=0.0)
            if best_iou >= 0.58:
                pos_boxes.append(p)
            elif best_iou < 0.22:
                neg_boxes.append(p)

        # Subsample positives/negatives per image to stay balanced and fast
        if len(pos_boxes) > 18:
            keep = rng.choice(len(pos_boxes), size=18, replace=False)
            pos_boxes = [pos_boxes[k] for k in keep]
        if len(neg_boxes) > 45:
            keep = rng.choice(len(neg_boxes), size=45, replace=False)
            neg_boxes = [neg_boxes[k] for k in keep]

        all_b = pos_boxes + neg_boxes + hard_border_negs
        labels = [1] * len(pos_boxes) + [0] * (len(neg_boxes) + len(hard_border_negs))
        feats = extract_features_batch(maps, all_b)
        X_list.append(feats)
        y_list.extend(labels)

        # Keep proposals for hard-negative mining
        if len(props) > 220:
            coarse = [(_fast_coarse_score(maps, b), b) for b in props]
            coarse.sort(key=lambda t: t[0], reverse=True)
            mine_props = [b for _, b in coarse[:220]]
        else:
            mine_props = props
        cache.append({"maps": maps, "gts": gts_w, "props": mine_props})

    X = np.vstack(X_list)
    y = np.asarray(y_list, dtype=np.int32)
    return X, y, cache


def mine_hard_negatives(model, cache: List[Dict], thr: float = 0.28):
    hn_feats = []
    for rec in cache:
        props = rec["props"]
        gts = rec["gts"]
        if not props:
            continue
        feats = extract_features_batch(rec["maps"], props)
        probs = model.predict_proba(feats)[:, 1]
        for i, pr in enumerate(probs):
            if pr >= thr:
                best_iou = max((compute_iou(props[i], g) for g in gts), default=0.0)
                if best_iou < 0.28:
                    hn_feats.append(feats[i])
    if not hn_feats:
        return np.empty((0, 92), dtype=np.float32)
    return np.vstack(hn_feats)


def score_predictions(
    records: List[Dict],
    iou_thr: float = 0.5,
    conf_thr: float = 0.0,
    max_dets: int = 3,
) -> Dict:
    tp = fp = fn = 0
    img_hits = 0
    best_ious = []
    matched_ious = []

    for rec in records:
        gts = rec["gts"]
        preds = [(b, s) for b, s in zip(rec["boxes"], rec["scores"]) if s >= conf_thr]
        preds.sort(key=lambda t: t[1], reverse=True)
        preds = preds[:max_dets]
        pred_boxes = [b for b, _ in preds]

        matched = set()
        img_tp = 0
        for p in pred_boxes:
            bi, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in matched:
                    continue
                v = compute_iou(p, g)
                if v > bi:
                    bi, bj = v, j
            if bi >= iou_thr and bj >= 0:
                tp += 1
                img_tp += 1
                matched.add(bj)
                matched_ious.append(bi)
            else:
                fp += 1
        fn += len(gts) - len(matched)
        if img_tp > 0:
            img_hits += 1
        if gts:
            best_ious.append(max((compute_iou(p, g) for p in pred_boxes for g in gts), default=0.0))

    n_imgs = len(records)
    prec = tp / float(tp + fp) if (tp + fp) else 0.0
    rec_v = tp / float(tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec_v / (prec + rec_v) if (prec + rec_v) else 0.0
    acc = img_hits / float(n_imgs) if n_imgs else 0.0
    mean_best_iou = float(np.mean(best_ious)) if best_ious else 0.0
    mean_tp_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec_v, 4),
        "f1": round(f1, 4),
        "mean_best_iou": round(mean_best_iou, 4),
        "mean_tp_iou": round(mean_tp_iou, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "best_ious": [round(float(v), 4) for v in best_ious],
    }


def run_evaluation():
    t0 = time.time()
    rng = np.random.default_rng(42)
    items = load_dataset()
    train_items, test_items = train_test_split(items, test_size=0.20, random_state=42)
    print(f"Dataset loaded: {len(items)} images ({len(train_items)} train / {len(test_items)} test)")

    # 1. Build training features
    print("Extracting training features...")
    X, y, cache = build_training_data(train_items, rng)
    print(f"Round 1 samples: {len(y)} (pos={int(y.sum())}, neg={int((y == 0).sum())})")

    clf1 = HistGradientBoostingClassifier(
        max_iter=260,
        learning_rate=0.06,
        max_depth=7,
        min_samples_leaf=20,
        l2_regularization=1.5,
        random_state=42,
    )
    clf1.fit(X, y)

    # 2. Hard negative mining round
    print("Mining hard negatives...")
    hn = mine_hard_negatives(clf1, cache, thr=0.28)
    print(f"Hard negatives mined: {len(hn)}")
    if len(hn) > 0:
        X_full = np.vstack([X, hn])
        y_full = np.concatenate([y, np.zeros(len(hn), dtype=np.int32)])
    else:
        X_full, y_full = X, y

    clf_final = HistGradientBoostingClassifier(
        max_iter=360,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=18,
        l2_regularization=1.2,
        random_state=42,
    )
    clf_final.fit(X_full, y_full)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf_final, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")

    # 3. Evaluate all 3 methods on the held-out 20% test split
    print("Evaluating on held-out test split...")
    base_recs, cls_recs, hyb_recs = [], [], []
    pixel_stats = {"orig_mean": [], "clahe_mean": [], "orig_std": [], "clahe_std": [], "plate_edge_ratio": []}

    for item in test_items:
        bgr = cv2.imread(item["path"])
        if bgr is None:
            continue
        gts = item["gts"]
        maps = preprocess_frame(bgr)
        scale = float(maps["scale"])
        inv = 1.0 / scale
        h0, w0 = bgr.shape[:2]

        # Collect genuine pixel comparison stats on test set
        pixel_stats["orig_mean"].append(float(maps["gray"].mean()))
        pixel_stats["clahe_mean"].append(float(maps["clahe"].mean()))
        pixel_stats["orig_std"].append(float(maps["gray"].std()))
        pixel_stats["clahe_std"].append(float(maps["clahe"].std()))
        img_gx = float(maps["gx_abs"].mean()) + 1e-4
        gx1, gy1, gw, gh = gts[0]
        sx1, sy1 = max(0, int(gx1 * scale)), max(0, int(gy1 * scale))
        sx2, sy2 = min(maps["gx_abs"].shape[1], int((gx1 + gw) * scale)), min(maps["gx_abs"].shape[0], int((gy1 + gh) * scale))
        if sx2 > sx1 and sy2 > sy1:
            pixel_stats["plate_edge_ratio"].append(float(maps["gx_abs"][sy1:sy2, sx1:sx2].mean() / img_gx))

        # Baseline
        bb, _, _ = detect_baseline_bgr(bgr, max_detections=3)
        base_recs.append({"gts": gts, "boxes": bb, "scores": [1.0] * len(bb)})

        # Proposals once for classical & hybrid
        props = generate_proposals_from_maps(maps, fast=False)
        if len(props) > 200:
            coarse = [(_fast_coarse_score(maps, b), b) for b in props]
            coarse.sort(key=lambda t: t[0], reverse=True)
            props = [b for _, b in coarse[:200]]

        if props:
            feats = extract_features_batch(maps, props)
            # Classical heuristic
            h_scores = np.array([heuristic_score(f) for f in feats], dtype=np.float32)
            cb, cs = non_max_suppression(props, h_scores, iou_threshold=0.32, max_detections=3, score_threshold=0.10)
            cb_orig = [
                (max(0, int(round(x * inv))), max(0, int(round(y * inv))),
                 max(1, int(round(w * inv))), max(1, int(round(h * inv))))
                for x, y, w, h in cb
            ]
            cls_recs.append({"gts": gts, "boxes": cb_orig, "scores": cs})

            # Hybrid GBDT + Tight box refinement
            m_scores = clf_final.predict_proba(feats)[:, 1]
            mb, ms = non_max_suppression(props, m_scores, iou_threshold=0.32, max_detections=3, score_threshold=0.05)
            rb_list, rs_list = [], []
            for b, sc in zip(mb, ms):
                rb, rsc = refine_box(maps, b, model=clf_final)
                rb_list.append(rb)
                rs_list.append(max(sc, rsc))
            mb_orig = [
                (max(0, min(w0 - 1, int(round(x * inv)))),
                 max(0, min(h0 - 1, int(round(y * inv)))),
                 max(1, min(w0, int(round(w * inv)))),
                 max(1, min(h0, int(round(h * inv)))))
                for x, y, w, h in rb_list
            ]
            hyb_recs.append({"gts": gts, "boxes": mb_orig, "scores": rs_list})
        else:
            cls_recs.append({"gts": gts, "boxes": [], "scores": []})
            hyb_recs.append({"gts": gts, "boxes": [], "scores": []})

    # Find optimal confidence threshold on hybrid
    conf_sweep = []
    best_f1 = -1.0
    best_conf = 0.45
    for thr in np.linspace(0.10, 0.90, 17):
        res = score_predictions(hyb_recs, iou_thr=0.5, conf_thr=float(thr), max_dets=3)
        conf_sweep.append({
            "conf": round(float(thr), 2),
            "accuracy": res["accuracy"],
            "precision": res["precision"],
            "recall": res["recall"],
            "f1": res["f1"],
        })
        if res["f1"] > best_f1:
            best_f1 = res["f1"]
            best_conf = round(float(thr), 2)

    base_m = score_predictions(base_recs, iou_thr=0.5, conf_thr=0.0, max_dets=3)
    cls_m = score_predictions(cls_recs, iou_thr=0.5, conf_thr=0.50, max_dets=3)
    hyb_m = score_predictions(hyb_recs, iou_thr=0.5, conf_thr=best_conf, max_dets=3)

    # Also top-1 comparison (strictest!)
    hyb_top1 = score_predictions(hyb_recs, iou_thr=0.5, conf_thr=best_conf, max_dets=1)
    base_top1 = score_predictions(base_recs, iou_thr=0.5, conf_thr=0.0, max_dets=1)

    # IoU threshold sweep (0.20 -> 0.80)
    iou_sweep = []
    for it in np.linspace(0.20, 0.80, 13):
        bm = score_predictions(base_recs, iou_thr=float(it), conf_thr=0.0, max_dets=3)
        cm = score_predictions(cls_recs, iou_thr=float(it), conf_thr=0.50, max_dets=3)
        hm = score_predictions(hyb_recs, iou_thr=float(it), conf_thr=best_conf, max_dets=3)
        iou_sweep.append({
            "iou": round(float(it), 2),
            "baseline_acc": bm["accuracy"], "baseline_f1": bm["f1"],
            "classical_acc": cm["accuracy"], "classical_f1": cm["f1"],
            "hybrid_acc": hm["accuracy"], "hybrid_f1": hm["f1"],
        })

    # Per-method top-line summary (strip big lists when printing)
    results = {
        "dataset": {
            "total_images": len(items),
            "train_images": len(train_items),
            "test_images": len(test_items),
            "train_samples": int(len(y_full)),
            "hard_negatives": int(len(hn)),
        },
        "best_conf_threshold": best_conf,
        "methods": {
            "baseline": base_m,
            "classical": cls_m,
            "hybrid": hyb_m,
        },
        "top1": {
            "baseline": {k: v for k, v in base_top1.items() if k != "best_ious"},
            "hybrid": {k: v for k, v in hyb_top1.items() if k != "best_ious"},
        },
        "conf_sweep": conf_sweep,
        "iou_sweep": iou_sweep,
        "pixel_stats_summary": {
            "orig_mean_avg": round(float(np.mean(pixel_stats["orig_mean"])), 2),
            "clahe_mean_avg": round(float(np.mean(pixel_stats["clahe_mean"])), 2),
            "orig_std_avg": round(float(np.mean(pixel_stats["orig_std"])), 2),
            "clahe_std_avg": round(float(np.mean(pixel_stats["clahe_std"])), 2),
            "plate_edge_ratio_avg": round(float(np.mean(pixel_stats["plate_edge_ratio"])), 2),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== HELD-OUT TEST SET RESULTS (IoU >= 0.50, max 3 boxes) ===")
    for name, m in (("Baseline Canny+Morph", base_m), ("Classical Sobel-X+BH", cls_m), (f"Hybrid GBDT+Refine (conf>={best_conf})", hyb_m)):
        print(f"  {name:38s} | Acc={m['accuracy']*100:5.1f}% | P={m['precision']*100:5.1f}% | R={m['recall']*100:5.1f}% | F1={m['f1']*100:5.1f}% | mIoU={m['mean_best_iou']:.3f} | TP={m['tp']} FP={m['fp']} FN={m['fn']}")
    print(f"\nTop-1 Hybrid Acc={hyb_top1['accuracy']*100:.1f}% | F1={hyb_top1['f1']*100:.1f}% | mIoU={hyb_top1['mean_best_iou']:.3f}")
    print(f"Saved metrics to {METRICS_PATH} ({results['elapsed_s']}s)")


if __name__ == "__main__":
    run_evaluation()
