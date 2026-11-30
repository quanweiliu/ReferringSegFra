"""Native-grid, ignore-aware query metrics and group summaries."""
from collections import defaultdict

import numpy as np


def binary_metrics(prediction, target, ignore):
    prediction, target, ignore = (np.asarray(a, dtype=bool) for a in (prediction, target, ignore))
    if prediction.shape != target.shape or ignore.shape != target.shape or target.ndim != 2:
        raise ValueError("Prediction, target and ignore must share their native HxW grid")
    if ignore.all():
        raise ValueError("Cannot score a query with no valid pixels")
    prediction = prediction & ~ignore
    target = target & ~ignore
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    union = tp + fp + fn
    return {"intersection_px": tp, "union_px": union, "false_positive_px": fp, "false_negative_px": fn,
            "target_area_px": tp + fn, "predicted_area_px": tp + fp,
            "valid_pixels": int((~ignore).sum()), "ignored_pixels": int(ignore.sum()),
            "iou": tp / union if union else 1.0,
            "dice": 2 * tp / (2 * tp + fp + fn) if union else 1.0,
            "precision": tp / (tp + fp) if tp + fp else float(not target.any()),
            "recall": tp / (tp + fn) if tp + fn else 1.0}


def summarize(records):
    if not records:
        raise ValueError("No queries evaluated")
    intersection = sum(r["intersection_px"] for r in records)
    union = sum(r["union_px"] for r in records)
    mean_iou = float(np.mean([r["iou"] for r in records]))
    return {"queries": len(records), "images": len({r["image_id"] for r in records}),
            "gIoU": mean_iou, "mean_query_iou": mean_iou,
            "cIoU": intersection / union if union else 1.0,
            "intersection_px": intersection, "union_px": union,
            "mean_query_dice": float(np.mean([r["dice"] for r in records])),
            "mean_query_precision": float(np.mean([r["precision"] for r in records])),
            "mean_query_recall": float(np.mean([r["recall"] for r in records])),
            "precision_at_iou": {str(t): sum(r["iou"] >= t for r in records) / len(records) for t in (0.5, 0.7, 0.9)},
            "empty_prediction_rate": sum(r["predicted_area_px"] == 0 for r in records) / len(records),
            "missing_seg_token_rate": (sum(r.get("seg_tokens") == 0 for r in records) / len(records)
                                       if all(r.get("seg_tokens") is not None for r in records) else None)}


def grouped_summary(records):
    result = {"overall": summarize(records), "groups": {}}
    for key in ("class_name", "task_family", "answer_cardinality", "source_scene", "rotation_degrees_ccw"):
        groups = defaultdict(list)
        for row in records:
            groups[str(row[key])].append(row)
        result["groups"][key] = {name: summarize(rows) for name, rows in sorted(groups.items())}
    return result
