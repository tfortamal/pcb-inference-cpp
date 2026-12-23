"""Precision and recall against the hand-made labels (YOLO format).

A detection is correct when its class matches a label and IoU >= 0.5, each
label used at most once.

  python python/accuracy.py full_fp32.jsonl <labels_dir> <images_dir>
"""
import json
import sys
from pathlib import Path

import cv2

from compare import iou

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
results_path, labels_dir, images_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])

true_pos = n_pred = n_label = 0
for line in open(results_path):
    r = json.loads(line)
    h, w = cv2.imread(str(images_dir / r["image"])).shape[:2]
    labels = []
    label_file = labels_dir / (Path(r["image"]).stem + ".txt")
    for row in label_file.read_text().split("\n") if label_file.exists() else []:
        if row.strip():
            c, cx, cy, bw, bh = map(float, row.split())
            labels.append((CLASSES[int(c)], [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    n_label += len(labels)
    n_pred += len(r["defects"])
    for d in sorted(r["defects"], key=lambda d: -d["confidence"]):
        match = next((l for l in labels if l[0] == d["class"] and iou(l[1], d["box"]) >= 0.5), None)
        if match:
            true_pos += 1
            labels.remove(match)

print(f"{results_path}: precision {true_pos / n_pred:.3f}, recall {true_pos / n_label:.3f} "
      f"({true_pos} correct of {n_pred} detections, {n_label} labels)")
