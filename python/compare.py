"""Check that the C++ program finds the same defects as the Python reference.

A C++ box "matches" a Python box when the class is the same and they overlap
with IoU >= 0.9. Reports how many boxes match and on how many images every
box matches.

  python python/compare.py cpp_results.jsonl python_results.jsonl
"""
import json
import sys


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def load(path):
    return {r["image"]: r["defects"] for r in map(json.loads, open(path))}


if __name__ == "__main__":
    cpp, py = load(sys.argv[1]), load(sys.argv[2])
    matched = total_py = total_cpp = identical_images = 0
    for image, py_boxes in py.items():
        cpp_boxes = list(cpp.get(image, []))
        total_py += len(py_boxes)
        total_cpp += len(cpp_boxes)
        image_matched = 0
        for p in py_boxes:
            best = max(cpp_boxes, key=lambda c: iou(c["box"], p["box"]) if c["class"] == p["class"] else -1, default=None)
            if best and best["class"] == p["class"] and iou(best["box"], p["box"]) >= 0.9:
                matched += 1
                image_matched += 1
                cpp_boxes.remove(best)
        identical_images += image_matched == len(py_boxes) and not cpp_boxes

    print(f"Images compared:              {len(py)}")
    print(f"Boxes found by Python:        {total_py}")
    print(f"Boxes found by C++:           {total_cpp}")
    print(f"Python boxes matched by C++:  {matched}/{total_py} = {matched / max(total_py, 1):.1%}")
    print(f"Images with identical results: {identical_images}/{len(py)} = {identical_images / max(len(py), 1):.1%}")
