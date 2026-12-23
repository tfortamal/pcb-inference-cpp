"""Run the same model in Python (Ultralytics, the library it was trained with) and
save detections in the same JSON-lines format as the C++ program.

  python python/reference.py models/best-fp32.onnx sample200 python_results.jsonl
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

model_path, image_dir, out_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
model = YOLO(model_path, task="detect")

with open(out_path, "w") as out:
    for image in sorted(image_dir.glob("*.jpg")):
        result = model.predict(str(image), imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]
        defects = [
            {"class": result.names[int(c)], "confidence": float(p), "box": [float(v) for v in xyxy]}
            for xyxy, c, p in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)
        ]
        out.write(json.dumps({"image": image.name, "defects": defects}) + "\n")
print("saved", out_path)
