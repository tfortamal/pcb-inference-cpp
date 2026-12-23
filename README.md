# PCB Defect Detection in C++ (ONNX Runtime + OpenCV + MQTT)

A C++17 command-line program that finds six kinds of defect on printed circuit boards (missing hole, mouse bite, open circuit, short, spur, spurious copper). It uses the YOLOv8n model from my [PCB-Defect-Detection](https://github.com/tfortamal/PCB-Defect-Detection) project and publishes every defect as an **MQTT** message, the way a vision station reports to a factory system.

![Example detection](docs/example-detection.jpg)

## Results

Measured on an Apple M1 (8 GB) with ONNX Runtime 1.32 (CPU), 640x640 input, confidence 0.25, IoU 0.45.

**The C++ port matches the Python reference exactly**

| Check (200 test images) | Result |
|---|---|
| Defects found by Python (Ultralytics, same ONNX model) | 384 |
| Defects found by C++ | 384 |
| Python boxes matched by C++ (same class, IoU >= 0.9) | **384 / 384 (100%)** |
| Images with identical results | 200 / 200 |

**Accuracy against the hand-made labels (all 2,127 test images, IoU >= 0.5, class must match)**

| Model | Size | Precision | Recall |
|---|---|---|---|
| FP32 | 12.3 MB | 0.898 | 0.899 |
| INT8 (dynamic quantization) | 3.4 MB | 0.897 | 0.879 |

**Time per image, by step (median, 2,127 images, after 5 warm-up runs)**

| Step | FP32 | INT8 |
|---|---|---|
| 1. Preprocess (letterbox, colour, layout) | 1.5 ms | 1.6 ms |
| 2. Inference (ONNX Runtime) | 47.3 ms | 39.7 ms |
| 3. Decode (8,400 candidates to boxes) | 0.04 ms | 0.04 ms |
| 4. NMS | < 0.01 ms | < 0.01 ms |
| **Total** | **48.9 ms (20 images/s)** | **41.4 ms (24 images/s)** |

What the numbers say:
- Inference is 97% of the time. Speeding up the C++ around it would not help; the model or the hardware is the lever.
- INT8 is 4x smaller and here about 15-25% faster, for 2 points of recall. In my earlier Python benchmark (ONNX Runtime 1.23), INT8 ran **5x slower** than FP32 on the same Mac. The runtime version and the CPU decide the result, so **latency must be measured on the target device and runtime**.
- Timings vary by about 30% between runs on a laptop (heat, other apps). Run the benchmark twice; alternating INT8 and FP32 runs gave INT8 37-40 ms vs FP32 52-53 ms.

## What the program does

```
image / folder / video / camera
   -> 1. letterbox to 640x640 (keep aspect ratio, grey padding, like Ultralytics)
   -> 2. ONNX Runtime inference
   -> 3. decode the 10 x 8400 output (4 box values + 6 class scores per candidate)
   -> 4. per-class non-maximum suppression
   -> JSON line per image  ->  file, MQTT topic, and/or annotated image
```

This grew out of my first C++ evaluation code for the PCB project. Changes from that version: letterboxing instead of stretching to 640x640, which matches how Ultralytics prepares images, so the C++ results equal the Python ones; class names in the output; per-class NMS; per-step timing; MQTT output; unit tests and CI.

## Build and run

macOS (Homebrew):

```bash
brew install cmake opencv onnxruntime googletest
cmake -S . -B build && cmake --build build -j
(cd build && ctest)                     # 11 unit tests
```

Linux: install `libopencv-dev libgtest-dev cmake`, download an ONNX Runtime release and pass `-DONNXRUNTIME_ROOT=/path/to/it` (see `.github/workflows/ci.yml`).

Put the exported model in `models/` (from the PCB-Defect-Detection project), then:

```bash
./build/pcb_detect --model models/best-fp32.onnx --source board.jpg --save out/
./build/pcb_detect --model models/best-fp32.onnx --source test_images/ --json results.jsonl
./build/pcb_detect --model models/best-int8.onnx --source test_images/ --benchmark
./build/pcb_detect --model models/best-fp32.onnx --source camera:0
```

### MQTT

```bash
brew install mosquitto && mosquitto -p 1883 &          # a local broker
mosquitto_sub -t factory/pcb/defects &                 # watch the messages
./build/pcb_detect --model models/best-fp32.onnx --source test_images/ --mqtt localhost:1883
```

Each image with at least one defect sends a message such as:

```json
{"image":"board_017.jpg","defects":[{"class":"missing_hole","confidence":0.8620,"box":[184.99,267.46,224.24,303.28]}],
 "ms":{"preprocess":1.45,"inference":36.59,"decode":0.03,"nms":0.00}}
```

The MQTT client (`src/mqtt.cpp`) is about 100 lines and written by hand so the protocol is visible: a CONNECT packet, a CONNACK check, and QoS 0 PUBLISH packets. For production I would use Eclipse Paho or libmosquitto, which handle reconnects and higher QoS.

### Checking C++ against Python

```bash
python python/reference.py models/best-fp32.onnx sample_images python.jsonl
./build/pcb_detect --model models/best-fp32.onnx --source sample_images --json cpp.jsonl
python python/compare.py cpp.jsonl python.jsonl
python python/accuracy.py cpp.jsonl <labels_dir> <images_dir>
```

## Code layout

```
include/detector.h   the pipeline steps and the Detector class
src/detector.cpp     letterbox, decode, NMS, ONNX Runtime session
include/mqtt.h       MQTT packet builders and publisher
src/mqtt.cpp
src/main.cpp         command-line program: images, folders, video, camera, JSON, MQTT, benchmark
tests/               GoogleTest unit tests (IoU, NMS, letterbox round trip, YOLO decode, MQTT packets)
python/              reference run, C++ vs Python comparison, accuracy against labels
```

## Next steps

- Benchmark on an edge board (Raspberry Pi 5 or Jetson) to put the INT8 question to the real target.
- Capture on its own thread with a small frame queue, and count dropped frames at line speed.
- OPC UA output for plants that use it instead of MQTT.

Built with AI-assisted development (Claude Code). MIT licence.
