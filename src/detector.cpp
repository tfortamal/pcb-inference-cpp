#include "detector.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

const std::vector<std::string> Detector::kClassNames = {
    "missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"};

namespace {
double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace

cv::Mat letterbox(const cv::Mat& image, int size, Letterbox& info) {
    info.scale = std::min(size / float(image.cols), size / float(image.rows));
    int new_w = int(std::round(image.cols * info.scale));
    int new_h = int(std::round(image.rows * info.scale));
    info.pad_x = (size - new_w) / 2.0f;
    info.pad_y = (size - new_h) / 2.0f;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    cv::Mat out(size, size, image.type(), cv::Scalar(114, 114, 114));   // Ultralytics' grey
    resized.copyTo(out(cv::Rect(int(info.pad_x), int(info.pad_y), new_w, new_h)));
    return out;
}

cv::Rect2f unletterbox(const cv::Rect2f& box, const Letterbox& info, cv::Size original) {
    float x1 = (box.x - info.pad_x) / info.scale;
    float y1 = (box.y - info.pad_y) / info.scale;
    float x2 = (box.x + box.width - info.pad_x) / info.scale;
    float y2 = (box.y + box.height - info.pad_y) / info.scale;
    // Keep the box inside the image.
    x1 = std::clamp(x1, 0.0f, float(original.width));
    x2 = std::clamp(x2, 0.0f, float(original.width));
    y1 = std::clamp(y1, 0.0f, float(original.height));
    y2 = std::clamp(y2, 0.0f, float(original.height));
    return {x1, y1, x2 - x1, y2 - y1};
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    float intersection = (a & b).area();
    float union_area = a.area() + b.area() - intersection;
    return union_area > 0 ? intersection / union_area : 0.0f;
}

std::vector<Detection> nms(std::vector<Detection> detections, float iou_threshold) {
    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });
    std::vector<Detection> kept;
    for (const auto& candidate : detections) {
        bool overlaps = false;
        for (const auto& k : kept) {
            if (k.class_id == candidate.class_id && iou(k.box, candidate.box) > iou_threshold) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) kept.push_back(candidate);
    }
    return kept;
}

std::vector<Detection> decode(const float* output, int num_classes, int num_anchors,
                              float conf_threshold, const Letterbox& info, cv::Size original,
                              const std::vector<std::string>& class_names) {
    // Output layout: row 0..3 = box centre x, centre y, width, height; row 4.. = class scores.
    // Value for row r and anchor a is output[r * num_anchors + a].
    std::vector<Detection> detections;
    for (int a = 0; a < num_anchors; ++a) {
        int best_class = 0;
        float best_score = 0.0f;
        for (int c = 0; c < num_classes; ++c) {
            float score = output[(4 + c) * num_anchors + a];
            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }
        if (best_score < conf_threshold) continue;

        float cx = output[0 * num_anchors + a];
        float cy = output[1 * num_anchors + a];
        float w = output[2 * num_anchors + a];
        float h = output[3 * num_anchors + a];
        cv::Rect2f model_box(cx - w / 2, cy - h / 2, w, h);
        detections.push_back({best_class, class_names.at(best_class), best_score,
                              unletterbox(model_box, info, original)});
    }
    return detections;
}

Detector::Detector(const std::string& model_path, float conf_threshold, float iou_threshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "pcb"),
      session_(env_, model_path.c_str(), Ort::SessionOptions{}),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold) {
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
}

std::vector<Detection> Detector::detect(const cv::Mat& image, StepTimes* times) {
    StepTimes t;

    // 1. Preprocess
    auto start = std::chrono::steady_clock::now();
    Letterbox info{};
    cv::Mat boxed = letterbox(image, kInputSize, info);
    cv::Mat rgb;
    cv::cvtColor(boxed, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);                             // HWC -> three HxW planes
    std::vector<float> input(3 * kInputSize * kInputSize);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input.data() + c * kInputSize * kInputSize, channels[c].ptr<float>(),
                    kInputSize * kInputSize * sizeof(float));
    }
    t.preprocess = ms_since(start);

    // 2. Inference
    start = std::chrono::steady_clock::now();
    std::vector<int64_t> shape = {1, 3, kInputSize, kInputSize};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                        shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
    t.inference = ms_since(start);

    // 3. Decode
    start = std::chrono::steady_clock::now();
    auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();   // [1, 10, 8400]
    int num_classes = int(out_shape[1]) - 4;
    int num_anchors = int(out_shape[2]);
    auto raw = decode(outputs[0].GetTensorData<float>(), num_classes, num_anchors,
                      conf_threshold_, info, image.size(), kClassNames);
    t.decode = ms_since(start);

    // 4. NMS
    start = std::chrono::steady_clock::now();
    auto result = nms(raw, iou_threshold_);
    t.nms = ms_since(start);

    if (times) *times = t;
    return result;
}
