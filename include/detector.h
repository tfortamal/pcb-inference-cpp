// PCB defect detector: runs a YOLOv8 ONNX model with ONNX Runtime.
//
// The work for one image is split into four steps so each can be timed:
//   1. preprocess:  letterbox to 640x640, BGR -> RGB, scale to 0..1, HWC -> CHW
//   2. inference:   ONNX Runtime runs the network
//   3. decode:      turn the raw 10 x 8400 output into boxes above a confidence
//   4. nms:         remove overlapping boxes of the same class
#pragma once

#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Detection {
    int class_id;
    std::string class_name;
    float confidence;
    cv::Rect2f box;   // in original image pixels
};

// How a letterboxed 640x640 image maps back to the original image.
struct Letterbox {
    float scale;   // original pixels * scale = model pixels
    float pad_x;   // grey border added on the left
    float pad_y;   // grey border added on the top
};

struct StepTimes {   // milliseconds
    double preprocess = 0, inference = 0, decode = 0, nms = 0;
    double total() const { return preprocess + inference + decode + nms; }
};

// ---- small pure functions (unit tested in tests/test_detector.cpp) ----

// Resize keeping the aspect ratio and pad with grey to size x size, like Ultralytics does.
cv::Mat letterbox(const cv::Mat& image, int size, Letterbox& info);

// Map a box from model (letterboxed) coordinates back to original image coordinates.
cv::Rect2f unletterbox(const cv::Rect2f& box, const Letterbox& info, cv::Size original);

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

// Keep the most confident box and drop others of the same class that overlap it too much.
std::vector<Detection> nms(std::vector<Detection> detections, float iou_threshold);

// Read YOLOv8 output [4 + num_classes, num_anchors] (row-major) into detections.
std::vector<Detection> decode(const float* output, int num_classes, int num_anchors,
                              float conf_threshold, const Letterbox& info, cv::Size original,
                              const std::vector<std::string>& class_names);

// ---- the detector ----

class Detector {
public:
    Detector(const std::string& model_path, float conf_threshold = 0.25f, float iou_threshold = 0.45f);
    std::vector<Detection> detect(const cv::Mat& image, StepTimes* times = nullptr);

    static const std::vector<std::string> kClassNames;
    static constexpr int kInputSize = 640;

private:
    Ort::Env env_;
    Ort::Session session_;
    std::string input_name_, output_name_;
    float conf_threshold_, iou_threshold_;
};
