// pcb_detect: find defects on PCB images, a folder of images, a video or a camera.
//
// Examples:
//   ./pcb_detect --model models/best.onnx --source board.jpg --save out/
//   ./pcb_detect --model models/best.onnx --source test_images/ --json results.jsonl
//   ./pcb_detect --model models/best.onnx --source test_images/ --benchmark
//   ./pcb_detect --model models/best.onnx --source camera:0 --mqtt localhost:1883

#include "detector.h"
#include "mqtt.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>

namespace fs = std::filesystem;

struct Options {
    std::string model, source, json_path, save_dir, mqtt, topic = "factory/pcb/defects";
    float conf = 0.25f, iou = 0.45f;
    bool benchmark = false;
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + arg);
            return argv[++i];
        };
        if (arg == "--model") o.model = next();
        else if (arg == "--source") o.source = next();
        else if (arg == "--json") o.json_path = next();
        else if (arg == "--save") o.save_dir = next();
        else if (arg == "--mqtt") o.mqtt = next();
        else if (arg == "--topic") o.topic = next();
        else if (arg == "--conf") o.conf = std::stof(next());
        else if (arg == "--iou") o.iou = std::stof(next());
        else if (arg == "--benchmark") o.benchmark = true;
        else throw std::runtime_error("unknown option " + arg);
    }
    if (o.model.empty() || o.source.empty()) throw std::runtime_error("--model and --source are required");
    return o;
}

// One line of JSON per image: easy to read back in Python or send over MQTT.
std::string to_json(const std::string& name, const std::vector<Detection>& dets, const StepTimes& t) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(2);
    s << "{\"image\":\"" << name << "\",\"defects\":[";
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        s << (i ? "," : "") << "{\"class\":\"" << d.class_name << "\",\"confidence\":" << std::setprecision(4)
          << d.confidence << std::setprecision(2) << ",\"box\":[" << d.box.x << "," << d.box.y << ","
          << d.box.x + d.box.width << "," << d.box.y + d.box.height << "]}";
    }
    s << "],\"ms\":{\"preprocess\":" << t.preprocess << ",\"inference\":" << t.inference
      << ",\"decode\":" << t.decode << ",\"nms\":" << t.nms << "}}";
    return s.str();
}

void draw(cv::Mat& image, const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        cv::rectangle(image, d.box, cv::Scalar(0, 0, 255), 2);
        std::ostringstream label;
        label << d.class_name << " " << std::fixed << std::setprecision(2) << d.confidence;
        cv::putText(image, label.str(), cv::Point(int(d.box.x), std::max(12, int(d.box.y) - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
    }
}

std::vector<std::string> list_images(const std::string& source) {
    std::vector<std::string> files;
    if (fs::is_directory(source)) {
        for (const auto& entry : fs::directory_iterator(source)) {
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(entry.path().string());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(source);
    }
    return files;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

void print_timing_summary(const std::vector<StepTimes>& all) {
    std::map<std::string, std::vector<double>> by_step;
    for (const auto& t : all) {
        by_step["1 preprocess"].push_back(t.preprocess);
        by_step["2 inference"].push_back(t.inference);
        by_step["3 decode"].push_back(t.decode);
        by_step["4 nms"].push_back(t.nms);
        by_step["total"].push_back(t.total());
    }
    std::cout << "\nTiming over " << all.size() << " images (milliseconds)\n";
    std::cout << std::left << std::setw(14) << "step" << std::setw(10) << "mean" << "median\n";
    for (auto& [step, values] : by_step) {
        double mean = 0;
        for (double x : values) mean += x;
        mean /= values.size();
        std::cout << std::left << std::setw(14) << step << std::fixed << std::setprecision(2)
                  << std::setw(10) << mean << median(values) << "\n";
    }
    double total = median(by_step["total"]);
    std::cout << "Throughput at median total: " << std::setprecision(1) << 1000.0 / total << " images/s\n";
}

int run_video(Detector& detector, const Options& o, MqttPublisher* mqtt) {
    cv::VideoCapture capture;
    if (o.source.rfind("camera:", 0) == 0) capture.open(std::stoi(o.source.substr(7)));
    else capture.open(o.source);
    if (!capture.isOpened()) throw std::runtime_error("cannot open " + o.source);

    std::vector<StepTimes> times;
    cv::Mat frame;
    int frame_number = 0;
    auto start = std::chrono::steady_clock::now();
    while (capture.read(frame)) {
        StepTimes t;
        auto dets = detector.detect(frame, &t);
        times.push_back(t);
        if (mqtt && !dets.empty()) mqtt->publish(o.topic, to_json("frame_" + std::to_string(frame_number), dets, t));
        draw(frame, dets);
        cv::imshow("pcb_detect (press q to quit)", frame);
        if (cv::waitKey(1) == 'q') break;
        ++frame_number;
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    print_timing_summary(times);
    std::cout << "Sustained: " << frame_number / seconds << " frames/s including display\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        Options o = parse_args(argc, argv);
        Detector detector(o.model, o.conf, o.iou);

        std::unique_ptr<MqttPublisher> mqtt;
        if (!o.mqtt.empty()) {
            auto colon = o.mqtt.find(':');
            mqtt = std::make_unique<MqttPublisher>(o.mqtt.substr(0, colon), std::stoi(o.mqtt.substr(colon + 1)),
                                                   "pcb_detect");
            std::cout << "Publishing defects to MQTT topic " << o.topic << "\n";
        }

        bool is_video = o.source.rfind("camera:", 0) == 0 || o.source.size() > 4 &&
                        (o.source.substr(o.source.size() - 4) == ".mp4" || o.source.substr(o.source.size() - 4) == ".avi");
        if (is_video) return run_video(detector, o, mqtt.get());

        auto files = list_images(o.source);
        if (o.benchmark && !files.empty()) {   // warm-up: the first runs are always slower
            cv::Mat first = cv::imread(files[0]);
            for (int i = 0; i < 5; ++i) detector.detect(first);
        }

        std::ofstream json_file;
        if (!o.json_path.empty()) json_file.open(o.json_path);
        if (!o.save_dir.empty()) fs::create_directories(o.save_dir);

        std::vector<StepTimes> times;
        int total_defects = 0;
        for (const auto& path : files) {
            cv::Mat image = cv::imread(path);
            if (image.empty()) {
                std::cerr << "skipping unreadable " << path << "\n";
                continue;
            }
            StepTimes t;
            auto dets = detector.detect(image, &t);
            times.push_back(t);
            total_defects += int(dets.size());
            std::string name = fs::path(path).filename().string();
            std::string line = to_json(name, dets, t);
            if (json_file.is_open()) json_file << line << "\n";
            if (mqtt && !dets.empty()) mqtt->publish(o.topic, line);
            if (!o.save_dir.empty()) {
                draw(image, dets);
                cv::imwrite((fs::path(o.save_dir) / name).string(), image);
            }
            if (files.size() == 1) std::cout << line << "\n";
        }
        std::cout << "Images: " << times.size() << ", defects found: " << total_defects << "\n";
        if (times.size() > 1 || o.benchmark) print_timing_summary(times);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
