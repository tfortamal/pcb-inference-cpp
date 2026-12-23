// Unit tests for the parts of the pipeline that are pure maths (no model needed).

#include "detector.h"
#include "mqtt.h"

#include <gtest/gtest.h>

#include <vector>

TEST(Iou, IdenticalBoxesGiveOne) {
    cv::Rect2f a(0, 0, 10, 10);
    EXPECT_FLOAT_EQ(iou(a, a), 1.0f);
}

TEST(Iou, SeparateBoxesGiveZero) {
    EXPECT_FLOAT_EQ(iou({0, 0, 10, 10}, {20, 20, 5, 5}), 0.0f);
}

TEST(Iou, HalfOverlap) {
    // Overlap 5x10 = 50, union 100 + 100 - 50 = 150
    EXPECT_NEAR(iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.0f / 150.0f, 1e-6);
}

TEST(Nms, KeepsMostConfidentOfOverlappingSameClass) {
    std::vector<Detection> dets = {
        {0, "missing_hole", 0.6f, {0, 0, 10, 10}},
        {0, "missing_hole", 0.9f, {1, 1, 10, 10}},
        {0, "missing_hole", 0.5f, {50, 50, 10, 10}},   // far away: kept
    };
    auto kept = nms(dets, 0.45f);
    ASSERT_EQ(kept.size(), 2u);
    EXPECT_FLOAT_EQ(kept[0].confidence, 0.9f);
    EXPECT_FLOAT_EQ(kept[1].confidence, 0.5f);
}

TEST(Nms, DoesNotSuppressDifferentClasses) {
    std::vector<Detection> dets = {
        {0, "missing_hole", 0.9f, {0, 0, 10, 10}},
        {3, "short", 0.8f, {0, 0, 10, 10}},
    };
    EXPECT_EQ(nms(dets, 0.45f).size(), 2u);
}

TEST(Letterbox, WideImageGetsPaddedTopAndBottom) {
    cv::Mat image(300, 600, CV_8UC3, cv::Scalar(0, 0, 0));   // 600 wide, 300 high
    Letterbox info{};
    cv::Mat out = letterbox(image, 640, info);
    EXPECT_EQ(out.cols, 640);
    EXPECT_EQ(out.rows, 640);
    EXPECT_NEAR(info.scale, 640.0f / 600.0f, 1e-6);
    EXPECT_NEAR(info.pad_x, 0.0f, 1e-6);
    EXPECT_NEAR(info.pad_y, 160.0f, 1e-6);   // (640 - 320) / 2
    EXPECT_EQ(out.at<cv::Vec3b>(0, 0), cv::Vec3b(114, 114, 114));   // grey border
}

TEST(Letterbox, UnletterboxIsTheInverse) {
    cv::Mat image(300, 600, CV_8UC3);
    Letterbox info{};
    letterbox(image, 640, info);
    cv::Rect2f original(100, 50, 40, 20);
    cv::Rect2f model(original.x * info.scale + info.pad_x, original.y * info.scale + info.pad_y,
                     original.width * info.scale, original.height * info.scale);
    cv::Rect2f back = unletterbox(model, info, image.size());
    EXPECT_NEAR(back.x, 100, 1e-3);
    EXPECT_NEAR(back.y, 50, 1e-3);
    EXPECT_NEAR(back.width, 40, 1e-3);
    EXPECT_NEAR(back.height, 20, 1e-3);
}

TEST(Decode, ReadsBoxAndBestClassFromYoloLayout) {
    // 2 classes, 3 anchors, layout [4 + 2][3]. Only anchor 1 is confident.
    const int A = 3;
    std::vector<float> out(6 * A, 0.0f);
    out[0 * A + 1] = 320;   // cx
    out[1 * A + 1] = 320;   // cy
    out[2 * A + 1] = 64;    // w
    out[3 * A + 1] = 32;    // h
    out[4 * A + 1] = 0.30f; // class 0 score
    out[5 * A + 1] = 0.80f; // class 1 score (best)
    Letterbox none{1.0f, 0.0f, 0.0f};
    auto dets = decode(out.data(), 2, A, 0.25f, none, cv::Size(640, 640), {"a", "b"});
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_EQ(dets[0].class_id, 1);
    EXPECT_EQ(dets[0].class_name, "b");
    EXPECT_FLOAT_EQ(dets[0].confidence, 0.80f);
    EXPECT_NEAR(dets[0].box.x, 288, 1e-4);
    EXPECT_NEAR(dets[0].box.y, 304, 1e-4);
}

TEST(Mqtt, RemainingLengthEncoding) {
    EXPECT_EQ(mqtt_remaining_length(0), std::vector<uint8_t>({0x00}));
    EXPECT_EQ(mqtt_remaining_length(127), std::vector<uint8_t>({0x7F}));
    EXPECT_EQ(mqtt_remaining_length(128), std::vector<uint8_t>({0x80, 0x01}));
    EXPECT_EQ(mqtt_remaining_length(16383), std::vector<uint8_t>({0xFF, 0x7F}));
}

TEST(Mqtt, PublishPacketLayout) {
    auto p = mqtt_publish_packet("a/b", "hi");
    // 0x30, length 7, topic length 0x00 0x03, "a/b", "hi"
    std::vector<uint8_t> expected = {0x30, 7, 0x00, 0x03, 'a', '/', 'b', 'h', 'i'};
    EXPECT_EQ(p, expected);
}

TEST(Mqtt, ConnectPacketStartsCorrectly) {
    auto p = mqtt_connect_packet("x");
    ASSERT_GE(p.size(), 9u);
    EXPECT_EQ(p[0], 0x10);
    EXPECT_EQ(std::string(p.begin() + 4, p.begin() + 8), "MQTT");
    EXPECT_EQ(p[8], 4);   // MQTT 3.1.1
}
