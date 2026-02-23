// =====================================================
// embedding_classifier.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: One-shot classification using ResNet18 CNN
//          embeddings. Uses the same preprocessing as the
//          provided utilities.cpp (getEmbedding,
//          prepEmbeddingImage) but integrated into the
//          full pipeline.
//
// Requires:
//   - ResNet18 ONNX model (resnet18-v2-7.onnx)
//   - training_data/embeddings.csv  (built on the fly)
//   - training_data/features.csv    (for comparison mode)
//
// Usage:
//   embedding_classifier <resnet18.onnx> <image> [embed.csv] [features.csv]
// =====================================================

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <map>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const int ORNET_SIZE = 224;
const int NUM_FEATURES = 9;

// ============================================================
// Data structures
// ============================================================

struct EmbeddingSample {
    std::string label;
    std::vector<float> embedding;
};

struct TrainingSample {
    std::string label;
    double features[NUM_FEATURES];
};

struct RegionFeatures {
    int label;
    cv::Point centroid;
    double orientation;
    cv::RotatedRect boundingBox;
    double percentFilled;
    double huMoments[7];
    double aspectRatio;
    float minE1, maxE1;
    float minE2, maxE2;
};

// ============================================================
// FROM SCRATCH: Thresholding
// ============================================================

void thresholdImage(const cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    if (src.channels() == 3) cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    else grey = src.clone();
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);
    dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);
    for (int i = 0; i < grey.rows; i++) {
        const uchar *gRow = grey.ptr<uchar>(i);
        uchar *dRow = dst.ptr<uchar>(i);
        for (int j = 0; j < grey.cols; j++)
            dRow[j] = (gRow[j] < thresholdValue) ? 255 : 0;
    }
}

int computeDynamicThreshold(const cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
}

// ============================================================
// FROM SCRATCH: Morphology
// ============================================================

void customErosion(const cv::Mat &src, cv::Mat &dst, int kH = 2, int kW = 2) {
    dst = cv::Mat::zeros(src.size(), CV_8UC1);
    for (int i = 0; i < src.rows; i++)
        for (int j = 0; j < src.cols; j++) {
            bool all = true;
            for (int ki = -kH; ki <= kH && all; ki++)
                for (int kj = -kW; kj <= kW && all; kj++) {
                    int ni = i + ki, nj = j + kj;
                    if (ni < 0 || ni >= src.rows || nj < 0 || nj >= src.cols) all = false;
                    else if (src.at<uchar>(ni, nj) == 0) all = false;
                }
            dst.at<uchar>(i, j) = all ? 255 : 0;
        }
}

void customDilation(const cv::Mat &src, cv::Mat &dst, int kH = 2, int kW = 2) {
    dst = cv::Mat::zeros(src.size(), CV_8UC1);
    for (int i = 0; i < src.rows; i++)
        for (int j = 0; j < src.cols; j++) {
            bool any = false;
            for (int ki = -kH; ki <= kH && !any; ki++)
                for (int kj = -kW; kj <= kW && !any; kj++) {
                    int ni = i + ki, nj = j + kj;
                    if (ni >= 0 && ni < src.rows && nj >= 0 && nj < src.cols)
                        if (src.at<uchar>(ni, nj) == 255) any = true;
                }
            dst.at<uchar>(i, j) = any ? 255 : 0;
        }
}

void morphologicalCleanup(const cv::Mat &src, cv::Mat &dst) {
    cv::Mat t1, t2;
    customErosion(src, t1); customDilation(t1, t2);
    customDilation(t2, t1); customErosion(t1, dst);
}

// ============================================================
// Feature extraction with axis projections
// ============================================================

double computeOrientation(cv::Moments &m) {
    if (m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

RegionFeatures extractLargestRegion(cv::Mat &binary, int minArea = 500) {
    RegionFeatures rf;
    rf.label = -1;
    rf.minE1 = rf.maxE1 = rf.minE2 = rf.maxE2 = 0;

    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    int bestLabel = -1, bestArea = 0;
    for (int i = 1; i < nLabels; i++) {
        int a = stats.at<int>(i, cv::CC_STAT_AREA);
        if (a > bestArea && a >= minArea) { bestArea = a; bestLabel = i; }
    }
    if (bestLabel == -1) return rf;

    rf.label = bestLabel;
    rf.centroid = cv::Point((int)centroids.at<double>(bestLabel, 0),
                            (int)centroids.at<double>(bestLabel, 1));

    cv::Mat mask = (labels == bestLabel);
    mask.convertTo(mask, CV_8U, 255);

    cv::Moments moments = cv::moments(mask, true);
    rf.orientation = computeOrientation(moments);
    cv::HuMoments(moments, rf.huMoments);

    std::vector<cv::Point> pts;
    cv::findNonZero(mask, pts);
    rf.boundingBox = cv::minAreaRect(pts);

    double boxA = rf.boundingBox.size.width * rf.boundingBox.size.height;
    rf.percentFilled = (boxA > 0) ? bestArea / boxA : 0;
    double w = rf.boundingBox.size.width, h = rf.boundingBox.size.height;
    rf.aspectRatio = (w > h) ? (h / w) : (w / h);

    double cosT = cos(rf.orientation);
    double sinT = sin(rf.orientation);
    int cx = rf.centroid.x;
    int cy = rf.centroid.y;

    rf.minE1 = 1e9f; rf.maxE1 = -1e9f;
    rf.minE2 = 1e9f; rf.maxE2 = -1e9f;

    for (const auto &pt : pts) {
        float dx = (float)(pt.x - cx);
        float dy = (float)(pt.y - cy);
        float proj1 = dx * (float)cosT + dy * (float)sinT;
        float proj2 = -dx * (float)sinT + dy * (float)cosT;
        if (proj1 < rf.minE1) rf.minE1 = proj1;
        if (proj1 > rf.maxE1) rf.maxE1 = proj1;
        if (proj2 < rf.minE2) rf.minE2 = proj2;
        if (proj2 > rf.maxE2) rf.maxE2 = proj2;
    }

    return rf;
}

void featuresToArray(const RegionFeatures &rf, double out[NUM_FEATURES]) {
    for (int i = 0; i < 7; i++) out[i] = rf.huMoments[i];
    out[7] = rf.percentFilled;
    out[8] = rf.aspectRatio;
}

// ============================================================
// Declarations for professor's utility functions (defined in utilities.cpp)
// ============================================================
int getEmbedding(cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug);
void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, int cx, int cy,
                        float theta, float minE1, float maxE1,
                        float minE2, float maxE2, int debug);

// ============================================================
// Embedding distance: Sum of Squared Differences (SSD)
// ============================================================

float embeddingSSD(const std::vector<float> &a, const std::vector<float> &b) {
    float sum = 0;
    int n = std::min(a.size(), b.size());
    for (int i = 0; i < n; i++) { float d = a[i] - b[i]; sum += d * d; }
    return sum;
}

std::vector<float> matToVector(const cv::Mat &embedding) {
    std::vector<float> vec;
    int total = embedding.total();
    const float *data = (const float *)embedding.data;
    for (int i = 0; i < total; i++) vec.push_back(data[i]);
    return vec;
}

// ============================================================
// Embedding DB I/O
// ============================================================

void saveEmbedding(const std::string &filename, const std::string &label,
                   const std::vector<float> &embedding) {
    std::ofstream file(filename, std::ios::app);
    file << label;
    for (float v : embedding) file << "," << v;
    file << std::endl;
    file.close();
}

std::vector<EmbeddingSample> loadEmbeddings(const std::string &filename) {
    std::vector<EmbeddingSample> samples;
    std::ifstream file(filename);
    if (!file.is_open()) return samples;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        EmbeddingSample s;
        std::getline(ss, s.label, ',');
        std::string val;
        while (std::getline(ss, val, ','))
            s.embedding.push_back(std::stof(val));
        samples.push_back(s);
    }
    return samples;
}

// ============================================================
// Hand-built features DB + classification (for comparison)
// ============================================================

std::vector<TrainingSample> loadTrainingData(const std::string &filename) {
    std::vector<TrainingSample> samples;
    std::ifstream file(filename);
    if (!file.is_open()) return samples;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        TrainingSample s;
        std::getline(ss, s.label, ',');
        for (int i = 0; i < NUM_FEATURES; i++) {
            std::string val; std::getline(ss, val, ',');
            s.features[i] = std::stod(val);
        }
        samples.push_back(s);
    }
    return samples;
}

void computeFeatureStdev(const std::vector<TrainingSample> &samples, double stdev[NUM_FEATURES]) {
    int n = (int)samples.size();
    if (n < 2) { for (int i = 0; i < NUM_FEATURES; i++) stdev[i] = 1.0; return; }
    double mean[NUM_FEATURES] = {0}, var[NUM_FEATURES] = {0};
    for (auto &s : samples) for (int i = 0; i < NUM_FEATURES; i++) mean[i] += s.features[i];
    for (int i = 0; i < NUM_FEATURES; i++) mean[i] /= n;
    for (auto &s : samples) for (int i = 0; i < NUM_FEATURES; i++)
        var[i] += (s.features[i] - mean[i]) * (s.features[i] - mean[i]);
    for (int i = 0; i < NUM_FEATURES; i++) {
        stdev[i] = sqrt(var[i] / (n - 1));
        if (stdev[i] < 1e-12) stdev[i] = 1.0;
    }
}

double scaledEuclidean(const double a[], const double b[], const double stdev[]) {
    double sum = 0;
    for (int i = 0; i < NUM_FEATURES; i++) { double d = (a[i] - b[i]) / stdev[i]; sum += d * d; }
    return sqrt(sum);
}

std::string classifyHandBuilt(const double query[], const std::vector<TrainingSample> &db,
                               const double stdev[], double &bestDist) {
    std::string best = "unknown"; bestDist = 1e30;
    for (auto &s : db) {
        double d = scaledEuclidean(query, s.features, stdev);
        if (d < bestDist) { bestDist = d; best = s.label; }
    }
    return best;
}

std::string classifyEmbedding(const std::vector<float> &query,
                               const std::vector<EmbeddingSample> &db,
                               float &bestDist) {
    std::string best = "unknown";
    bestDist = 1e30f;
    for (auto &s : db) {
        float d = embeddingSSD(query, s.embedding);
        if (d < bestDist) { bestDist = d; best = s.label; }
    }
    return best;
}

// ============================================================
// Drawing helpers
// ============================================================

void drawResults(cv::Mat &display, const RegionFeatures &rf,
                 const std::string &cnnLabel, float cnnDist,
                 const std::string &hbfLabel, double hbfDist,
                 bool showComparison) {
    if (rf.label == -1) return;
    cv::Point2f verts[4];
    rf.boundingBox.points(verts);
    for (int i = 0; i < 4; i++)
        cv::line(display, verts[i], verts[(i + 1) % 4], cv::Scalar(255, 0, 0), 2);
    cv::circle(display, rf.centroid, 5, cv::Scalar(0, 255, 0), -1);
    int len = 60;
    cv::Point endPt(rf.centroid.x + len * cos(rf.orientation),
                    rf.centroid.y + len * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);
    char text[256];
    snprintf(text, sizeof(text), "[CNN] %s (ssd=%.2f)", cnnLabel.c_str(), cnnDist);
    cv::putText(display, text, cv::Point(rf.centroid.x - 80, rf.centroid.y + 30),
                cv::FONT_HERSHEY_SIMPLEX, 2.6, cv::Scalar(0, 255, 255), 4);
    if (showComparison) {
        snprintf(text, sizeof(text), "[HBF] %s (d=%.2f)", hbfLabel.c_str(), hbfDist);
        cv::putText(display, text, cv::Point(rf.centroid.x - 80, rf.centroid.y + 120),
                    cv::FONT_HERSHEY_SIMPLEX, 2.6, cv::Scalar(255, 200, 0), 4);
    }
}

// ============================================================
// Main - still image one-shot embedding classifier
// ============================================================

int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::cout << "Usage: ./bin/embedding_classifier <resnet.onnx> <image> [embed.csv] [features.csv]" << std::endl;
        std::cout << "Example: ./bin/embedding_classifier resnet18-v2-7.onnx phone.png" << std::endl;
        return -1;
    }

    std::string modelPath   = argv[1];
    std::string imagePath   = argv[2];
    std::string embedDBFile = (argc >= 4) ? argv[3] : "training_data/embeddings.csv";
    std::string featFile    = (argc >= 5) ? argv[4] : "training_data/features.csv";

    // Load ResNet18
    std::cout << "Loading ResNet18 from: " << modelPath << std::endl;
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    if (net.empty()) { std::cerr << "Failed to load model." << std::endl; return -1; }
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::cout << "ResNet18 loaded." << std::endl;

    // Load embedding DB
    auto embedDB = loadEmbeddings(embedDBFile);
    std::cout << "Embedding DB: " << embedDB.size() << " samples." << std::endl;

    // Load hand-built features for comparison
    auto featDB = loadTrainingData(featFile);
    double stdev[NUM_FEATURES];
    computeFeatureStdev(featDB, stdev);
    std::cout << "Hand-built DB: " << featDB.size() << " samples." << std::endl;

    // Load image
    cv::Mat frame = cv::imread(imagePath);
    if (frame.empty()) { std::cerr << "Could not read: " << imagePath << std::endl; return -1; }

    // Pipeline
    int thresh = computeDynamicThreshold(frame);
    cv::Mat binary, cleaned;
    thresholdImage(frame, binary, thresh);
    morphologicalCleanup(binary, cleaned);

    RegionFeatures rf = extractLargestRegion(cleaned, 500);
    cv::Mat display = frame.clone();

    std::string cnnLabel = "no embed data";
    float cnnDist = 0;
    std::string hbfLabel = "";
    double hbfDist = 0;

    if (rf.label != -1) {
        // Prepare ROI using professor's utility
        cv::Mat embimage;
        prepEmbeddingImage(frame, embimage,
                           rf.centroid.x, rf.centroid.y,
                           (float)rf.orientation,
                           rf.minE1, rf.maxE1,
                           rf.minE2, rf.maxE2, 0);

        if (!embimage.empty()) {
            cv::Mat embMat;
            getEmbedding(embimage, embMat, net, 0);
            std::vector<float> embedding = matToVector(embMat);

            bool trainMode = (std::string(argv[argc-1]) == "-train");

        if (trainMode) {
            std::string label = imagePath.substr(0, imagePath.find_last_of('.'));
            label = label.substr(label.find_last_of("/\\") + 1);
            saveEmbedding(embedDBFile, label, embedding);
            embedDB.push_back({label, embedding});
            std::cout << "Saved embedding for '" << label << "'" << std::endl;
            cnnLabel = label;
        } else {
            cnnLabel = classifyEmbedding(embedding, embedDB, cnnDist);
        }
    }

        // Hand-built comparison
        if (!featDB.empty()) {
            double feats[NUM_FEATURES];
            featuresToArray(rf, feats);
            hbfLabel = classifyHandBuilt(feats, featDB, stdev, hbfDist);
        }

        drawResults(display, rf, cnnLabel, cnnDist, hbfLabel, hbfDist, !featDB.empty());
    }

    std::cout << "[CNN] Classified as: " << cnnLabel << " (ssd=" << cnnDist << ")" << std::endl;
    std::cout << "[HBF] Classified as: " << hbfLabel << " (d=" << hbfDist << ")" << std::endl;

    std::string baseName = imagePath.substr(0, imagePath.find_last_of('.'));
    std::string outPath = baseName + "_embedding.jpg";
    cv::imwrite(outPath, display);
    std::cout << "Saved: " << outPath << std::endl;

    cv::imshow("Embedding Classifier", display);
    cv::waitKey(0);

    return 0;
}