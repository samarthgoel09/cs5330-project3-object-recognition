// =====================================================
// embedding_classifier.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: One-shot classification using ResNet18 CNN
//          embeddings. Uses the same preprocessing as the
//          provided utilities.cpp (getEmbedding,
//          prepEmbeddingImage) but integrated into the
//          full pipeline.
//
// Requires:
//   - ResNet18 ONNX model (resnet18.onnx)
//   - training_data/embeddings.csv  (built on the fly)
//   - training_data/features.csv    (for comparison mode)
//
// Usage:
//   embedding_classifier <resnet18.onnx> [embed.csv] [features.csv]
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

// ============================================================
// Constants
// ============================================================
const int EMBED_DIM = 512;       // ResNet18 embedding size
const int ORNET_SIZE = 224;      // Network input size
const int NUM_FEATURES = 9;      // Hand-built feature count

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
    double orientation;       // theta in radians
    cv::RotatedRect boundingBox;
    double percentFilled;
    double huMoments[7];
    double aspectRatio;
    // Axis projections for embedding ROI extraction
    float minE1, maxE1;       // min/max along primary axis
    float minE2, maxE2;       // min/max along secondary axis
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
    customErosion(src, t1); customDilation(t1, t2);   // opening
    customDilation(t2, t1); customErosion(t1, dst);    // closing
}

// ============================================================
// Feature extraction with axis projections
// ============================================================

double computeOrientation(cv::Moments &m) {
    if (m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

/*
 * Extract features from the largest region, including the
 * min/max projections along primary and secondary axes needed
 * for prepEmbeddingImage-style ROI extraction.
 */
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

    // Compute projections along primary (e1) and secondary (e2) axes
    // e1 = (cos(theta), sin(theta))   — primary axis (least central moment)
    // e2 = (-sin(theta), cos(theta))  — secondary axis
    double cosT = cos(rf.orientation);
    double sinT = sin(rf.orientation);
    int cx = rf.centroid.x;
    int cy = rf.centroid.y;

    rf.minE1 = 1e9f;  rf.maxE1 = -1e9f;
    rf.minE2 = 1e9f;  rf.maxE2 = -1e9f;

    for (const auto &pt : pts) {
        float dx = (float)(pt.x - cx);
        float dy = (float)(pt.y - cy);

        // Project onto primary axis
        float proj1 = dx * (float)cosT + dy * (float)sinT;
        // Project onto secondary axis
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
// ROI extraction — matches professor's prepEmbeddingImage()
//
// Rotates the original image so the region's primary axis
// aligns with X, then crops the bounding box using the
// min/max projections along both axes.
// ============================================================

void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage,
                        int cx, int cy, float theta,
                        float minE1, float maxE1,
                        float minE2, float maxE2,
                        int debug = 0) {
    // Rotate image to align primary axis with x-axis
    cv::Mat rotatedImage;
    cv::Mat M = cv::getRotationMatrix2D(cv::Point2f((float)cx, (float)cy),
                                         -theta * 180.0f / (float)M_PI, 1.0);

    // Make canvas large enough so nothing gets clipped
    int largest = frame.cols > frame.rows ? frame.cols : frame.rows;
    largest = (int)(1.414 * largest);
    cv::warpAffine(frame, rotatedImage, M, cv::Size(largest, largest));

    if (debug) {
        cv::imshow("rotated", rotatedImage);
    }

    // Compute ROI from axis projections
    int left   = cx + (int)minE1;
    int top    = cy - (int)maxE2;
    int width  = (int)maxE1 - (int)minE1;
    int height = (int)maxE2 - (int)minE2;

    // Bounds check
    if (left < 0)   { width += left; left = 0; }
    if (top  < 0)   { height += top; top = 0; }
    if (left + width  >= rotatedImage.cols) width  = (rotatedImage.cols - 1) - left;
    if (top  + height >= rotatedImage.rows) height = (rotatedImage.rows - 1) - top;

    if (width <= 0 || height <= 0) {
        // Fallback: center crop
        int side = std::min(rotatedImage.rows, rotatedImage.cols) / 4;
        left = rotatedImage.cols / 2 - side / 2;
        top  = rotatedImage.rows / 2 - side / 2;
        width = height = side;
    }

    if (debug) {
        printf("ROI box: %d %d %d %d\n", left, top, width, height);
    }

    cv::Rect objroi(left, top, width, height);
    cv::Mat extractedImage(rotatedImage, objroi);

    if (debug) {
        cv::imshow("extracted", extractedImage);
    }

    extractedImage.copyTo(embimage);
}

// ============================================================
// getEmbedding — matches professor's utilities exactly
//
// Preprocessing:
//   - Resize to 224x224
//   - blobFromImage with scale = (1/255) * (1/0.226),
//     mean = (124, 116, 104), swapRB = true
//   - Forward through "onnx_node!resnetv22_flatten0_reshape0"
//     to get the 512-dim embedding
// ============================================================

int getEmbedding(cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug = 0) {
    cv::Mat blob;
    cv::Mat resized;

    cv::resize(src, resized, cv::Size(ORNET_SIZE, ORNET_SIZE));

    cv::dnn::blobFromImage(resized,
                            blob,
                            (1.0 / 255.0) * (1.0 / 0.226),  // scale factor
                            cv::Size(ORNET_SIZE, ORNET_SIZE),
                            cv::Scalar(124, 116, 104),         // subtract mean (BGR)
                            true,   // swapRB
                            false,  // no center crop
                            CV_32F);

    net.setInput(blob);
    embedding = net.forward("onnx_node!resnetv22_flatten0_reshape0");

    if (debug) {
        std::cout << "Embedding shape: " << embedding.size() << std::endl;
        std::cout << embedding << std::endl;
    }

    return 0;
}

// ============================================================
// Embedding distance: Sum of Squared Differences (SSD)
// ============================================================

float embeddingSSD(const std::vector<float> &a, const std::vector<float> &b) {
    float sum = 0;
    int n = std::min(a.size(), b.size());
    for (int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

// ============================================================
// Convert cv::Mat embedding to vector<float>
// ============================================================

std::vector<float> matToVector(const cv::Mat &embedding) {
    std::vector<float> vec;
    // Embedding is typically [1, 512]
    int total = embedding.total();
    const float *data = (const float *)embedding.data;
    for (int i = 0; i < total; i++)
        vec.push_back(data[i]);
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

// ============================================================
// Classify with embedding (SSD nearest neighbor)
// ============================================================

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

    // Bounding box
    cv::Point2f verts[4];
    rf.boundingBox.points(verts);
    for (int i = 0; i < 4; i++)
        cv::line(display, verts[i], verts[(i + 1) % 4], cv::Scalar(255, 0, 0), 2);

    // Centroid
    cv::circle(display, rf.centroid, 5, cv::Scalar(0, 255, 0), -1);

    // Orientation axis
    int len = 60;
    cv::Point endPt(rf.centroid.x + len * cos(rf.orientation),
                    rf.centroid.y + len * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);

    // CNN label
    char text[256];
    sprintf(text, "[CNN] %s (ssd=%.2f)", cnnLabel.c_str(), cnnDist);
    cv::putText(display, text,
                cv::Point(rf.centroid.x - 80, rf.centroid.y - 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);

    // Hand-built features label (comparison)
    if (showComparison) {
        sprintf(text, "[HBF] %s (d=%.2f)", hbfLabel.c_str(), hbfDist);
        cv::putText(display, text,
                    cv::Point(rf.centroid.x - 80, rf.centroid.y + 20),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 200, 0), 2);
    }
}

// ============================================================
// Main — real-time one-shot embedding classifier
// ============================================================

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cout << "Usage: embedding_classifier <resnet18.onnx> [embed.csv] [features.csv]" << std::endl;
        std::cout << "\n  resnet18.onnx   - ResNet18 ONNX model file" << std::endl;
        std::cout << "  embed.csv       - Embedding training DB (default: training_data/embeddings.csv)" << std::endl;
        std::cout << "  features.csv    - Hand-built features DB for comparison (default: training_data/features.csv)" << std::endl;
        return -1;
    }

    std::string modelPath   = argv[1];
    std::string embedDBFile = (argc >= 3) ? argv[2] : "training_data/embeddings.csv";
    std::string featFile    = (argc >= 4) ? argv[3] : "training_data/features.csv";

    // Load ResNet18
    std::cout << "Loading ResNet18 from: " << modelPath << std::endl;
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    if (net.empty()) {
        std::cerr << "Failed to load: " << modelPath << std::endl;
        return -1;
    }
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

    // Open camera
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) { std::cerr << "Cannot open camera." << std::endl; return -1; }

    cv::namedWindow("Embedding Classifier", cv::WINDOW_AUTOSIZE);
    int manualThreshold = 128;
    cv::createTrackbar("Threshold", "Embedding Classifier", &manualThreshold, 255);

    bool compareMode = !featDB.empty();
    bool showROI = false;

    std::cout << "\n=== One-Shot Embedding Classifier ===" << std::endl;
    std::cout << "  Model: ResNet18 (512-dim, layer: resnetv22_flatten0_reshape0)" << std::endl;
    std::cout << "  Distance: Sum of Squared Differences (SSD)" << std::endl;
    std::cout << "  Comparison mode: " << (compareMode ? "ON" : "OFF") << std::endl;
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  n - Add new embedding training sample (one-shot)" << std::endl;
    std::cout << "  c - Toggle comparison mode (CNN vs hand-built)" << std::endl;
    std::cout << "  v - Toggle ROI preview window" << std::endl;
    std::cout << "  s - Save screenshot + ROI image" << std::endl;

    cv::Mat frame, binary, cleaned;

    for (;;) {
        cap >> frame;
        if (frame.empty()) break;

        int thresh = computeDynamicThreshold(frame);
        thresholdImage(frame, binary, std::max(thresh, manualThreshold));
        morphologicalCleanup(binary, cleaned);

        RegionFeatures rf = extractLargestRegion(cleaned, 500);
        cv::Mat display = frame.clone();

        std::string cnnLabel = "no embed data";
        float cnnDist = 0;
        std::string hbfLabel = "";
        double hbfDist = 0;

        if (rf.label != -1) {
            // --- Step A-C: Prepare ROI using professor's method ---
            cv::Mat embimage;
            prepEmbeddingImage(frame, embimage,
                               rf.centroid.x, rf.centroid.y,
                               (float)rf.orientation,
                               rf.minE1, rf.maxE1,
                               rf.minE2, rf.maxE2, 0);

            if (showROI && !embimage.empty()) {
                cv::Mat roiDisplay;
                cv::resize(embimage, roiDisplay, cv::Size(224, 224));
                cv::imshow("ROI (224x224)", roiDisplay);
            }

            // --- Step D-E: Compute embedding ---
            if (!embimage.empty()) {
                cv::Mat embMat;
                getEmbedding(embimage, embMat, net, 0);
                std::vector<float> embedding = matToVector(embMat);

                // Classify with embedding
                if (!embedDB.empty()) {
                    cnnLabel = classifyEmbedding(embedding, embedDB, cnnDist);
                }
            }

            // Hand-built features classification (for comparison)
            if (compareMode && !featDB.empty()) {
                double feats[NUM_FEATURES];
                featuresToArray(rf, feats);
                hbfLabel = classifyHandBuilt(feats, featDB, stdev, hbfDist);
            }

            drawResults(display, rf, cnnLabel, cnnDist,
                        hbfLabel, hbfDist, compareMode);
        }

        // HUD
        char hud[256];
        sprintf(hud, "CNN: %d samples | HBF: %d samples | Compare: %s",
                (int)embedDB.size(), (int)featDB.size(),
                compareMode ? "ON" : "OFF");
        cv::putText(display, hud, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);

        cv::imshow("Embedding Classifier", display);

        // Key handling
        int key = cv::waitKey(10);
        if (key == 'q') break;
        else if (key == 'c') {
            compareMode = !compareMode;
            std::cout << "Comparison mode: " << (compareMode ? "ON" : "OFF") << std::endl;
        }
        else if (key == 'v') {
            showROI = !showROI;
            if (!showROI) cv::destroyWindow("ROI (224x224)");
            std::cout << "ROI preview: " << (showROI ? "ON" : "OFF") << std::endl;
        }
        else if (key == 'n' && rf.label != -1) {
            // One-shot training: capture a single embedding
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

                std::cout << "Enter label for this object: ";
                std::string newLabel;
                std::getline(std::cin, newLabel);
                if (!newLabel.empty()) {
                    EmbeddingSample s;
                    s.label = newLabel;
                    s.embedding = embedding;
                    embedDB.push_back(s);
                    saveEmbedding(embedDBFile, newLabel, embedding);
                    std::cout << "Saved one-shot embedding for '" << newLabel
                              << "'. DB: " << embedDB.size() << " samples." << std::endl;
                }
            }
        }
        else if (key == 's') {
            cv::imwrite("embedding_output.jpg", display);
            if (rf.label != -1) {
                cv::Mat embimage;
                prepEmbeddingImage(frame, embimage,
                                   rf.centroid.x, rf.centroid.y,
                                   (float)rf.orientation,
                                   rf.minE1, rf.maxE1,
                                   rf.minE2, rf.maxE2, 0);
                if (!embimage.empty())
                    cv::imwrite("embedding_roi.jpg", embimage);
            }
            std::cout << "Screenshots saved." << std::endl;
        }
    }

    return 0;
}
