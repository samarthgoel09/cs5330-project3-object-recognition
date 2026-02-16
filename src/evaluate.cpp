// =====================================================
// evaluate.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Evaluate classifier performance on test images.
//          Builds a confusion matrix (true vs predicted labels)
//          and computes per-class and overall accuracy.
//
// Usage:
//   evaluate <training_csv> <test_dir>
//
// The test directory should contain subdirectories named after
// each object class, each containing 3+ test images:
//   test_images/
//     phone/
//       phone_01.jpg
//       phone_02.jpg
//       phone_03.jpg
//     pen/
//       pen_01.jpg
//       ...
//
// Alternatively, use the interactive mode (no test_dir argument)
// to classify live camera frames and log true vs predicted labels.
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <map>
#include <iomanip>
#include <filesystem>

namespace fs = std::filesystem;

const int NUM_FEATURES = 9;

// ============================================================
// Data structures (same as classifier.cpp)
// ============================================================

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
};

// ============================================================
// FROM SCRATCH: Thresholding
// ============================================================

void thresholdImage(const cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    if (src.channels() == 3)
        cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    else
        grey = src.clone();

    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);
    dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);

    for (int i = 0; i < grey.rows; i++) {
        const uchar *gRow = grey.ptr<uchar>(i);
        uchar *dRow = dst.ptr<uchar>(i);
        for (int j = 0; j < grey.cols; j++) {
            dRow[j] = (gRow[j] < thresholdValue) ? 255 : 0;
        }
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
                    if (ni < 0 || ni >= src.rows || nj < 0 || nj >= src.cols)
                        all = false;
                    else if (src.at<uchar>(ni, nj) == 0)
                        all = false;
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
// Feature extraction
// ============================================================

double computeOrientation(cv::Moments &m) {
    if (m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

RegionFeatures extractLargestRegion(cv::Mat &binary, int minArea = 500) {
    RegionFeatures rf;
    rf.label = -1;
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
    return rf;
}

void featuresToArray(const RegionFeatures &rf, double out[NUM_FEATURES]) {
    for (int i = 0; i < 7; i++) out[i] = rf.huMoments[i];
    out[7] = rf.percentFilled;
    out[8] = rf.aspectRatio;
}

// ============================================================
// Training DB + Classification (same as classifier.cpp)
// ============================================================

std::vector<TrainingSample> loadTrainingData(const std::string &filename) {
    std::vector<TrainingSample> samples;
    std::ifstream file(filename);
    if (!file.is_open()) { std::cerr << "Cannot open: " << filename << std::endl; return samples; }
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

std::string classifyNN(const double query[], const std::vector<TrainingSample> &db,
                       const double stdev[], double &bestDist) {
    std::string best = "unknown"; bestDist = 1e30;
    for (auto &s : db) {
        double d = scaledEuclidean(query, s.features, stdev);
        if (d < bestDist) { bestDist = d; best = s.label; }
    }
    return best;
}

// ============================================================
// Confusion matrix helpers
// ============================================================

/*
 * Print a confusion matrix to console and optionally save to CSV.
 * classNames: ordered list of class names
 * matrix[i][j]: number of times true class i was predicted as class j
 */
void printConfusionMatrix(const std::vector<std::string> &classNames,
                          const std::vector<std::vector<int>> &matrix,
                          const std::string &csvFile = "") {
    int N = (int)classNames.size();
    int totalCorrect = 0, totalSamples = 0;

    // Find max name length for formatting
    int maxLen = 10;
    for (auto &c : classNames) maxLen = std::max(maxLen, (int)c.size());

    // Header
    std::cout << "\n" << std::string(maxLen + 2, ' ') << "| ";
    for (auto &c : classNames) std::cout << std::setw(maxLen) << c << " ";
    std::cout << "| Acc" << std::endl;
    std::cout << std::string((maxLen + 2) + N * (maxLen + 1) + 8, '-') << std::endl;

    // Rows
    for (int i = 0; i < N; i++) {
        std::cout << std::setw(maxLen) << classNames[i] << " | ";
        int rowTotal = 0;
        for (int j = 0; j < N; j++) {
            std::cout << std::setw(maxLen) << matrix[i][j] << " ";
            rowTotal += matrix[i][j];
        }
        double rowAcc = (rowTotal > 0) ? (100.0 * matrix[i][i] / rowTotal) : 0;
        std::cout << "| " << std::fixed << std::setprecision(0) << rowAcc << "%" << std::endl;

        totalCorrect += matrix[i][i];
        totalSamples += rowTotal;
    }

    double overallAcc = (totalSamples > 0) ? (100.0 * totalCorrect / totalSamples) : 0;
    std::cout << std::string((maxLen + 2) + N * (maxLen + 1) + 8, '-') << std::endl;
    std::cout << "Overall accuracy: " << totalCorrect << "/" << totalSamples
              << " = " << std::fixed << std::setprecision(1) << overallAcc << "%" << std::endl;

    // Save to CSV if requested
    if (!csvFile.empty()) {
        std::ofstream out(csvFile);
        out << "True\\Predicted";
        for (auto &c : classNames) out << "," << c;
        out << std::endl;
        for (int i = 0; i < N; i++) {
            out << classNames[i];
            for (int j = 0; j < N; j++) out << "," << matrix[i][j];
            out << std::endl;
        }
        out.close();
        std::cout << "Confusion matrix saved to: " << csvFile << std::endl;
    }
}

// ============================================================
// Main — two modes: batch (directory) and interactive (camera)
// ============================================================

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cout << "Usage:" << std::endl;
        std::cout << "  Batch mode:       evaluate <training_csv> <test_dir>" << std::endl;
        std::cout << "  Interactive mode:  evaluate <training_csv>" << std::endl;
        std::cout << "\nBatch mode test_dir structure:" << std::endl;
        std::cout << "  test_images/" << std::endl;
        std::cout << "    phone/" << std::endl;
        std::cout << "      phone_01.jpg  phone_02.jpg  phone_03.jpg" << std::endl;
        std::cout << "    pen/" << std::endl;
        std::cout << "      pen_01.jpg    pen_02.jpg    pen_03.jpg" << std::endl;
        return -1;
    }

    std::string trainingFile = argv[1];
    auto trainingDB = loadTrainingData(trainingFile);
    if (trainingDB.empty()) { std::cerr << "No training data loaded." << std::endl; return -1; }

    double stdev[NUM_FEATURES];
    computeFeatureStdev(trainingDB, stdev);

    // Get unique class names from training data
    std::vector<std::string> classNames;
    {
        std::map<std::string, bool> seen;
        for (auto &s : trainingDB) {
            if (!seen[s.label]) { classNames.push_back(s.label); seen[s.label] = true; }
        }
        std::sort(classNames.begin(), classNames.end());
    }
    int N = (int)classNames.size();

    // Map class name → index
    std::map<std::string, int> classIndex;
    for (int i = 0; i < N; i++) classIndex[classNames[i]] = i;

    // Initialize confusion matrix
    std::vector<std::vector<int>> confMatrix(N, std::vector<int>(N, 0));

    // ============================================================
    // BATCH MODE: process test images from directory
    // ============================================================
    if (argc >= 3) {
        std::string testDir = argv[2];
        std::cout << "\n=== Batch Evaluation ===" << std::endl;
        std::cout << "Training DB: " << trainingDB.size() << " samples, "
                  << N << " classes" << std::endl;
        std::cout << "Test directory: " << testDir << std::endl;

        int totalImages = 0;

        for (auto &classEntry : fs::directory_iterator(testDir)) {
            if (!classEntry.is_directory()) continue;
            std::string trueLabel = classEntry.path().filename().string();

            if (classIndex.find(trueLabel) == classIndex.end()) {
                std::cout << "  Warning: class '" << trueLabel
                          << "' not in training DB, skipping." << std::endl;
                continue;
            }

            for (auto &imgEntry : fs::directory_iterator(classEntry.path())) {
                std::string imgPath = imgEntry.path().string();
                std::string ext = imgEntry.path().extension().string();
                // Only process image files
                if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") continue;

                cv::Mat img = cv::imread(imgPath);
                if (img.empty()) { std::cout << "  Cannot read: " << imgPath << std::endl; continue; }

                // Pipeline
                int thresh = computeDynamicThreshold(img);
                cv::Mat binary, cleaned;
                thresholdImage(img, binary, thresh);
                morphologicalCleanup(binary, cleaned);

                RegionFeatures rf = extractLargestRegion(cleaned, 500);
                std::string predicted = "unknown";
                double dist = 0;

                if (rf.label != -1) {
                    double feats[NUM_FEATURES];
                    featuresToArray(rf, feats);
                    predicted = classifyNN(feats, trainingDB, stdev, dist);
                }

                int trueIdx = classIndex[trueLabel];
                int predIdx = (classIndex.find(predicted) != classIndex.end()) ? classIndex[predicted] : -1;

                if (predIdx >= 0) {
                    confMatrix[trueIdx][predIdx]++;
                }

                std::cout << "  " << imgEntry.path().filename().string()
                          << ": true=" << trueLabel << ", predicted=" << predicted
                          << " (d=" << std::fixed << std::setprecision(2) << dist << ")"
                          << (trueLabel == predicted ? " OK" : " WRONG") << std::endl;

                totalImages++;
            }
        }

        std::cout << "\nProcessed " << totalImages << " test images." << std::endl;
        printConfusionMatrix(classNames, confMatrix, "confusion_matrix.csv");
    }
    // ============================================================
    // INTERACTIVE MODE: classify from camera, user confirms true label
    // ============================================================
    else {
        std::cout << "\n=== Interactive Evaluation ===" << std::endl;
        std::cout << "Classes: ";
        for (auto &c : classNames) std::cout << c << " ";
        std::cout << std::endl;
        std::cout << "\nInstructions:" << std::endl;
        std::cout << "  1. Place an object in view" << std::endl;
        std::cout << "  2. Press SPACE to classify" << std::endl;
        std::cout << "  3. Enter the TRUE label when prompted" << std::endl;
        std::cout << "  4. Press 'r' to print confusion matrix so far" << std::endl;
        std::cout << "  5. Press 'q' when done" << std::endl;

        cv::VideoCapture cap(0);
        if (!cap.isOpened()) { std::cerr << "Cannot open camera." << std::endl; return -1; }
        cv::namedWindow("Evaluate", cv::WINDOW_AUTOSIZE);
        int manualThreshold = 128;
        cv::createTrackbar("Threshold", "Evaluate", &manualThreshold, 255);

        cv::Mat frame, binary, cleaned;
        int testCount = 0;

        for (;;) {
            cap >> frame;
            if (frame.empty()) break;

            thresholdImage(frame, binary, manualThreshold);
            morphologicalCleanup(binary, cleaned);
            RegionFeatures rf = extractLargestRegion(cleaned, 500);

            cv::Mat display = frame.clone();
            if (rf.label != -1) {
                // Draw bounding box
                cv::Point2f verts[4];
                rf.boundingBox.points(verts);
                for (int i = 0; i < 4; i++)
                    cv::line(display, verts[i], verts[(i+1)%4], cv::Scalar(255, 0, 0), 2);
                cv::circle(display, rf.centroid, 5, cv::Scalar(0, 255, 0), -1);
            }

            char hud[128];
            sprintf(hud, "Tests: %d | SPACE=classify | q=done | r=results", testCount);
            cv::putText(display, hud, cv::Point(10, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);
            cv::imshow("Evaluate", display);

            int key = cv::waitKey(10);
            if (key == 'q') break;
            else if (key == 'r') {
                printConfusionMatrix(classNames, confMatrix);
            }
            else if (key == ' ' && rf.label != -1) {
                double feats[NUM_FEATURES];
                featuresToArray(rf, feats);
                double dist;
                std::string predicted = classifyNN(feats, trainingDB, stdev, dist);

                std::cout << "\nPredicted: " << predicted << " (d=" << dist << ")" << std::endl;
                std::cout << "Enter TRUE label: ";
                std::string trueLabel;
                std::getline(std::cin, trueLabel);

                if (classIndex.find(trueLabel) != classIndex.end() &&
                    classIndex.find(predicted) != classIndex.end()) {
                    confMatrix[classIndex[trueLabel]][classIndex[predicted]]++;
                    testCount++;
                    std::cout << (trueLabel == predicted ? "CORRECT" : "WRONG") << std::endl;
                } else {
                    std::cout << "Label not in training DB, skipped." << std::endl;
                }
            }
        }

        std::cout << "\n=== Final Results ===" << std::endl;
        printConfusionMatrix(classNames, confMatrix, "confusion_matrix.csv");
    }

    return 0;
}
