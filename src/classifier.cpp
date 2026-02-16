// =====================================================
// classifier.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Real-time object classification using scaled
//          Euclidean distance and nearest-neighbor matching.
//
//          FROM-SCRATCH implementations:
//            1. Thresholding  (manual pixel loop, no cv::threshold)
//            2. Morphology    (custom erosion/dilation, no cv::erode/dilate/morphologyEx)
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
#include <numeric>

// Number of features per sample: 7 Hu moments + percentFilled + aspectRatio = 9
const int NUM_FEATURES = 9;

// ============================================================
// Data structures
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
// FROM SCRATCH: Thresholding (Task 1)
// Implements inverse binary thresholding using a manual
// pixel-by-pixel loop. Dark objects (below threshold) become
// white (255) in the output; bright background becomes black (0).
// Does NOT use cv::threshold.
// ============================================================

/*
 * Manual thresholding with pixel-wise loop.
 * Converts to grayscale first (using cv::cvtColor for color
 * conversion only — the actual thresholding is from scratch).
 * Applies optional Gaussian blur for noise reduction before
 * thresholding (blur is a preprocessing step, not part of the
 * threshold operation itself).
 */
void thresholdImage(const cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    int rows = src.rows;
    int cols = src.cols;

    // Convert to grayscale if needed
    cv::Mat grey;
    if (src.channels() == 3) {
        cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    } else {
        grey = src.clone();
    }

    // Optional: blur to make regions more uniform (preprocessing)
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);

    // Initialize output
    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    // --- From-scratch pixel loop ---
    for (int i = 0; i < rows; i++) {
        const uchar *greyRow = grey.ptr<uchar>(i);
        uchar *dstRow = dst.ptr<uchar>(i);
        for (int j = 0; j < cols; j++) {
            // Inverse threshold: dark pixels (object) -> 255, bright pixels (background) -> 0
            if (greyRow[j] < thresholdValue) {
                dstRow[j] = 255;
            } else {
                dstRow[j] = 0;
            }
        }
    }
}

/*
 * Compute dynamic threshold using image mean.
 * Sets threshold at 80% of the mean intensity so that
 * objects darker than the background are captured.
 */
int computeDynamicThreshold(const cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
}

// ============================================================
// FROM SCRATCH: Morphological Filtering (Task 2)
// Implements erosion and dilation using manual pixel loops
// with a rectangular structuring element.
// Does NOT use cv::erode, cv::dilate, or cv::morphologyEx.
// ============================================================

/*
 * Custom erosion: a foreground pixel stays foreground only if
 * ALL pixels within the structuring element window are foreground.
 * Otherwise it becomes background.
 *
 * Parameters:
 *   src      - input binary image (CV_8UC1, values 0 or 255)
 *   dst      - output eroded image
 *   kernelH  - structuring element half-height (full = 2*kernelH + 1)
 *   kernelW  - structuring element half-width  (full = 2*kernelW + 1)
 */
void customErosion(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    int rows = src.rows;
    int cols = src.cols;
    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            bool allForeground = true;

            for (int ki = -kernelH; ki <= kernelH && allForeground; ki++) {
                for (int kj = -kernelW; kj <= kernelW && allForeground; kj++) {
                    int ni = i + ki;
                    int nj = j + kj;

                    // Out-of-bounds pixels treated as background
                    if (ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        allForeground = false;
                    } else if (src.at<uchar>(ni, nj) == 0) {
                        allForeground = false;
                    }
                }
            }

            dst.at<uchar>(i, j) = allForeground ? 255 : 0;
        }
    }
}

/*
 * Custom dilation: a pixel becomes foreground if ANY pixel
 * within the structuring element window is foreground.
 */
void customDilation(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    int rows = src.rows;
    int cols = src.cols;
    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            bool anyForeground = false;

            for (int ki = -kernelH; ki <= kernelH && !anyForeground; ki++) {
                for (int kj = -kernelW; kj <= kernelW && !anyForeground; kj++) {
                    int ni = i + ki;
                    int nj = j + kj;

                    if (ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                        if (src.at<uchar>(ni, nj) == 255) {
                            anyForeground = true;
                        }
                    }
                }
            }

            dst.at<uchar>(i, j) = anyForeground ? 255 : 0;
        }
    }
}

/*
 * Opening: erosion then dilation.
 * Removes small noise blobs while preserving object shape.
 */
void customOpening(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat eroded;
    customErosion(src, eroded, kernelH, kernelW);
    customDilation(eroded, dst, kernelH, kernelW);
}

/*
 * Closing: dilation then erosion.
 * Fills small holes and gaps while preserving object shape.
 */
void customClosing(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat dilated;
    customDilation(src, dilated, kernelH, kernelW);
    customErosion(dilated, dst, kernelH, kernelW);
}

/*
 * Full morphological cleanup pipeline (from scratch):
 *   1. Opening — removes small noise specks
 *   2. Closing — fills small holes inside objects
 *
 * Uses a 5x5 rectangular structuring element (kernelH=2, kernelW=2).
 */
void morphologicalCleanup(const cv::Mat &src, cv::Mat &dst) {
    cv::Mat temp;
    customOpening(src, temp, 2, 2);   // 5x5 kernel
    customClosing(temp, dst, 2, 2);
}

// ============================================================
// Feature extraction
// ============================================================

double computeOrientation(cv::Moments &m) {
    if (m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

/*
 * Extract features from the largest region in the binary image.
 * Returns a RegionFeatures struct; label == -1 if no region found.
 */
RegionFeatures extractLargestRegion(cv::Mat &binary, int minArea = 500) {
    RegionFeatures rf;
    rf.label = -1;

    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    int largestLabel = -1, largestArea = 0;
    for (int i = 1; i < numLabels; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area > largestArea && area >= minArea) {
            largestArea = area;
            largestLabel = i;
        }
    }
    if (largestLabel == -1) return rf;

    rf.label = largestLabel;
    rf.centroid = cv::Point((int)centroids.at<double>(largestLabel, 0),
                            (int)centroids.at<double>(largestLabel, 1));

    cv::Mat mask = (labels == largestLabel);
    mask.convertTo(mask, CV_8U, 255);

    cv::Moments moments = cv::moments(mask, true);
    rf.orientation = computeOrientation(moments);
    cv::HuMoments(moments, rf.huMoments);

    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    rf.boundingBox = cv::minAreaRect(points);

    double boxArea = rf.boundingBox.size.width * rf.boundingBox.size.height;
    rf.percentFilled = (boxArea > 0) ? largestArea / boxArea : 0;

    double w = rf.boundingBox.size.width;
    double h = rf.boundingBox.size.height;
    // Always store aspect ratio as smaller/larger so it's rotation invariant
    rf.aspectRatio = (w > h) ? (h / w) : (w / h);

    return rf;
}

/*
 * Pack a RegionFeatures struct into a flat feature array matching
 * the CSV format: hu[0..6], percentFilled, aspectRatio
 */
void featuresToArray(const RegionFeatures &rf, double out[NUM_FEATURES]) {
    for (int i = 0; i < 7; i++) out[i] = rf.huMoments[i];
    out[7] = rf.percentFilled;
    out[8] = rf.aspectRatio;
}

// ============================================================
// Training database I/O
// ============================================================

/*
 * Load training samples from a CSV file.
 * Format: label,hu0,hu1,...,hu6,percentFilled,aspectRatio
 */
std::vector<TrainingSample> loadTrainingData(const std::string &filename) {
    std::vector<TrainingSample> samples;
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Could not open training file: " << filename << std::endl;
        return samples;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        TrainingSample s;
        std::getline(ss, s.label, ',');
        for (int i = 0; i < NUM_FEATURES; i++) {
            std::string val;
            std::getline(ss, val, ',');
            s.features[i] = std::stod(val);
        }
        samples.push_back(s);
    }
    file.close();
    std::cout << "Loaded " << samples.size() << " training samples from " << filename << std::endl;
    return samples;
}

/*
 * Append a new training sample to the CSV file.
 */
void appendTrainingSample(const std::string &filename,
                          const std::string &label,
                          const RegionFeatures &rf) {
    std::ofstream file(filename, std::ios::app);
    if (!file.is_open()) {
        std::cerr << "Could not open file for writing: " << filename << std::endl;
        return;
    }
    file << label;
    for (int i = 0; i < 7; i++) file << "," << rf.huMoments[i];
    file << "," << rf.percentFilled;
    file << "," << rf.aspectRatio;
    file << std::endl;
    file.close();
}

// ============================================================
// Classification – Scaled Euclidean Distance
// ============================================================

/*
 * Compute per-feature standard deviation across all training samples.
 */
void computeFeatureStdev(const std::vector<TrainingSample> &samples,
                         double stdev[NUM_FEATURES]) {
    int n = (int)samples.size();
    if (n < 2) {
        for (int i = 0; i < NUM_FEATURES; i++) stdev[i] = 1.0;
        return;
    }

    double mean[NUM_FEATURES] = {0};
    for (const auto &s : samples)
        for (int i = 0; i < NUM_FEATURES; i++)
            mean[i] += s.features[i];
    for (int i = 0; i < NUM_FEATURES; i++) mean[i] /= n;

    double var[NUM_FEATURES] = {0};
    for (const auto &s : samples)
        for (int i = 0; i < NUM_FEATURES; i++)
            var[i] += (s.features[i] - mean[i]) * (s.features[i] - mean[i]);
    for (int i = 0; i < NUM_FEATURES; i++) {
        var[i] /= (n - 1);
        stdev[i] = sqrt(var[i]);
        if (stdev[i] < 1e-12) stdev[i] = 1.0;   // avoid division by zero
    }
}

/*
 * Scaled Euclidean distance between two feature vectors.
 *   d = sqrt( sum_i ( (a_i - b_i) / stdev_i )^2 )
 */
double scaledEuclidean(const double a[NUM_FEATURES],
                       const double b[NUM_FEATURES],
                       const double stdev[NUM_FEATURES]) {
    double sum = 0.0;
    for (int i = 0; i < NUM_FEATURES; i++) {
        double diff = (a[i] - b[i]) / stdev[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

/*
 * Nearest-neighbor classification.
 * Returns the label of the closest training sample and the distance.
 */
std::string classifyNN(const double query[NUM_FEATURES],
                       const std::vector<TrainingSample> &samples,
                       const double stdev[NUM_FEATURES],
                       double &bestDist) {
    std::string bestLabel = "unknown";
    bestDist = 1e30;

    for (const auto &s : samples) {
        double d = scaledEuclidean(query, s.features, stdev);
        if (d < bestDist) {
            bestDist = d;
            bestLabel = s.label;
        }
    }
    return bestLabel;
}

/*
 * K-Nearest-Neighbor classification (extension).
 * Uses majority vote among the K closest samples.
 */
std::string classifyKNN(const double query[NUM_FEATURES],
                        const std::vector<TrainingSample> &samples,
                        const double stdev[NUM_FEATURES],
                        int K, double &bestDist) {
    std::vector<std::pair<double, std::string>> dists;
    for (const auto &s : samples) {
        double d = scaledEuclidean(query, s.features, stdev);
        dists.push_back({d, s.label});
    }
    std::sort(dists.begin(), dists.end());

    bestDist = dists.empty() ? 1e30 : dists[0].first;

    std::map<std::string, int> votes;
    int limit = std::min(K, (int)dists.size());
    for (int i = 0; i < limit; i++) {
        votes[dists[i].second]++;
    }

    std::string best = "unknown";
    int maxVotes = 0;
    for (const auto &v : votes) {
        if (v.second > maxVotes) {
            maxVotes = v.second;
            best = v.first;
        }
    }
    return best;
}

// ============================================================
// Drawing helpers
// ============================================================

void drawFeatures(cv::Mat &display, const RegionFeatures &rf,
                  const std::string &label, double dist) {
    if (rf.label == -1) return;

    // Centroid
    cv::circle(display, rf.centroid, 6, cv::Scalar(0, 255, 0), -1);

    // Oriented bounding box
    cv::Point2f verts[4];
    rf.boundingBox.points(verts);
    for (int i = 0; i < 4; i++)
        cv::line(display, verts[i], verts[(i + 1) % 4], cv::Scalar(255, 0, 0), 2);

    // Orientation axis
    int len = 60;
    cv::Point endPt(rf.centroid.x + len * cos(rf.orientation),
                    rf.centroid.y + len * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);

    // Label text
    char text[128];
    sprintf(text, "%s (d=%.2f)", label.c_str(), dist);
    cv::putText(display, text,
                cv::Point(rf.centroid.x - 40, rf.centroid.y - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
}

// ============================================================
// Main – real-time classification + training mode
//
// Pipeline:
//   1. Capture frame
//   2. thresholdImage()       <- FROM SCRATCH (manual pixel loop)
//   3. morphologicalCleanup() <- FROM SCRATCH (custom erosion/dilation)
//   4. extractLargestRegion() -> features
//   5. classifyNN()           -> predicted label
//   6. Draw overlays and display
// ============================================================

int main(int argc, char *argv[]) {
    std::string trainingFile = "training_data/features.csv";
    if (argc >= 2) trainingFile = argv[1];

    // Load existing training data
    std::vector<TrainingSample> trainingDB = loadTrainingData(trainingFile);
    double stdev[NUM_FEATURES];
    computeFeatureStdev(trainingDB, stdev);

    // Open camera
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }

    cv::namedWindow("Classifier", cv::WINDOW_AUTOSIZE);
    int manualThreshold = 128;
    int minRegionSize = 500;
    bool useDynamic = false;
    double unknownThreshold = 5.0;   // distance above which object is "unknown"

    cv::createTrackbar("Threshold", "Classifier", &manualThreshold, 255);
    cv::createTrackbar("Min Size", "Classifier", &minRegionSize, 5000);

    std::cout << "\n=== Object Recognition System ===" << std::endl;
    std::cout << "  Thresholding:  FROM SCRATCH (manual pixel loop)" << std::endl;
    std::cout << "  Morphology:    FROM SCRATCH (custom erosion/dilation)" << std::endl;
    std::cout << "  Classifier:    Scaled Euclidean + Nearest Neighbor" << std::endl;
    std::cout << "\nTraining DB: " << trainingDB.size() << " samples" << std::endl;
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q       - Quit" << std::endl;
    std::cout << "  d       - Toggle dynamic threshold" << std::endl;
    std::cout << "  n       - Add new training sample (prompts for label)" << std::endl;
    std::cout << "  s       - Save screenshot" << std::endl;
    std::cout << "  +/-     - Adjust unknown threshold (current: "
              << unknownThreshold << ")" << std::endl;

    cv::Mat frame, thresholded, cleaned;

    for (;;) {
        cap >> frame;
        if (frame.empty()) break;

        // --- Pipeline (uses from-scratch implementations) ---
        int thresh = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        thresholdImage(frame, thresholded, thresh);       // FROM SCRATCH
        morphologicalCleanup(thresholded, cleaned);       // FROM SCRATCH

        RegionFeatures rf = extractLargestRegion(cleaned, minRegionSize);

        cv::Mat display = frame.clone();

        if (rf.label != -1 && !trainingDB.empty()) {
            double queryFeats[NUM_FEATURES];
            featuresToArray(rf, queryFeats);

            double bestDist;
            std::string predicted = classifyNN(queryFeats, trainingDB, stdev, bestDist);

            // Unknown detection
            if (bestDist > unknownThreshold) predicted = "unknown";

            drawFeatures(display, rf, predicted, bestDist);
        } else if (rf.label != -1) {
            drawFeatures(display, rf, "no training data", 0);
        }

        // HUD
        char hud[128];
        sprintf(hud, "Thresh: %d | DB: %d samples | Unk cutoff: %.1f",
                thresh, (int)trainingDB.size(), unknownThreshold);
        cv::putText(display, hud, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);

        cv::imshow("Classifier", display);

        // --- Key handling ---
        int key = cv::waitKey(10);
        if (key == 'q') break;
        else if (key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if (key == 'n') {
            // Training mode: prompt for label
            if (rf.label == -1) {
                std::cout << "No object detected — cannot add sample." << std::endl;
                continue;
            }
            std::cout << "Enter object label: ";
            std::string newLabel;
            std::getline(std::cin, newLabel);
            if (!newLabel.empty()) {
                appendTrainingSample(trainingFile, newLabel, rf);
                // Reload DB
                trainingDB = loadTrainingData(trainingFile);
                computeFeatureStdev(trainingDB, stdev);
                std::cout << "Added sample for '" << newLabel
                          << "'. DB now has " << trainingDB.size() << " samples." << std::endl;
            }
        }
        else if (key == 's') {
            cv::imwrite("classifier_output.jpg", display);
            cv::imwrite("classifier_thresholded.jpg", thresholded);
            cv::imwrite("classifier_cleaned.jpg", cleaned);
            std::cout << "Screenshots saved (output, thresholded, cleaned)." << std::endl;
        }
        else if (key == '+' || key == '=') {
            unknownThreshold += 0.5;
            std::cout << "Unknown threshold: " << unknownThreshold << std::endl;
        }
        else if (key == '-') {
            unknownThreshold = std::max(0.5, unknownThreshold - 0.5);
            std::cout << "Unknown threshold: " << unknownThreshold << std::endl;
        }
    }

    return 0;
}
