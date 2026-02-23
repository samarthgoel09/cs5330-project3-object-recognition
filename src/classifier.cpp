// =====================================================
// classifier.cpp
// Name: Samarth Goel, Eugenie Mangon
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

    cv::Mat grey;
    if (src.channels() == 3) {
        cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    } else {
        grey = src.clone();
    }

    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);

    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int i = 0; i < rows; i++) {
        const uchar *greyRow = grey.ptr<uchar>(i);
        uchar *dstRow = dst.ptr<uchar>(i);
        for (int j = 0; j < cols; j++) {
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
    customOpening(src, temp, 2, 2);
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
// Classification - Scaled Euclidean Distance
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
        if (stdev[i] < 1e-12) stdev[i] = 1.0;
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
 * Nearest-neighbor classification using scaled Euclidean distance.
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

/*
 * Manhattan distance classifier.
 * Sums absolute differences divided by standard deviation.
 * Less sensitive to outliers than squared Euclidean.
 */
std::string classifyManhattan(const double query[NUM_FEATURES],
                               const std::vector<TrainingSample> &samples,
                               const double stdev[NUM_FEATURES],
                               double &bestDist) {
    std::string bestLabel = "unknown";
    bestDist = 1e30;
    for (const auto &s : samples) {
        double sum = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++)
            sum += fabs((query[i] - s.features[i]) / stdev[i]);
        if (sum < bestDist) { bestDist = sum; bestLabel = s.label; }
    }
    return bestLabel;
}

/*
 * Cosine similarity classifier.
 * Measures the angle between feature vectors rather than magnitude.
 * Distance = 1 - cosine_similarity, so 0 = identical, 2 = opposite.
 */
std::string classifyCosine(const double query[NUM_FEATURES],
                            const std::vector<TrainingSample> &samples,
                            double &bestDist) {
    std::string bestLabel = "unknown";
    bestDist = 1e30;
    for (const auto &s : samples) {
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < NUM_FEATURES; i++) {
            dot   += query[i] * s.features[i];
            normA += query[i] * query[i];
            normB += s.features[i] * s.features[i];
        }
        double sim = (normA > 0 && normB > 0) ? dot / (sqrt(normA) * sqrt(normB)) : 0;
        double dist = 1.0 - sim;
        if (dist < bestDist) { bestDist = dist; bestLabel = s.label; }
    }
    return bestLabel;
}

// ============================================================
// Drawing helpers
// ============================================================

void drawFeatures(cv::Mat &display, const RegionFeatures &rf,
                  const std::string &label, double dist) {
    if (rf.label == -1) return;

    cv::circle(display, rf.centroid, 6, cv::Scalar(0, 255, 0), -1);

    cv::Point2f verts[4];
    rf.boundingBox.points(verts);
    for (int i = 0; i < 4; i++)
        cv::line(display, verts[i], verts[(i + 1) % 4], cv::Scalar(255, 0, 0), 2);

    int len = 60;
    cv::Point endPt(rf.centroid.x + len * cos(rf.orientation),
                    rf.centroid.y + len * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);

    char text[128];
    snprintf(text, sizeof(text), "%s (d=%.2f)", label.c_str(), dist);
    cv::putText(display, text,
                cv::Point(rf.centroid.x - 40, rf.centroid.y - 20),
                cv::FONT_HERSHEY_SIMPLEX, 2.7, cv::Scalar(0, 255, 255), 3);
}

// ============================================================
// Bar chart visualization (Extension 5)
// Displays the nearest-neighbor distance to each unique class
// as a horizontal bar chart. The predicted (winning) class is
// highlighted in green; all others are shown in blue.
// Shorter bars = closer match = more confident classification.
// ============================================================

void drawBarChart(const double query[NUM_FEATURES],
                  const std::vector<TrainingSample> &samples,
                  const double stdev[NUM_FEATURES],
                  const std::string &predicted,
                  const std::string &metric) {

    // Compute best distance per unique class
    std::map<std::string, double> bestPerClass;
    for (const auto &s : samples) {
        double d;
        if (metric == "manhattan") {
            d = 0;
            for (int i = 0; i < NUM_FEATURES; i++)
                d += fabs((query[i] - s.features[i]) / stdev[i]);
        } else if (metric == "cosine") {
            double dot = 0, normA = 0, normB = 0;
            for (int i = 0; i < NUM_FEATURES; i++) {
                dot   += query[i] * s.features[i];
                normA += query[i] * query[i];
                normB += s.features[i] * s.features[i];
            }
            double sim = (normA > 0 && normB > 0) ? dot / (sqrt(normA) * sqrt(normB)) : 0;
            d = 1.0 - sim;
        } else {
            d = scaledEuclidean(query, s.features, stdev);
        }

        if (bestPerClass.find(s.label) == bestPerClass.end() || d < bestPerClass[s.label])
            bestPerClass[s.label] = d;
    }

    // Sort classes by distance for clean display
    std::vector<std::pair<double, std::string>> sorted;
    for (const auto &p : bestPerClass)
        sorted.push_back({p.second, p.first});
    std::sort(sorted.begin(), sorted.end());

    int numClasses = (int)sorted.size();
    int chartW = 800;
    int barH = 45;
    int padding = 15;
    int labelW = 160;
    int chartH = numClasses * (barH + padding) + 80;

    cv::Mat chart(chartH, chartW, CV_8UC3, cv::Scalar(30, 30, 30));

    // Title
    cv::putText(chart, "Classification Confidence (lower = better match)",
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(200, 200, 200), 1);

    // Find max distance for scaling
    double maxDist = sorted.back().first;
    if (maxDist < 1e-9) maxDist = 1.0;

    int maxBarW = chartW - labelW - 120;

    for (int i = 0; i < numClasses; i++) {
        double dist = sorted[i].first;
        std::string lbl = sorted[i].second;

        int y = 50 + i * (barH + padding);
        bool isWinner = (lbl == predicted);

        // Label
        cv::Scalar labelColor = isWinner ? cv::Scalar(0, 255, 100) : cv::Scalar(180, 180, 180);
        cv::putText(chart, lbl, cv::Point(10, y + barH - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, labelColor, isWinner ? 2 : 1);

        // Bar
        int barLen = (int)(dist / maxDist * maxBarW);
        barLen = std::max(barLen, 3);
        cv::Scalar barColor = isWinner ? cv::Scalar(0, 220, 80) : cv::Scalar(100, 140, 220);
        cv::rectangle(chart,
                      cv::Point(labelW, y),
                      cv::Point(labelW + barLen, y + barH),
                      barColor, -1);

        // Distance value
        char val[32];
        snprintf(val, sizeof(val), "%.3f", dist);
        cv::putText(chart, val,
                    cv::Point(labelW + barLen + 8, y + barH - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    cv::Scalar(220, 220, 220), 1);
    }

    cv::imshow("Classification Confidence", chart);
}

// ============================================================
// Main - still image classification with selectable metric
//
// Pipeline:
//   1. Load image from file
//   2. thresholdImage()       <- FROM SCRATCH (manual pixel loop)
//   3. morphologicalCleanup() <- FROM SCRATCH (custom erosion/dilation)
//   4. extractLargestRegion() -> features
//   5. classify with selected metric -> predicted label
//   6. Draw overlays, bar chart, and save output
// ============================================================

int main(int argc, char *argv[]) {
    if(argc < 2) {
        std::cout << "Usage: ./bin/classifier <image_path> [metric] [training_file]" << std::endl;
        std::cout << "Metrics: euclidean (default), manhattan, cosine" << std::endl;
        std::cout << "Example: ./bin/classifier phone.png manhattan" << std::endl;
        return -1;
    }

    std::string imagePath    = argv[1];
    std::string metric       = (argc >= 3) ? argv[2] : "euclidean";
    std::string trainingFile = (argc >= 4) ? argv[3] : "training_data/features.csv";

    std::vector<TrainingSample> trainingDB = loadTrainingData(trainingFile);
    double stdev[NUM_FEATURES];
    computeFeatureStdev(trainingDB, stdev);

    std::cout << "\n=== Object Recognition System ===" << std::endl;
    std::cout << "  Thresholding:  FROM SCRATCH (manual pixel loop)" << std::endl;
    std::cout << "  Morphology:    FROM SCRATCH (custom erosion/dilation)" << std::endl;
    std::cout << "  Metric:        " << metric << std::endl;
    std::cout << "  Training DB:   " << trainingDB.size() << " samples" << std::endl;

    cv::Mat frame = cv::imread(imagePath);
    if(frame.empty()) { std::cerr << "Could not read image: " << imagePath << std::endl; return -1; }

    int thresh = computeDynamicThreshold(frame);
    cv::Mat thresholded, cleaned;
    thresholdImage(frame, thresholded, thresh);       // FROM SCRATCH
    morphologicalCleanup(thresholded, cleaned);       // FROM SCRATCH

    RegionFeatures rf = extractLargestRegion(cleaned, 500);

    cv::Mat display = frame.clone();
    std::string predicted = "unknown";
    double bestDist = 0;

    if(rf.label != -1 && !trainingDB.empty()) {
        double queryFeats[NUM_FEATURES];
        featuresToArray(rf, queryFeats);

        if(metric == "manhattan") {
            predicted = classifyManhattan(queryFeats, trainingDB, stdev, bestDist);
            if(bestDist > 3.5) predicted = "unknown";
        } else if(metric == "cosine") {
            predicted = classifyCosine(queryFeats, trainingDB, bestDist);
            if(bestDist > 0.02) predicted = "unknown";
        } else {
            predicted = classifyNN(queryFeats, trainingDB, stdev, bestDist);
            if(bestDist > 2.0) predicted = "unknown";
        }

        // Draw bar chart showing distances to all classes
        double queryFeats2[NUM_FEATURES];
        featuresToArray(rf, queryFeats2);
        drawBarChart(queryFeats2, trainingDB, stdev, predicted, metric);
    }

    drawFeatures(display, rf, predicted + " [" + metric + "]", bestDist);
    std::cout << "Classified as: " << predicted << " (distance: " << bestDist << ")" << std::endl;

    std::string baseName = imagePath.substr(0, imagePath.find_last_of('.'));
    std::string outPath = baseName + "_" + metric + ".jpg";
    cv::imwrite(outPath, display);
    std::cout << "Saved: " << outPath << std::endl;

    cv::imshow("Classifier", display);
    cv::waitKey(0);

    return 0;
}
