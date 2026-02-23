// =====================================================
// collectTraining.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: Collect training data for object recognition
//          from still images instead of live camera feed
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

struct RegionFeatures {
    int label;
    cv::Point centroid;
    double orientation;
    cv::RotatedRect boundingBox;
    double percentFilled;
    double huMoments[7];
    double aspectRatio;
};

double computeOrientation(cv::Moments &m) {
    if(m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
}

RegionFeatures extractLargestRegion(cv::Mat &binary, int minArea = 500) {
    RegionFeatures rf;
    rf.label = -1;

    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    int largestLabel = -1;
    int largestArea = 0;

    for(int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if(area > largestArea && area >= minArea) {
            largestArea = area;
            largestLabel = label;
        }
    }

    if(largestLabel == -1) return rf;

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
    rf.aspectRatio = rf.boundingBox.size.width / rf.boundingBox.size.height;

    return rf;
}

void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);
    dst = cv::Mat::zeros(grey.rows, grey.cols, CV_8UC1);
    for(int i = 0; i < grey.rows; i++) {
        const uchar *gRow = grey.ptr<uchar>(i);
        uchar *dRow = dst.ptr<uchar>(i);
        for(int j = 0; j < grey.cols; j++)
            dRow[j] = (gRow[j] < thresholdValue) ? 255 : 0;
    }
}

void morphologicalCleanup(cv::Mat &src, cv::Mat &dst) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::Mat temp;
    cv::morphologyEx(src, temp, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(temp, dst, cv::MORPH_CLOSE, kernel);
}

void drawFeatures(cv::Mat &display, const RegionFeatures &rf) {
    if(rf.label == -1) return;
    cv::circle(display, rf.centroid, 8, cv::Scalar(0, 255, 0), -1);
    cv::Point2f vertices[4];
    rf.boundingBox.points(vertices);
    for(int i = 0; i < 4; i++)
        cv::line(display, vertices[i], vertices[(i+1)%4], cv::Scalar(255, 0, 0), 2);
    int lineLen = 80;
    cv::Point endPt(rf.centroid.x + lineLen * cos(rf.orientation),
                    rf.centroid.y + lineLen * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);
}

void saveTrainingData(const std::string &objectName, const RegionFeatures &rf, const std::string &filename) {
    std::ofstream file;
    file.open(filename, std::ios::app);
    file << objectName;
    for(int i = 0; i < 7; i++)
        file << "," << rf.huMoments[i];
    file << "," << rf.percentFilled;
    file << "," << rf.aspectRatio;
    file << std::endl;
    file.close();
    std::cout << "Saved training sample for: " << objectName << std::endl;
}

int main(int argc, char *argv[]) {
    if(argc < 3) {
        std::cout << "Usage: ./bin/collectTraining <object_name> <image1> [image2] ..." << std::endl;
        std::cout << "Example: ./bin/collectTraining phone phone.png" << std::endl;
        return -1;
    }

    std::string objectName = argv[1];
    std::string trainingFile = "training_data/features.csv";
    int sampleCount = 0;

    std::cout << "\n=== Training Data Collection ===" << std::endl;
    std::cout << "Object: " << objectName << std::endl;

    for(int imgIdx = 2; imgIdx < argc; imgIdx++) {
        std::string imagePath = argv[imgIdx];
        cv::Mat frame = cv::imread(imagePath);

        if(frame.empty()) {
            std::cerr << "Could not read image: " << imagePath << std::endl;
            continue;
        }

        std::cout << "Processing: " << imagePath << std::endl;

        // Dynamic threshold per image
        int thresh = computeDynamicThreshold(frame);
        cv::Mat thresholded, cleaned;
        thresholdImage(frame, thresholded, thresh);
        morphologicalCleanup(thresholded, cleaned);

        RegionFeatures rf = extractLargestRegion(cleaned, 500);

        if(rf.label == -1) {
            std::cout << "  WARNING: No object detected in " << imagePath << std::endl;
            continue;
        }

        std::cout << "  Threshold used: " << thresh
                  << " | % filled: " << rf.percentFilled
                  << " | aspect ratio: " << rf.aspectRatio << std::endl;

        saveTrainingData(objectName, rf, trainingFile);
        sampleCount++;

        // Save preview
        cv::Mat display = frame.clone();
        drawFeatures(display, rf);
        std::string baseName = imagePath.substr(0, imagePath.find_last_of('.'));
        cv::imwrite(baseName + "_training_preview.jpg", display);
    }

    std::cout << "\nDone! Collected " << sampleCount << " sample(s) for '" << objectName << "'" << std::endl;
    std::cout << "Saved to: " << trainingFile << std::endl;
    return 0;
}