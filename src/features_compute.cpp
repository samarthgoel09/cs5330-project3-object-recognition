// =====================================================
// features_compute.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: Compute region features (orientation, moments, bounding box)
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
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
    if (m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

std::vector<RegionFeatures> extractRegionFeatures(cv::Mat &binary, int minArea = 500) {
    std::vector<RegionFeatures> features;
    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);

    for (int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < minArea) continue;

        RegionFeatures rf;
        rf.label = label;
        rf.centroid = cv::Point((int)centroids.at<double>(label, 0),
                                (int)centroids.at<double>(label, 1));

        cv::Mat regionMask = (labels == label);
        regionMask.convertTo(regionMask, CV_8U, 255);

        cv::Moments moments = cv::moments(regionMask, true);
        rf.orientation = computeOrientation(moments);
        cv::HuMoments(moments, rf.huMoments);

        std::vector<cv::Point> points;
        cv::findNonZero(regionMask, points);
        rf.boundingBox = cv::minAreaRect(points);

        double boxArea = rf.boundingBox.size.width * rf.boundingBox.size.height;
        rf.percentFilled = (boxArea > 0) ? area / boxArea : 0;
        rf.aspectRatio = rf.boundingBox.size.width / rf.boundingBox.size.height;

        features.push_back(rf);
    }
    return features;
}

void drawFeatures(cv::Mat &display, const std::vector<RegionFeatures> &features) {
    for (const auto &rf : features) {
        cv::circle(display, rf.centroid, 8, cv::Scalar(0, 255, 0), -1);

        cv::Point2f vertices[4];
        rf.boundingBox.points(vertices);
        for (int i = 0; i < 4; i++)
            cv::line(display, vertices[i], vertices[(i+1)%4], cv::Scalar(255, 0, 0), 3);

        int lineLen = 100;
        cv::Point endPt(rf.centroid.x + lineLen * cos(rf.orientation),
                        rf.centroid.y + lineLen * sin(rf.orientation));
        cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);

        char text[128];
        snprintf(text, sizeof(text), "Angle: %.1f deg", rf.orientation * 180.0 / CV_PI);
        cv::putText(display, text, cv::Point(rf.centroid.x + 10, rf.centroid.y - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar(255, 255, 0), 3);
    }
}

void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);
    dst = cv::Mat::zeros(grey.rows, grey.cols, CV_8UC1);
    for (int i = 0; i < grey.rows; i++) {
        const uchar *gRow = grey.ptr<uchar>(i);
        uchar *dRow = dst.ptr<uchar>(i);
        for (int j = 0; j < grey.cols; j++)
            dRow[j] = (gRow[j] < thresholdValue) ? 255 : 0;
    }
}

void morphologicalCleanup(cv::Mat &src, cv::Mat &dst) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::Mat temp;
    cv::morphologyEx(src, temp, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(temp, dst, cv::MORPH_CLOSE, kernel);
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cout << "Usage: ./bin/features_compute <image_path>" << std::endl;
        return -1;
    }

    cv::Mat frame = cv::imread(argv[1]);
    if (frame.empty()) {
        std::cerr << "Could not read image: " << argv[1] << std::endl;
        return -1;
    }

    cv::Mat thresholded, cleaned;
    thresholdImage(frame, thresholded, 128);
    morphologicalCleanup(thresholded, cleaned);

    std::vector<RegionFeatures> regionFeatures = extractRegionFeatures(cleaned, 500);

    cv::Mat featureDisplay = frame.clone();
    drawFeatures(featureDisplay, regionFeatures);

    // Save output
    std::string inputPath = argv[1];
    std::string baseName = inputPath.substr(0, inputPath.find_last_of('.'));
    std::string outPath = baseName + "_features.jpg";
    cv::imwrite(outPath, featureDisplay);
    std::cout << "Saved: " << outPath << std::endl;

    // Print feature vectors
    std::cout << "\n=== Region Features ===" << std::endl;
    for (size_t i = 0; i < regionFeatures.size(); i++) {
        const auto &rf = regionFeatures[i];
        std::cout << "\nRegion " << (i+1) << ":" << std::endl;
        std::cout << "  Orientation: " << (rf.orientation * 180.0 / CV_PI) << " degrees" << std::endl;
        std::cout << "  Percent filled: " << rf.percentFilled << std::endl;
        std::cout << "  Aspect ratio: " << rf.aspectRatio << std::endl;
        std::cout << "  Hu moments: ";
        for (int j = 0; j < 7; j++) std::cout << rf.huMoments[j] << " ";
        std::cout << std::endl;
    }

    cv::imshow("Original", frame);
    cv::imshow("Features", featureDisplay);
    cv::waitKey(0);

    return 0;
}