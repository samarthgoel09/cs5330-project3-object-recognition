// =====================================================
// segmentation.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: Connected components segmentation and region visualization
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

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

cv::Mat createRegionMap(cv::Mat &labels, cv::Mat &stats, int numLabels, int minArea = 500) {
    cv::Mat regionMap = cv::Mat::zeros(labels.size(), CV_8UC3);
    std::vector<cv::Vec3b> palette;
    cv::RNG rng(12345);
    for (int i = 0; i < 256; i++) {
        palette.push_back(cv::Vec3b(rng.uniform(50, 255),
                                    rng.uniform(50, 255),
                                    rng.uniform(50, 255)));
    }
    int regionCount = 0;
    for (int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < minArea) continue;
        cv::Vec3b color = palette[regionCount % palette.size()];
        regionCount++;
        for (int i = 0; i < labels.rows; i++) {
            int *labelRow = labels.ptr<int>(i);
            cv::Vec3b *mapRow = regionMap.ptr<cv::Vec3b>(i);
            for (int j = 0; j < labels.cols; j++)
                if (labelRow[j] == label) mapRow[j] = color;
        }
    }
    return regionMap;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cout << "Usage: ./bin/segmentation <image_path>" << std::endl;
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

    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(cleaned, labels, stats, centroids);

    int minArea = 500;
    cv::Mat regionMap = createRegionMap(labels, stats, numLabels, minArea);

    // Count regions
    int regionCount = 0;
    for (int i = 1; i < numLabels; i++)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= minArea) regionCount++;

    std::cout << "Regions found: " << regionCount << std::endl;

    // Save output
    std::string inputPath = argv[1];
    std::string baseName = inputPath.substr(0, inputPath.find_last_of('.'));
    std::string outPath = baseName + "_regionmap.jpg";
    cv::imwrite(outPath, regionMap);
    std::cout << "Saved: " << outPath << std::endl;

    cv::imshow("Original", frame);
    cv::imshow("Region Map", regionMap);
    cv::waitKey(0);

    return 0;
}