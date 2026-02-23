// =====================================================
// morphology_scratch.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: Morphological filtering implemented FROM SCRATCH
//          without using OpenCV morphological functions.
//          Implements custom erosion, dilation, opening, closing.
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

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
                        if (src.at<uchar>(ni, nj) == 255) anyForeground = true;
                    }
                }
            }
            dst.at<uchar>(i, j) = anyForeground ? 255 : 0;
        }
    }
}

void customOpening(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat eroded;
    customErosion(src, eroded, kernelH, kernelW);
    customDilation(eroded, dst, kernelH, kernelW);
}

void customClosing(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat dilated;
    customDilation(src, dilated, kernelH, kernelW);
    customErosion(dilated, dst, kernelH, kernelW);
}

void morphologicalCleanup(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat temp;
    customOpening(src, temp, kernelH, kernelW);
    customClosing(temp, dst, kernelH, kernelW);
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

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cout << "Usage: ./bin/morphology_scratch <image_path>" << std::endl;
        return -1;
    }

    cv::Mat frame = cv::imread(argv[1]);
    if (frame.empty()) {
        std::cerr << "Could not read image: " << argv[1] << std::endl;
        return -1;
    }

    cv::Mat thresholded, cleanedScratch, cleanedCV;

    thresholdImage(frame, thresholded, 128);
    morphologicalCleanup(thresholded, cleanedScratch, 2, 2);

    // OpenCV version for comparison
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::Mat temp;
    cv::morphologyEx(thresholded, temp, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(temp, cleanedCV, cv::MORPH_CLOSE, kernel);

    // Save outputs
    std::string inputPath = argv[1];
    std::string baseName = inputPath.substr(0, inputPath.find_last_of('.'));
    cv::imwrite(baseName + "_cleaned_scratch.jpg", cleanedScratch);
    cv::imwrite(baseName + "_cleaned_opencv.jpg", cleanedCV);
    std::cout << "Saved: " << baseName << "_cleaned_scratch.jpg" << std::endl;
    std::cout << "Saved: " << baseName << "_cleaned_opencv.jpg" << std::endl;

    cv::imshow("Original", frame);
    cv::imshow("Thresholded", thresholded);
    cv::imshow("Cleaned (from scratch)", cleanedScratch);
    cv::imshow("Cleaned (OpenCV)", cleanedCV);
    cv::waitKey(0);

    return 0;
}