// =====================================================
// threshold.cpp
// Name: Samarth Goel, Eugenie Mangon
// Date: 2026-02-02
// Purpose: Real-time object detection with thresholding
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>

cv::Mat g_frame;
int g_thresholdValue = 90;

/*
 * Threshold image to separate dark objects from white background
 * Implemented from scratch using manual pixel-by-pixel loop.
 * Returns binary image (0 = background, 255 = object)
 */
void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue = 128) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);

    dst = cv::Mat::zeros(grey.rows, grey.cols, CV_8UC1);
    for (int i = 0; i < grey.rows; i++) {
        const uchar *greyRow = grey.ptr<uchar>(i);
        uchar *dstRow = dst.ptr<uchar>(i);
        for (int j = 0; j < grey.cols; j++) {
            dstRow[j] = (greyRow[j] < thresholdValue) ? 255 : 0;
        }
    }
}

// Trackbar callback - re-thresholds and updates display whenever slider moves
void onTrackbar(int, void*) {
    cv::Mat thresholded;
    thresholdImage(g_frame, thresholded, g_thresholdValue);
    cv::imshow("Thresholded", thresholded);
}

int main(int argc, char *argv[]) {
    if(argc < 2) {
        std::cout << "Usage: ./bin/threshold <image_path>" << std::endl;
        std::cout << "Example: ./bin/threshold glasses.png" << std::endl;
        return -1;
    }

    g_frame = cv::imread(argv[1]);
    if(g_frame.empty()) {
        std::cerr << "Could not read image: " << argv[1] << std::endl;
        return -1;
    }

    cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Threshold", "Thresholded", &g_thresholdValue, 255, onTrackbar);

    // Show initial threshold
    onTrackbar(0, nullptr);
    cv::imshow("Original", g_frame);

    std::cout << "Adjust the trackbar to find the best threshold." << std::endl;
    std::cout << "Press 's' to save the current result, 'q' to quit." << std::endl;

    while(true) {
        int key = cv::waitKey(20);
        if(key == 'q') break;
        if(key == 's') {
            cv::Mat thresholded;
            thresholdImage(g_frame, thresholded, g_thresholdValue);
            std::string inputPath = argv[1];
            std::string baseName = inputPath.substr(0, inputPath.find_last_of('.'));
            std::string outPath = baseName + "_thresholded.jpg";
            cv::imwrite(outPath, thresholded);
            std::cout << "Saved: " << outPath << " (threshold=" << g_thresholdValue << ")" << std::endl;
        }
    }

    return 0;
}