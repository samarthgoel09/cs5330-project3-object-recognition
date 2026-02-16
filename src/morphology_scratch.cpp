// =====================================================
// morphology_scratch.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Morphological filtering implemented FROM SCRATCH
//          without using OpenCV morphological functions.
//          Implements custom erosion, dilation, opening, closing.
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

// ============================================================
// From-scratch morphological operations
// ============================================================

/*
 * Custom erosion: for each foreground pixel, check that ALL
 * pixels under the structuring element are also foreground.
 * If any neighbor is background, the output pixel becomes background.
 *
 * Parameters:
 *   src       - input binary image (CV_8UC1, values 0 or 255)
 *   dst       - output eroded image
 *   kernelH   - structuring element half-height (full height = 2*kernelH + 1)
 *   kernelW   - structuring element half-width  (full width  = 2*kernelW + 1)
 */
void customErosion(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    int rows = src.rows;
    int cols = src.cols;
    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            bool allForeground = true;

            // Check all pixels within the structuring element window
            for (int ki = -kernelH; ki <= kernelH && allForeground; ki++) {
                for (int kj = -kernelW; kj <= kernelW && allForeground; kj++) {
                    int ni = i + ki;
                    int nj = j + kj;

                    // Treat out-of-bounds pixels as background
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
 * Custom dilation: for each pixel, if ANY pixel under the
 * structuring element is foreground, the output pixel becomes foreground.
 *
 * Parameters:
 *   src       - input binary image (CV_8UC1, values 0 or 255)
 *   dst       - output dilated image
 *   kernelH   - structuring element half-height
 *   kernelW   - structuring element half-width
 */
void customDilation(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    int rows = src.rows;
    int cols = src.cols;
    dst = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            bool anyForeground = false;

            // Check all pixels within the structuring element window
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
 * Opening: erosion followed by dilation.
 * Removes small noise blobs while preserving object shape.
 */
void customOpening(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat eroded;
    customErosion(src, eroded, kernelH, kernelW);
    customDilation(eroded, dst, kernelH, kernelW);
}

/*
 * Closing: dilation followed by erosion.
 * Fills small holes and gaps while preserving object shape.
 */
void customClosing(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat dilated;
    customDilation(src, dilated, kernelH, kernelW);
    customErosion(dilated, dst, kernelH, kernelW);
}

/*
 * Full morphological cleanup pipeline (from scratch):
 *   1. Opening to remove small noise specks
 *   2. Closing to fill small holes in the object
 *
 * This replaces the OpenCV-based morphologicalCleanup() used
 * in earlier tasks.
 */
void morphologicalCleanup(const cv::Mat &src, cv::Mat &dst, int kernelH = 2, int kernelW = 2) {
    cv::Mat temp;
    customOpening(src, temp, kernelH, kernelW);
    customClosing(temp, dst, kernelH, kernelW);
}

// ============================================================
// Thresholding (same as Task 1)
// ============================================================

void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(grey, grey, cv::Size(5, 5), 0);
    cv::threshold(grey, dst, thresholdValue, 255, cv::THRESH_BINARY_INV);
}

int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
}

// ============================================================
// Main — demonstrates from-scratch morphology with side-by-side
// comparison against OpenCV's built-in morphological operations
// ============================================================

int main(int argc, char *argv[]) {
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }

    cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Cleaned (from scratch)", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Cleaned (OpenCV)", cv::WINDOW_AUTOSIZE);

    int manualThreshold = 128;
    int kernelSize = 2;  // half-size → full 5x5 kernel
    bool useDynamic = false;

    cv::createTrackbar("Threshold", "Thresholded", &manualThreshold, 255);
    cv::createTrackbar("Kernel Half", "Cleaned (from scratch)", &kernelSize, 10);

    std::cout << "\n=== From-Scratch Morphology Demo ===" << std::endl;
    std::cout << "Controls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  d - Toggle dynamic threshold" << std::endl;
    std::cout << "  s - Save comparison frames" << std::endl;

    cv::Mat frame, thresholded, cleanedScratch, cleanedCV;

    for (;;) {
        cap >> frame;
        if (frame.empty()) break;

        int thresh = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        thresholdImage(frame, thresholded, thresh);

        // From-scratch morphological cleanup
        morphologicalCleanup(thresholded, cleanedScratch, kernelSize, kernelSize);

        // OpenCV morphological cleanup (for comparison)
        {
            int fullSize = 2 * kernelSize + 1;
            cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT,
                                                       cv::Size(fullSize, fullSize));
            cv::Mat temp;
            cv::morphologyEx(thresholded, temp, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(temp, cleanedCV, cv::MORPH_CLOSE, kernel);
        }

        // HUD
        char text[128];
        sprintf(text, "Thresh: %d | Kernel: %dx%d",
                thresh, 2 * kernelSize + 1, 2 * kernelSize + 1);
        cv::putText(frame, text, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);

        cv::imshow("Original", frame);
        cv::imshow("Thresholded", thresholded);
        cv::imshow("Cleaned (from scratch)", cleanedScratch);
        cv::imshow("Cleaned (OpenCV)", cleanedCV);

        int key = cv::waitKey(10);
        if (key == 'q') break;
        else if (key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if (key == 's') {
            cv::imwrite("morph_thresholded.jpg", thresholded);
            cv::imwrite("morph_scratch.jpg", cleanedScratch);
            cv::imwrite("morph_opencv.jpg", cleanedCV);
            std::cout << "Comparison frames saved!" << std::endl;
        }
    }

    return 0;
}
