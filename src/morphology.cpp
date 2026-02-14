// =====================================================
// morphology.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Morphological filtering to clean up binary images
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>

/*
 * Apply morphological operations to clean up binary image
 * Strategy: erosion followed by dilation (opening) to remove noise
 * then dilation followed by erosion (closing) to fill holes
 */
void morphologicalCleanup(cv::Mat &src, cv::Mat &dst) {
    cv::Mat temp;
    
    // Create structuring element (5x5 square)
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    
    // Opening: erosion then dilation (removes small noise)
    cv::erode(src, temp, kernel, cv::Point(-1,-1), 1);
    cv::dilate(temp, temp, kernel, cv::Point(-1,-1), 1);
    
    // Closing: dilation then erosion (fills small holes)
    cv::dilate(temp, dst, kernel, cv::Point(-1,-1), 1);
    cv::erode(dst, dst, kernel, cv::Point(-1,-1), 1);
}

/*
 * Threshold image to separate objects from background
 */
void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::threshold(grey, dst, thresholdValue, 255, cv::THRESH_BINARY_INV);
}

/*
 * Compute dynamic threshold
 */
int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    cv::Scalar meanVal = cv::mean(grey);
    return (int)(meanVal[0] * 0.8);
}

int main(int argc, char *argv[]) {
    cv::VideoCapture *capdev = new cv::VideoCapture(0);
    if(!capdev->isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }
    
    cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Cleaned", cv::WINDOW_AUTOSIZE);
    
    cv::Mat frame, thresholded, cleaned;
    int manualThreshold = 128;
    bool useDynamic = false;
    bool showMorphology = true;
    
    cv::createTrackbar("Threshold", "Thresholded", &manualThreshold, 255);
    
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  d - Toggle dynamic threshold" << std::endl;
    std::cout << "  m - Toggle morphology display" << std::endl;
    std::cout << "  s - Save current frames" << std::endl;
    
    for(;;) {
        *capdev >> frame;
        if(frame.empty()) break;
        
        // Threshold
        int threshold = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        thresholdImage(frame, thresholded, threshold);
        
        // Apply morphological cleanup
        morphologicalCleanup(thresholded, cleaned);
        
        // Add labels
        char text[64];
        sprintf(text, "Threshold: %d %s", threshold, useDynamic ? "(dynamic)" : "(manual)");
        cv::putText(frame, text, cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        
        // Display
        cv::imshow("Original", frame);
        cv::imshow("Thresholded", thresholded);
        if(showMorphology) {
            cv::imshow("Cleaned", cleaned);
        }
        
        // Handle keys
        char key = cv::waitKey(10);
        if(key == 'q') break;
        else if(key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if(key == 'm') {
            showMorphology = !showMorphology;
            if(!showMorphology) cv::destroyWindow("Cleaned");
            std::cout << "Morphology: " << (showMorphology ? "ON" : "OFF") << std::endl;
        }
        else if(key == 's') {
            cv::imwrite("task1_original.jpg", frame);
            cv::imwrite("task1_thresholded.jpg", thresholded);
            cv::imwrite("task2_cleaned.jpg", cleaned);
            std::cout << "Images saved!" << std::endl;
        }
    }
    
    delete capdev;
    return 0;
}