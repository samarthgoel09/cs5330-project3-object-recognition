// =====================================================
// threshold.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Real-time object detection with thresholding
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>

/*
 * Threshold image to separate dark objects from white background
 * Uses adaptive thresholding based on image statistics
 * Returns binary image (0 = background, 255 = object)
 */
void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue = 128) {
    // Convert to grayscale
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    
    // Threshold: pixels darker than threshold become white (255)
    // pixels brighter become black (0)
    // Inverted so objects (dark) are white in binary image
    cv::threshold(grey, dst, thresholdValue, 255, cv::THRESH_BINARY_INV);
}

/*
 * Compute dynamic threshold using simple statistics
 * Takes mean of image and sets threshold slightly above it
 */
int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    
    cv::Scalar meanVal = cv::mean(grey);
    
    // Set threshold slightly below mean (objects are darker than background)
    int threshold = (int)(meanVal[0] * 0.8);
    
    return threshold;
}

int main(int argc, char *argv[]) {
    cv::VideoCapture *capdev;
    
    // Open webcam
    capdev = new cv::VideoCapture(0);
    if(!capdev->isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }
    
    // Get video properties
    cv::Size frameSize((int)capdev->get(cv::CAP_PROP_FRAME_WIDTH),
                       (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "Video size: " << frameSize.width << "x" << frameSize.height << std::endl;
    
    // Create windows
    cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Thresholded", cv::WINDOW_AUTOSIZE);
    
    cv::Mat frame, thresholded;
    int manualThreshold = 128;
    bool useDynamic = false;
    
    // Create trackbar for manual threshold adjustment
    cv::createTrackbar("Threshold", "Thresholded", &manualThreshold, 255);
    
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  d - Toggle dynamic threshold" << std::endl;
    std::cout << "  s - Save current frame" << std::endl;
    std::cout << "  Use trackbar to adjust threshold manually" << std::endl;
    
    for(;;) {
        *capdev >> frame;
        if(frame.empty()) {
            std::cerr << "Frame is empty" << std::endl;
            break;
        }
        
        // Compute threshold
        int threshold = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        
        // Apply thresholding
        thresholdImage(frame, thresholded, threshold);
        
        // Display threshold value on image
        char text[64];
        sprintf(text, "Threshold: %d %s", threshold, useDynamic ? "(dynamic)" : "(manual)");
        cv::putText(frame, text, cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        
        // Display images
        cv::imshow("Original", frame);
        cv::imshow("Thresholded", thresholded);
        
        // Handle keypresses
        char key = cv::waitKey(10);
        if(key == 'q') {
            break;
        }
        else if(key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if(key == 's') {
            cv::imwrite("original.jpg", frame);
            cv::imwrite("thresholded.jpg", thresholded);
            std::cout << "Images saved!" << std::endl;
        }
    }
    
    delete capdev;
    return 0;
}