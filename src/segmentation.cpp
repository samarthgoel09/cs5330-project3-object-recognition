// =====================================================
// segmentation.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Connected components segmentation and region visualization
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

/*
 * Threshold image
 */
void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::threshold(grey, dst, thresholdValue, 255, cv::THRESH_BINARY_INV);
}

/*
 * Morphological cleanup
 */
void morphologicalCleanup(cv::Mat &src, cv::Mat &dst) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::Mat temp;
    cv::morphologyEx(src, temp, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(temp, dst, cv::MORPH_CLOSE, kernel);
}

/*
 * Create a colored region map for visualization
 * Each region gets a different color from a predefined palette
 * Small regions (< minArea) are ignored
 */
cv::Mat createRegionMap(cv::Mat &labels, cv::Mat &stats, int numLabels, int minArea = 500) {
    cv::Mat regionMap = cv::Mat::zeros(labels.size(), CV_8UC3);
    
    // Color palette (256 distinct colors)
    std::vector<cv::Vec3b> palette;
    cv::RNG rng(12345);
    for(int i = 0; i < 256; i++) {
        palette.push_back(cv::Vec3b(rng.uniform(50, 255),
                                    rng.uniform(50, 255),
                                    rng.uniform(50, 255)));
    }
    
    // Color each region
    int regionCount = 0;
    for(int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        
        // Ignore small regions
        if(area < minArea) continue;
        
        // Assign color to this region
        cv::Vec3b color = palette[regionCount % palette.size()];
        regionCount++;
        
        // Color all pixels in this region
        for(int i = 0; i < labels.rows; i++) {
            int *labelRow = labels.ptr<int>(i);
            cv::Vec3b *mapRow = regionMap.ptr<cv::Vec3b>(i);
            
            for(int j = 0; j < labels.cols; j++) {
                if(labelRow[j] == label) {
                    mapRow[j] = color;
                }
            }
        }
    }
    
    return regionMap;
}

/*
 * Compute dynamic threshold
 */
int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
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
    cv::namedWindow("Region Map", cv::WINDOW_AUTOSIZE);
    
    cv::Mat frame, thresholded, cleaned;
    int manualThreshold = 128;
    int minRegionSize = 500;
    bool useDynamic = false;
    
    cv::createTrackbar("Threshold", "Thresholded", &manualThreshold, 255);
    cv::createTrackbar("Min Region Size", "Region Map", &minRegionSize, 5000);
    
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  d - Toggle dynamic threshold" << std::endl;
    std::cout << "  s - Save current frames" << std::endl;
    std::cout << "  Trackbars: Adjust threshold and minimum region size" << std::endl;
    
    for(;;) {
        *capdev >> frame;
        if(frame.empty()) break;
        
        // Threshold
        int threshold = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        thresholdImage(frame, thresholded, threshold);
        
        // Morphological cleanup
        morphologicalCleanup(thresholded, cleaned);
        
        // Connected components analysis
        cv::Mat labels, stats, centroids;
        int numLabels = cv::connectedComponentsWithStats(cleaned, labels, stats, centroids);
        
        // Create colored region map
        cv::Mat regionMap = createRegionMap(labels, stats, numLabels, minRegionSize);
        
        // Count significant regions
        int regionCount = 0;
        for(int i = 1; i < numLabels; i++) {
            if(stats.at<int>(i, cv::CC_STAT_AREA) >= minRegionSize) {
                regionCount++;
            }
        }
        
        // Add info to frame
        char text[128];
        sprintf(text, "Threshold: %d | Regions: %d", threshold, regionCount);
        cv::putText(frame, text, cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        
        // Display
        cv::imshow("Original", frame);
        cv::imshow("Thresholded", thresholded);
        cv::imshow("Cleaned", cleaned);
        cv::imshow("Region Map", regionMap);
        
        // Handle keys
        char key = cv::waitKey(10);
        if(key == 'q') break;
        else if(key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if(key == 's') {
            cv::imwrite("task1_original.jpg", frame);
            cv::imwrite("task1_thresholded.jpg", thresholded);
            cv::imwrite("task2_cleaned.jpg", cleaned);
            cv::imwrite("task3_regionmap.jpg", regionMap);
            std::cout << "Images saved!" << std::endl;
        }
    }
    
    delete capdev;
    return 0;
}