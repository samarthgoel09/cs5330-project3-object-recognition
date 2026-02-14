// =====================================================
// features_compute.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Compute region features (orientation, moments, bounding box)
// =====================================================

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

/*
 * Structure to hold features for a single region
 */
struct RegionFeatures {
    int label;
    cv::Point centroid;
    double orientation;      // in radians
    cv::RotatedRect boundingBox;
    double percentFilled;    // how much of bounding box is filled
    double huMoments[7];     // Hu moment invariants
};

/*
 * Compute axis of least central moment (orientation)
 * Formula: theta = 0.5 * atan2(2*mu11, mu20 - mu02)
 */
double computeOrientation(cv::Moments &m) {
    double mu11 = m.mu11;
    double mu20 = m.mu20;
    double mu02 = m.mu02;
    
    // Avoid division by zero
    if(mu20 == mu02) return 0.0;
    
    double theta = 0.5 * atan2(2 * mu11, mu20 - mu02);
    return theta;
}

/*
 * Extract features for all significant regions
 */
std::vector<RegionFeatures> extractRegionFeatures(cv::Mat &binary, int minArea = 500) {
    std::vector<RegionFeatures> features;
    
    // Connected components
    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);
    
    // Process each region
    for(int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        
        // Skip small regions
        if(area < minArea) continue;
        
        RegionFeatures rf;
        rf.label = label;
        
        // Get centroid
        rf.centroid = cv::Point((int)centroids.at<double>(label, 0),
                                (int)centroids.at<double>(label, 1));
        
        // Create binary mask for this region
        cv::Mat regionMask = (labels == label);
        regionMask.convertTo(regionMask, CV_8U, 255);
        
        // Compute moments
        cv::Moments moments = cv::moments(regionMask, true);
        
        // Compute orientation
        rf.orientation = computeOrientation(moments);
        
        // Compute Hu moments (rotation/scale/translation invariant)
        cv::HuMoments(moments, rf.huMoments);
        
        // Get oriented bounding box
        std::vector<cv::Point> points;
        cv::findNonZero(regionMask, points);
        rf.boundingBox = cv::minAreaRect(points);
        
        // Compute percent filled
        double boxArea = rf.boundingBox.size.width * rf.boundingBox.size.height;
        rf.percentFilled = (boxArea > 0) ? area / boxArea : 0;
        
        features.push_back(rf);
    }
    
    return features;
}

/*
 * Draw features on the display image
 */
void drawFeatures(cv::Mat &display, const std::vector<RegionFeatures> &features) {
    for(const auto &rf : features) {
        // Draw centroid
        cv::circle(display, rf.centroid, 5, cv::Scalar(0, 255, 0), -1);
        
        // Draw oriented bounding box
        cv::Point2f vertices[4];
        rf.boundingBox.points(vertices);
        for(int i = 0; i < 4; i++) {
            cv::line(display, vertices[i], vertices[(i+1)%4], cv::Scalar(255, 0, 0), 2);
        }
        
        // Draw orientation line
        int lineLen = 50;
        cv::Point endPt(rf.centroid.x + lineLen * cos(rf.orientation),
                       rf.centroid.y + lineLen * sin(rf.orientation));
        cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 2);
        
        // Display text info
        char text[128];
        sprintf(text, "Angle: %.1f deg", rf.orientation * 180.0 / CV_PI);
        cv::putText(display, text, cv::Point(rf.centroid.x + 10, rf.centroid.y - 10),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 0), 1);
    }
}

/*
 * Threshold and cleanup functions (from previous tasks)
 */
void thresholdImage(cv::Mat &src, cv::Mat &dst, int thresholdValue) {
    cv::Mat grey;
    cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
    cv::threshold(grey, dst, thresholdValue, 255, cv::THRESH_BINARY_INV);
}

void morphologicalCleanup(cv::Mat &src, cv::Mat &dst) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::Mat temp;
    cv::morphologyEx(src, temp, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(temp, dst, cv::MORPH_CLOSE, kernel);
}

int computeDynamicThreshold(cv::Mat &img) {
    cv::Mat grey;
    cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
    return (int)(cv::mean(grey)[0] * 0.8);
}

/*
 * Create colored region map
 */
cv::Mat createRegionMap(cv::Mat &labels, cv::Mat &stats, int numLabels, int minArea) {
    cv::Mat regionMap = cv::Mat::zeros(labels.size(), CV_8UC3);
    cv::RNG rng(12345);
    
    std::vector<cv::Vec3b> palette;
    for(int i = 0; i < 256; i++) {
        palette.push_back(cv::Vec3b(rng.uniform(50, 255),
                                    rng.uniform(50, 255),
                                    rng.uniform(50, 255)));
    }
    
    int regionCount = 0;
    for(int label = 1; label < numLabels; label++) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if(area < minArea) continue;
        
        cv::Vec3b color = palette[regionCount % palette.size()];
        regionCount++;
        
        for(int i = 0; i < labels.rows; i++) {
            int *labelRow = labels.ptr<int>(i);
            cv::Vec3b *mapRow = regionMap.ptr<cv::Vec3b>(i);
            for(int j = 0; j < labels.cols; j++) {
                if(labelRow[j] == label) mapRow[j] = color;
            }
        }
    }
    
    return regionMap;
}

int main(int argc, char *argv[]) {
    cv::VideoCapture *capdev = new cv::VideoCapture(0);
    if(!capdev->isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }
    
    cv::namedWindow("Original", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Region Map", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Features", cv::WINDOW_AUTOSIZE);
    
    cv::Mat frame, thresholded, cleaned;
    int manualThreshold = 128;
    int minRegionSize = 500;
    bool useDynamic = false;
    
    cv::createTrackbar("Threshold", "Region Map", &manualThreshold, 255);
    cv::createTrackbar("Min Size", "Region Map", &minRegionSize, 5000);
    
    std::cout << "\nControls:" << std::endl;
    std::cout << "  q - Quit" << std::endl;
    std::cout << "  d - Toggle dynamic threshold" << std::endl;
    std::cout << "  s - Save frames and print features" << std::endl;
    
    for(;;) {
        *capdev >> frame;
        if(frame.empty()) break;
        
        // Process pipeline
        int threshold = useDynamic ? computeDynamicThreshold(frame) : manualThreshold;
        thresholdImage(frame, thresholded, threshold);
        morphologicalCleanup(thresholded, cleaned);
        
        // Extract features
        std::vector<RegionFeatures> regionFeatures = extractRegionFeatures(cleaned, minRegionSize);
        
        // Create visualizations
        cv::Mat labels, stats, centroids;
        int numLabels = cv::connectedComponentsWithStats(cleaned, labels, stats, centroids);
        cv::Mat regionMap = createRegionMap(labels, stats, numLabels, minRegionSize);
        
        // Draw features on a copy of original
        cv::Mat featureDisplay = frame.clone();
        drawFeatures(featureDisplay, regionFeatures);
        
        // Add info
        char text[128];
        sprintf(text, "Regions: %d | Threshold: %d", (int)regionFeatures.size(), threshold);
        cv::putText(featureDisplay, text, cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        
        // Display
        cv::imshow("Original", frame);
        cv::imshow("Region Map", regionMap);
        cv::imshow("Features", featureDisplay);
        
        // Handle keys
        char key = cv::waitKey(10);
        if(key == 'q') break;
        else if(key == 'd') {
            useDynamic = !useDynamic;
            std::cout << "Dynamic threshold: " << (useDynamic ? "ON" : "OFF") << std::endl;
        }
        else if(key == 's') {
            cv::imwrite("task3_regionmap.jpg", regionMap);
            cv::imwrite("task4_features.jpg", featureDisplay);
            
            // Print features to console
            std::cout << "\n=== Region Features ===" << std::endl;
            for(size_t i = 0; i < regionFeatures.size(); i++) {
                const auto &rf = regionFeatures[i];
                std::cout << "Region " << (i+1) << ":" << std::endl;
                std::cout << "  Centroid: (" << rf.centroid.x << ", " << rf.centroid.y << ")" << std::endl;
                std::cout << "  Orientation: " << (rf.orientation * 180.0 / CV_PI) << " degrees" << std::endl;
                std::cout << "  Bounding box: " << rf.boundingBox.size.width << "x" 
                         << rf.boundingBox.size.height << std::endl;
                std::cout << "  Percent filled: " << (rf.percentFilled * 100) << "%" << std::endl;
                std::cout << "  Hu moments: ";
                for(int j = 0; j < 7; j++) std::cout << rf.huMoments[j] << " ";
                std::cout << std::endl;
            }
        }
    }
    
    delete capdev;
    return 0;
}