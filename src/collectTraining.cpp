// =====================================================
// collectTraining.cpp
// Name: Samarth Goel
// Date: 2026-02-02
// Purpose: Collect training data for object recognition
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
    double aspectRatio;  // width/height of bounding box
};

double computeOrientation(cv::Moments &m) {
    if(m.mu20 == m.mu02) return 0.0;
    return 0.5 * atan2(2 * m.mu11, m.mu20 - m.mu02);
}

RegionFeatures extractLargestRegion(cv::Mat &binary, int minArea = 500) {
    RegionFeatures rf;
    rf.label = -1;
    
    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(binary, labels, stats, centroids);
    
    // Find largest region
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
    
    // Create mask for this region
    cv::Mat mask = (labels == largestLabel);
    mask.convertTo(mask, CV_8U, 255);
    
    // Compute moments
    cv::Moments moments = cv::moments(mask, true);
    rf.orientation = computeOrientation(moments);
    cv::HuMoments(moments, rf.huMoments);
    
    // Bounding box
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    rf.boundingBox = cv::minAreaRect(points);
    
    // Compute features
    double boxArea = rf.boundingBox.size.width * rf.boundingBox.size.height;
    rf.percentFilled = (boxArea > 0) ? largestArea / boxArea : 0;
    rf.aspectRatio = rf.boundingBox.size.width / rf.boundingBox.size.height;
    
    return rf;
}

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

void drawFeatures(cv::Mat &display, const RegionFeatures &rf) {
    if(rf.label == -1) return;
    
    // Centroid
    cv::circle(display, rf.centroid, 8, cv::Scalar(0, 255, 0), -1);
    
    // Bounding box
    cv::Point2f vertices[4];
    rf.boundingBox.points(vertices);
    for(int i = 0; i < 4; i++) {
        cv::line(display, vertices[i], vertices[(i+1)%4], cv::Scalar(255, 0, 0), 2);
    }
    
    // Orientation line
    int lineLen = 60;
    cv::Point endPt(rf.centroid.x + lineLen * cos(rf.orientation),
                   rf.centroid.y + lineLen * sin(rf.orientation));
    cv::line(display, rf.centroid, endPt, cv::Scalar(0, 0, 255), 3);
}

/*
 * Save features to CSV file
 * Format: object_name, huMoment1, huMoment2, ..., huMoment7, percentFilled, aspectRatio
 */
void saveTrainingData(const std::string &objectName, const RegionFeatures &rf, const std::string &filename) {
    std::ofstream file;
    file.open(filename, std::ios::app);
    
    file << objectName;
    for(int i = 0; i < 7; i++) {
        file << "," << rf.huMoments[i];
    }
    file << "," << rf.percentFilled;
    file << "," << rf.aspectRatio;
    file << std::endl;
    
    file.close();
    std::cout << "Saved training sample for: " << objectName << std::endl;
}

int main(int argc, char *argv[]) {
    if(argc < 2) {
        std::cout << "Usage: collectTraining <object_name>" << std::endl;
        std::cout << "Example: collectTraining phone" << std::endl;
        return -1;
    }
    
    std::string objectName = argv[1];
    std::string trainingFile = "training_data/features.csv";
    
    cv::VideoCapture *capdev = new cv::VideoCapture(0);
    if(!capdev->isOpened()) {
        std::cerr << "Unable to open video device" << std::endl;
        return -1;
    }
    
    cv::namedWindow("Training: " + objectName, cv::WINDOW_AUTOSIZE);
    
    cv::Mat frame, thresholded, cleaned;
    int threshold = 128;
    int sampleCount = 0;
    
    cv::createTrackbar("Threshold", "Training: " + objectName, &threshold, 255);
    
    std::cout << "\n=== Training Data Collection ===" << std::endl;
    std::cout << "Object: " << objectName << std::endl;
    std::cout << "\nInstructions:" << std::endl;
    std::cout << "1. Place the " << objectName << " on white surface" << std::endl;
    std::cout << "2. Rotate it to different orientations" << std::endl;
    std::cout << "3. Press SPACE to capture a training sample" << std::endl;
    std::cout << "4. Collect 5-10 samples at different rotations" << std::endl;
    std::cout << "5. Press 'q' when done with this object" << std::endl;
    std::cout << "\nControls:" << std::endl;
    std::cout << "  SPACE - Capture training sample" << std::endl;
    std::cout << "  q - Finish and move to next object" << std::endl;
    
    for(;;) {
        *capdev >> frame;
        if(frame.empty()) break;
        
        // Process
        thresholdImage(frame, thresholded, threshold);
        morphologicalCleanup(thresholded, cleaned);
        
        // Extract features from largest region
        RegionFeatures rf = extractLargestRegion(cleaned, 500);
        
        // Draw on display
        cv::Mat display = frame.clone();
        drawFeatures(display, rf);
        
        // Add instructions
        char text[128];
        sprintf(text, "Samples: %d | Press SPACE to capture", sampleCount);
        cv::putText(display, text, cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        
        cv::imshow("Training: " + objectName, display);
        
        // Handle keys
        int key = cv::waitKey(10);
        if(key == 'q') {
            break;
        }
        else if(key == ' ') {  // Spacebar
            if(rf.label != -1) {
                saveTrainingData(objectName, rf, trainingFile);
                sampleCount++;
                std::cout << "Captured sample " << sampleCount << " for " << objectName << std::endl;
            } else {
                std::cout << "No object detected! Make sure object is visible." << std::endl;
            }
        }
    }
    
    std::cout << "\nFinished collecting " << sampleCount << " samples for " << objectName << std::endl;
    std::cout << "Training data saved to: " << trainingFile << std::endl;
    
    delete capdev;
    return 0;
}