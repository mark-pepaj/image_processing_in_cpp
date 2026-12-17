#include <iostream>
#include <random>
#include <string>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "statistics.hpp"
#include "filters.hpp"
#include "noise.hpp"


int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    
    std::string img_file = "DATA/cameraman.tif";
    cv::Mat img = cv::imread(img_file, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "Could not load image\n";
        return 1;
    }

    std::cout << "Mean:               " << getMean(img) << "\n"; 
    std::cout << "Variance:           " << getVariance(img) << "\n"; 
    std::cout << "Standard Deviation: " << getStd(img) << "\n"; 
    
    //std::mt19937 gen(42);
    //std::mt19937 gen(std::random_device{}());

    
    return 0;
}


