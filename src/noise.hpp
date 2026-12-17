#pragma once

#include <random>
#include <opencv2/core.hpp>


cv::Mat gaussianNoise(int height, int width, double std, double c, std::mt19937& gen);
cv::Mat gaussianNoise(const cv::Mat& img, double c, std::mt19937& gen);

cv::Mat saltAndPepperImpulseNoise(const cv::Mat& img, double p, std::mt19937& gen);
cv::Mat bipolarImpulseNoise(const cv::Mat& img, double p, int n1, int n2, std::mt19937& gen);
cv::Mat randomImpulseNoise(const cv::Mat& img, double p, int n_min, int n_max, std::mt19937& gen);
cv::Mat speckleNoise(const cv::Mat& img, double c, std::mt19937& gen);

