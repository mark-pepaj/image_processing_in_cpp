#pragma once

#include <cstdint>
#include <vector>
#include <opencv2/core.hpp>

int getMin(const cv::Mat& img);
int getMax(const cv::Mat& img);

double getMean(const cv::Mat& img);
double getMean(const std::vector<uint8_t>& A);

double getVariance(const cv::Mat& img);
double getVariance(const std::vector<uint8_t>& A);

double getStd(const cv::Mat& img);
double getStd(const std::vector<uint8_t>& A);

double getSNR(const cv::Mat& img, double mean, double std);
double getSNR(const cv::Mat& img);

double getMSE(const cv::Mat& img1, const cv::Mat& img2);

double getRMSE(const cv::Mat& img1, const cv::Mat& img2, double mse);
double getRMSE(const cv::Mat& img1, const cv::Mat& img2);

double getPSNR(const cv::Mat& img1, const cv::Mat& img2, double rmse);
double getPSNR(const cv::Mat& img1, const cv::Mat& img2);

