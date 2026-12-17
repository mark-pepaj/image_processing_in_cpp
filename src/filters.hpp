#pragma once

#include <opencv2/core.hpp>


cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel);
cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel, int iters);

cv::Mat meanFilter(const cv::Mat& img, int window_size);
cv::Mat meanFilter(const cv::Mat& img, int window_size, int iters);

cv::Mat medianFilter(const cv::Mat& img, int window_size);
cv::Mat medianFilter(const cv::Mat& img, int window_size, int iters);

cv::Mat rankOrderEV(const cv::Mat& img, int window_size, double ev, double ev_scaler, bool adaptive);
cv::Mat rankOrderEV(const cv::Mat& img, int window_size, double ev, double ev_scaler, bool adaptive, int iters);

cv::Mat rankOrderER(const cv::Mat& img, int window_size, int er);
cv::Mat rankOrderER(const cv::Mat& img, int window_size, int er, int iters);

cv::Mat drid(const cv::Mat& img, int r, int s, int window_size, int er);
cv::Mat drid(const cv::Mat& img, int r, int s, int window_size, int er, int iters);


cv::Mat laplace1(const cv::Mat& img, bool upward);
cv::Mat laplace2(const cv::Mat& img, bool upward);
cv::Mat sobel(const cv::Mat& img, bool horizontal);
cv::Mat prewitt(const cv::Mat& img, bool horizontal);
cv::Mat invertColors(const cv::Mat& img);
