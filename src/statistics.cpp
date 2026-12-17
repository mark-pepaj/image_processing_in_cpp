#include "statistics.hpp"

#include <vector>
#include <cmath>
#include <limits>


int getMin(const cv::Mat& img) {
    int min = img.at<uint8_t>(0, 0);
    
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            if (min > img.at<uint8_t>(i, j)) {
                min = img.at<uint8_t>(i, j);
            }
        }
    }
    return min;
}

int getMax(const cv::Mat& img) {
    int max = img.at<uint8_t>(0, 0);

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            if (max < img.at<uint8_t>(i, j)) {
                max = img.at<uint8_t>(i, j);
            }
        }
    }
    return max;
}


double getMean(const cv::Mat& img) {
    int64_t sum = 0;
    for (int i = 0; i < img.rows; i++) {
        const uint8_t* row = img.ptr<uint8_t>(i);
        for (int j = 0; j < img.cols; j++) { sum += row[j]; }
    }
    return double(sum) / img.total();
}
    

double getMean(const std::vector<uint8_t>& A) {
    int64_t sum = 0;
    for (int i = 0; i < A.size(); i++) { sum += A[i]; }
    return double(sum) / A.size();
}


double getVariance(const cv::Mat& img) {
    int64_t sum = 0;
    int64_t squares_sum = 0;

    for (int i = 0; i < img.rows; i++) {
        const uint8_t* row = img.ptr<uint8_t>(i);
        for (int j = 0; j < img.cols; j++) {
            int value = row[j];
            sum         += value;
            squares_sum += value * value;
        }
    }
    double mean = double(sum) / img.total();
    return double(squares_sum) / img.total() - mean * mean;
}



double getVariance(const std::vector<uint8_t>& A) {
    int64_t sum = 0;
    int64_t squares_sum = 0;
    
    for (uint8_t a : A) {
        int value = a;
        sum += value;
        squares_sum += value * value;
    }
    double mean = double(sum) / A.size();
    return double(squares_sum) / A.size() - mean * mean;
}


double getStd(const cv::Mat& img) {
    return std::sqrt(getVariance(img));
}

double getStd(const std::vector<uint8_t>& A) {
    return std::sqrt(getVariance(A));
}


double getSNR(const cv::Mat& img, double mean, double std) {
    return mean / std;
}
double getSNR(const cv::Mat& img) {
    return getSNR(img, getMean(img), getStd(img));
}


double getMSE(const cv::Mat& img1, const cv::Mat& img2) {
    int64_t sum = 0;
    for (int i = 0; i < img1.rows; i++) {
        const uint8_t* row1 = img1.ptr<uint8_t>(i);
        const uint8_t* row2 = img2.ptr<uint8_t>(i);
        for (int j = 0; j < img1.cols; j++) {
            int diff = row1[j] - row2[j];
            sum += diff * diff;
        }
    }
    return double(sum) / img1.total();
}


double getRMSE(const cv::Mat& img1, const cv::Mat& img2, double mse) {
    return std::sqrt(mse);
}
double getRMSE(const cv::Mat& img1, const cv::Mat& img2) {
    return getRMSE(img1, img2, getMSE(img1, img2));
}


double getPSNR(const cv::Mat& img1, const cv::Mat& img2, double rmse) {
    return (rmse > 0) ? 20 * std::log10(255 / rmse) : std::numeric_limits<double>::infinity();
}
double getPSNR(const cv::Mat& img1, const cv::Mat& img2) {
    return getPSNR(img1, img2, getRMSE(img1, img2));
}

