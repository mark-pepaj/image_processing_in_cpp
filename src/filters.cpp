#include "filters.hpp"
#include "statistics.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>


cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel) {
    int rj = kernel.rows / 2;
    int ri = kernel.cols / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, rj, rj, ri, ri, cv::BORDER_REFLECT_101);

    cv::Mat filtered_img(img.size(), CV_8UC1); 

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            double sum = 0;
            for (int ki = 0; ki < kernel.rows; ki++) {
                for (int kj = 0; kj < kernel.cols; kj++) {
                    uint8_t pixel = padded.at<uint8_t>(i + ki, j + kj);
                    sum += pixel * kernel.at<float>(kernel.rows - 1 - ki, kernel.cols - 1 - kj);
                }
            }
            filtered_img.at<uint8_t>(i, j) = cv::saturate_cast<uint8_t>(sum);
        }
    }
    return filtered_img;
}


cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = linearConvolutionWithWindow(filtered_img, kernel);
    }
    return filtered_img;
}


cv::Mat meanFilter(const cv::Mat& img, int window_size) {
    cv::Mat kernel = cv::Mat::ones(window_size, window_size, CV_32F) / (window_size * window_size);
    return linearConvolutionWithWindow(img, kernel);
}

cv::Mat meanFilter(const cv::Mat& img, int window_size, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = meanFilter(filtered_img, window_size);
    }
    return filtered_img;
}


//cv::Mat gaussianFilter(const cv::Mat& img, int window_size) {
//
//}


cv::Mat medianFilter(const cv::Mat& img, int window_size) {

    cv::Mat filtered_img = img.clone();
    cv::Mat padded;
    int r = window_size / 2;
    cv::copyMakeBorder(img, padded, r, r, r, r, cv::BORDER_REFLECT_101);

    std::vector<uint8_t> variational_series;
    variational_series.reserve(window_size * window_size);

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {

            variational_series.clear();
            for (int wi = 0; wi < window_size; wi++) {
                for (int wj = 0; wj < window_size; wj++) {
                    variational_series.push_back(padded.at<uint8_t>(i + wi, j + wj));
                }
            }

            std::sort(variational_series.begin(), variational_series.end());
            filtered_img.at<uint8_t>(i, j) = variational_series[int((window_size * window_size) / 2)];
        }
    }
    
    return filtered_img;
}


cv::Mat medianFilter(const cv::Mat& img, int window_size, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = medianFilter(filtered_img, window_size);
    }
    return filtered_img;
}

cv::Mat rankOrderEV(const cv::Mat& img, int window_size, double ev, double ev_scaler, bool adaptive) {
    cv::Mat filtered_img = img.clone();

    int p = window_size / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, p, p, p, p, cv::BORDER_REFLECT_101);

    std::vector<uint8_t> variational_series;
    std::vector<uint8_t> ev_interval;
    variational_series.reserve(window_size * window_size);
    
    int center_index = (window_size * window_size) / 2;

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            variational_series.clear();
            ev_interval.clear();
            
            for (int wi = 0; wi < window_size; wi++) {
                for (int wj = 0; wj < window_size; wj++) {
                    variational_series.push_back(padded.at<uint8_t>(i + wi, j + wj));
                }
            }
            uint8_t center_pixel = variational_series[center_index];
            std::sort(variational_series.begin(), variational_series.end());
            
            ev = adaptive ? ev_scaler * getStd(variational_series) : ev;
              
            for (int rank = 0; rank < variational_series.size(); rank++) {
                if (std::abs(center_pixel - variational_series[rank]) <= ev) {
                    ev_interval.push_back(variational_series[rank]);
                }
            }
            filtered_img.at<uint8_t>(i, j) = cv::saturate_cast<uint8_t>(getMean(ev_interval));
        }
    }
    return filtered_img;
}


cv::Mat rankOrderEV(const cv::Mat& img, int window_size, double ev, double ev_scaler, bool adaptive, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = rankOrderEV(filtered_img, window_size, ev, ev_scaler, adaptive);
    }
    return filtered_img;
}


cv::Mat rankOrderER(const cv::Mat& img, int window_size, int er) {
    if ((er < 0) || (er > window_size * window_size - 1)) {
        er = window_size * window_size - 1;
    }

    cv::Mat filtered_img = img.clone();

    int p = window_size / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, p, p, p, p, cv::BORDER_REFLECT_101);

    std::vector<std::pair<uint8_t, int>> variational_series;
    std::vector<uint8_t> er_interval;
    variational_series.reserve(window_size * window_size);
        
    int center_index = (window_size * window_size) / 2;

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            variational_series.clear();
            er_interval.clear();

            for (int wi = 0; wi < window_size; wi++) {
                for (int wj = 0; wj < window_size; wj++) {
                    variational_series.push_back({padded.at<uint8_t>(i + wi, j + wj), wi * window_size + wj});
                }
            }
            std::sort(variational_series.begin(), variational_series.end());
            int center_rank = 0;
            while (variational_series[center_rank].second != center_index) { center_rank++; }
            
            for (int r = 0; r < variational_series.size(); r++) {
                if (std::abs(center_rank - r) <= er) {
                    er_interval.push_back(variational_series[r].first);
                }
            }
            filtered_img.at<uint8_t>(i, j) = er_interval[er_interval.size() / 2];
        }
    }
    return filtered_img;
}


cv::Mat rankOrderER(const cv::Mat& img, int window_size, int er, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = rankOrderER(filtered_img, window_size, er);
    }
    return filtered_img;
}


cv::Mat drid(const cv::Mat& img, int r, int s, int window_size, int er) {
    if ((er < 0) || (er > window_size * window_size - 1)) {
        er = window_size * window_size - 1;
    }
    
    cv::Mat filtered_img = img.clone();

    int p = window_size / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, p, p, p, p, cv::BORDER_REFLECT_101);

    std::vector<std::pair<uint8_t, int>> variational_series;
    std::vector<uint8_t> er_interval;
    variational_series.reserve(window_size * window_size);
        
    int center_index = (window_size * window_size) / 2;
    int difference;

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            variational_series.clear();
            er_interval.clear();
            
            for (int wi = 0; wi < window_size; wi++) {
                for (int wj = 0; wj < window_size; wj++) {
                    variational_series.push_back({padded.at<uint8_t>(i + wi, j + wj), wi * window_size + wj});
                }
            }
            std::sort(variational_series.begin(), variational_series.end());
            int center_rank = 0;
            while (variational_series[center_rank].second != center_index) { center_rank++; }
            
            if ((center_rank >= 0) && (center_rank < r)) {
                difference = std::abs(variational_series[center_rank].first - variational_series[center_rank + 1].first);
            }
            else if ((center_rank >= variational_series.size() - r) && (center_rank < variational_series.size())) {
                difference = std::abs(variational_series[center_rank].first - variational_series[center_rank - 1].first);
            }
            else { continue; }

            if (difference >= s) {
                for (int rank = 0; rank < variational_series.size(); rank++) {
                    if (std::abs(center_rank - rank) <= er) {
                        er_interval.push_back(variational_series[rank].first);
                    }
                }
                filtered_img.at<uint8_t>(i, j) = er_interval[er_interval.size() / 2];
            }
            

        }
    }
    return filtered_img;
}

cv::Mat drid(const cv::Mat& img, int r, int s, int window_size, int er, int iters) {
    cv::Mat filtered_img = img.clone();
    for (int i = 0; i < iters; i++) {
        filtered_img = drid(filtered_img, r, s, window_size, er);
    }

    return filtered_img;
}





cv::Mat laplace1(const cv::Mat& img, bool upward) {
    cv::Mat kernel;
    if (upward) {
        kernel = cv::Mat_<float>({3, 3}, {0, -1,  0, -1,  4, -1, 0, -1, 0});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {0,  1, 0, 1, -4, 1, 0,  1, 0});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat laplace2(const cv::Mat& img, bool upward) {
    cv::Mat kernel;
    if (upward) {
        kernel = cv::Mat_<float>({3, 3}, {-1, -1, -1, -1, 8, -1, -1, -1, -1});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {1, 1, 1, 1, -8, 1, 1, 1, 1});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat sobel(const cv::Mat& img, bool horizontal) {
    cv::Mat kernel;
    if (horizontal) {
        kernel = cv::Mat_<float>({3, 3}, {-1, -2, -1, 0, 0, 0, 1, 2, 1});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {-1, 0, 1, -2, 0, 2, -1, 0, 1});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat prewitt(const cv::Mat& img, bool horizontal) {
    cv::Mat kernel;
    if (horizontal) {
        kernel = cv::Mat_<float>({3, 3}, {-1, -1, -1, 0, 0, 0, 1, 1, 1});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {-1, 0, 1, -1, 0, 1, -1, 0, 1});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat invertColors(const cv::Mat& img) {
    cv::Mat inverted = img.clone();
    for (int j = 0; j < inverted.rows; j++) {
        for (int i = 0; i < inverted.cols; i++) {
            uint8_t value = inverted.at<uint8_t>(j, i);
            inverted.at<uint8_t>(j, i) = 255 - value;
        }    
    }
    return inverted;
}

