#include <iostream>
#include <vector>
#include <algorithm>
#include <string>
#include <cstdint>
#include <cmath>
#include <limits>
#include <utility>
#include <random>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>


double getMean(const cv::Mat&);

double getVariance(const cv::Mat&, double);
double getVariance(const cv::Mat&);

double getStd(const cv::Mat&, double);
double getStd(const cv::Mat&);

double getSNR(const cv::Mat&, double, double);
double getSNR(const cv::Mat&);

double getMSE(const cv::Mat&,  const cv::Mat&);

double getRMSE(const cv::Mat&, const cv::Mat&, double);
double getRMSE(const cv::Mat&, const cv::Mat&);

double getPSNR(const cv::Mat&, const cv::Mat&, double);
double getPSNR(const cv::Mat&, const cv::Mat&);


cv::Mat linearConvolutionWithWindow(const cv::Mat&, const cv::Mat&);
cv::Mat linearConvolutionWithWindow(const cv::Mat&, const cv::Mat&, int);

cv::Mat meanFilter(const cv::Mat&, int);
cv::Mat meanFilter(const cv::Mat&, int, int);

cv::Mat medianFilter(const cv::Mat&, int);
cv::Mat medianFilter(const cv::Mat&, int, int);

cv::Mat rankOrderER(const cv::Mat&, int, int);
cv::Mat rankOrderER(const cv::Mat&, int, int, int);

cv::Mat drid(const cv::Mat&, int, int, int, int);
cv::Mat drid(const cv::Mat&, int, int, int, int, int);


cv::Mat laplace1(const cv::Mat&, bool);
cv::Mat laplace2(const cv::Mat&, bool);
cv::Mat sobel(const cv::Mat&, bool);
cv::Mat prewitt(const cv::Mat&, bool);
cv::Mat invertColors(const cv::Mat&);


cv::Mat gaussianNoise(int, int, double, double, std::mt19937&);
cv::Mat gaussianNoise(const cv::Mat&, double, std::mt19937&);

cv::Mat saltAndPepperImpulseNoise(const cv::Mat&, double, std::mt19937&);
cv::Mat bipolarImpulseNoise(const cv::Mat&, double, int, int, std::mt19937&);
cv::Mat randomImpulseNoise(const cv::Mat&, double, int, int, std::mt19937&);
cv::Mat speckleNoise(const cv::Mat&, double, std::mt19937&);


int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    
    std::string img_file = "DATA/cameraman.tif";
    cv::Mat img = cv::imread(img_file, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "Could not load image\n";
        return 1;
    }

    std::mt19937 gen(42);
    //std::mt19937 gen(std::random_device{}());

    double p = 0.01;
    int window_size = 3;
    int r = 2;
    int s = 10;
    int er = 4;
    int iters = 2;

    cv::Mat noisy_img        = saltAndPepperImpulseNoise(img, p, gen);
    cv::Mat medianFilter_img = medianFilter(noisy_img, window_size);
    cv::Mat rankOrderER_img  = rankOrderER(noisy_img, window_size, er);
    cv::Mat drid_img         = drid(noisy_img, r, s, window_size, er, iters);

    cv::imwrite("results/salt_and_pepper.png", noisy_img);
    cv::imwrite("results/medianFilter_img.png", medianFilter_img);
    cv::imwrite("results/rankOrderER_img.png", rankOrderER_img);
    cv::imwrite("results/drid_img.png", drid_img);

    std::cout << "Results from median filtering:\n"
              << "Noisy:         " << getPSNR(img, noisy_img)        << " dB\n"
              << "Median Filter: " << getPSNR(img, medianFilter_img) << " dB\n"
              << "Rank Order ER: " << getPSNR(img, rankOrderER_img)  << " dB\n"
              << "DRID:          " << getPSNR(img, drid_img)         << " dB\n";
  

    return 0;
}


double getMean(const cv::Mat& img) {
    double sum = 0;
    for (int j = 0; j < img.rows; j++) {
        for (int i = 0; i < img.cols; i++) {
            sum += img.at<uint8_t>(j, i);
        }
    }
    return sum / img.total();
}
    

double getVariance(const cv::Mat& img, double mean) {
    double variance = 0;
    for (int j = 0; j < img.rows; j++) {
        for (int i = 0; i < img.cols; i++) {
            variance += std::pow(img.at<uint8_t>(j, i) - mean, 2);
        }
    }
    return variance / img.total();
}

double getVariance(const cv::Mat& img) {
    return getVariance(img, getMean(img));
}

double getStd(const cv::Mat& img, double variance) {
    return std::sqrt(variance);
}

double getStd(const cv::Mat& img) {
    return getStd(img, getVariance(img));
}

double getSNR(const cv::Mat& img, double mean, double std) {
    return mean / std;
}
double getSNR(const cv::Mat& img) {
    return getSNR(img, getMean(img), getStd(img));
}

double getMSE(const cv::Mat& img1, const cv::Mat& img2) {
    double mse = 0;
    for (int j = 0; j < img1.rows; j++) {
        for (int i = 0; i < img1.cols; i++) {
            mse += std::pow(img1.at<uint8_t>(j, i) - img2.at<uint8_t>(j, i), 2);
        }
    }
    return mse / img1.total();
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

//double getBSNR(const cv::Mat& img1, const cv::Mat& img2) {
//
//}


cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel) {
    int rj = kernel.rows / 2;
    int ri = kernel.cols / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, rj, rj, ri, ri, cv::BORDER_REFLECT_101);

    cv::Mat filtered_img(img.size(), CV_8UC1); 

    for (int j = 0; j < img.rows; j++) {
        for (int i = 0; i < img.cols; i++) {
            float sum = 0;
            for (int kj = 0; kj < kernel.rows; kj++) {
                for (int ki = 0; ki < kernel.cols; ki++) {
                    uint8_t pixel = padded.at<uint8_t>(j + kj, i + ki);
                    sum += pixel * kernel.at<float>(kernel.rows - 1 - kj, kernel.cols - 1 - ki);
                }
            }
            filtered_img.at<uint8_t>(j, i) = cv::saturate_cast<uint8_t>(sum);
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


std::pair<double, double> boxMuller(double mean, double sigma, std::mt19937& gen) {
    std::uniform_real_distribution<double> distr(0.0, 1.0);

    double u1 = 1.0 - distr(gen);
    double u2 = distr(gen);

    double radius = std::sqrt(-2.0 * std::log(u1));
    double angle  = 2.0 * M_PI * u2;

    return {mean + sigma * radius * std::cos(angle),
            mean + sigma * radius * std::sin(angle)};
}


cv::Mat gaussianNoise(int height, int width, double std, double c, std::mt19937& gen) {
    double sigma = c * std;
    cv::Mat noise(height, width, CV_32FC1); 
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j += 2) {
            auto [n1, n2] = boxMuller(0.0, sigma, gen);

            noise.at<float>(i, j) = static_cast<float>(n1);
            if (j + 1 < width) {
                noise.at<float>(i, j + 1) = static_cast<float>(n2);
            }
        }
    }
    return noise;
}


cv::Mat gaussianNoise(const cv::Mat& img, double c, std::mt19937& gen) {
    double mean = getMean(img);
    double sigma = c * getStd(img, getVariance(img, mean));

    cv::Mat noisy_img(img.size(), CV_8UC1); 
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j += 2) {
            auto [n1, n2] = boxMuller(0.0, sigma, gen);

            noisy_img.at<uint8_t>(i, j) = cv::saturate_cast<uint8_t>(img.at<uint8_t>(i, j) + n1);
            if (j + 1 < img.cols) {
                noisy_img.at<uint8_t>(i, j + 1) = cv::saturate_cast<uint8_t>(img.at<uint8_t>(i, j + 1) + n2);
            }
        }
    }
    return noisy_img;
}


cv::Mat saltAndPepperImpulseNoise(const cv::Mat& img, double p, std::mt19937& gen) {
    return bipolarImpulseNoise(img, p, 0, 255, gen);
}


cv::Mat bipolarImpulseNoise(const cv::Mat& img, double p, int n1, int n2, std::mt19937& gen) {
    std::bernoulli_distribution pixel_value(0.5);
    std::uniform_int_distribution<int> x_coordinates(0, img.rows - 1);
    std::uniform_int_distribution<int> y_coordinates(0, img.cols - 1);

    int x; 
    int y; 
    int affected_pixels = p * img.total();
    
    cv::Mat noisy_img = img.clone();
    for (int k = 0; k < affected_pixels; k++) {
        x     = x_coordinates(gen);
        y     = y_coordinates(gen);

        noisy_img.at<uint8_t>(x, y) = pixel_value(gen) ? n1 : n2;
    }
    return noisy_img;
}


cv::Mat randomImpulseNoise(const cv::Mat& img, double p, int n_min, int n_max, std::mt19937& gen) {
    std::uniform_int_distribution<int> pixel_values(n_min, n_max);
    std::uniform_int_distribution<int> x_coordinates(0, img.rows - 1);
    std::uniform_int_distribution<int> y_coordinates(0, img.cols - 1);

    int pixel;
    int x; 
    int y; 
    int affected_pixels = p * img.total();
    
    cv::Mat noisy_img = img.clone();
    for (int k = 0; k < affected_pixels; k++) {
        pixel = pixel_values(gen);
        x     = x_coordinates(gen);
        y     = y_coordinates(gen);

        noisy_img.at<uint8_t>(x, y) = pixel;
    }
    return noisy_img;
}


cv::Mat speckleNoise(const cv::Mat& img, double c, std::mt19937& gen) {
    double half_width = c * std::sqrt(3);
    std::uniform_real_distribution<float> distr(1 - half_width, 1 + half_width);
    
    cv::Mat noisy_img = img.clone();

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            noisy_img.at<uint8_t>(i, j) = noisy_img.at<uint8_t>(i, j) * distr(gen);
        }
    }
    return noisy_img;
}
