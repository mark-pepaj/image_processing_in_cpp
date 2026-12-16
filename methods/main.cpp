#include <iostream>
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
//cv::Mat meanFilter(const cv::Mat&, const int);
cv::Mat laplace1(const cv::Mat&, std::string);
cv::Mat laplace2(const cv::Mat&, std::string);
cv::Mat sobel(const cv::Mat&, std::string);
cv::Mat prewitt(const cv::Mat&, std::string);
cv::Mat invertColors(const cv::Mat&);


cv::Mat gaussianNoise(int, int, double, double, std::mt19937&);
cv::Mat gaussianNoise(const cv::Mat&, double, std::mt19937&);

cv::Mat saltAndPepperNoise(const cv::Mat&, double, std::mt19937&);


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

    //cv::Mat noisy_img = saltAndPepperNoise(img, 0.01, gen);
    //cv::imwrite("results/cameraman_s&p001.png", noisy_img);
    
    //cv::Mat noisy_img = gaussianNoise(img.rows, img.cols, getStd(img), 0.2, gen);
    //cv::Mat noisy_img = gaussianNoise(img, 0.2, gen);
    //cv::imwrite("results/cameraman_g02.png", noisy_img);

    //double mean = getMean(img);
    //double var  = getVariance(img, mean);
    //double std  = getStd(img, var);
    //double snr  = getSNR(img, mean, var);
 
    //std::cout << mean << "\n"
    //          << var  << "\n"
    //          << std  << "\n"
    //          << snr  << "\n";
    
    //cv::Mat filtered1 = laplace1(img, "upward");
    //cv::Mat filtered2 = laplace1(img, "downward");
    //cv::Mat filtered3 = sobel(img, "horizontal");
    //cv::Mat filtered4 = sobel(img, "vertical");
    //cv::Mat filtered5 = prewitt(img, "horizontal");
    //cv::Mat filtered6 = prewitt(img, "vertical");

    //cv::imwrite("results/cameraman_laplace_u.png", filtered1);
    //cv::imwrite("results/cameraman_laplace_d.png", filtered2);
    //cv::imwrite("results/cameraman_sobel_h.png",   filtered3);
    //cv::imwrite("results/cameraman_sobel_v.png",   filtered4);
    //cv::imwrite("results/cameraman_prewitt_h.png", filtered5);
    //cv::imwrite("results/cameraman_prewitt_v.png", filtered6);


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


cv::Mat linearConvolutionWithWindow(const cv::Mat& img, const cv::Mat& kernel) {
    int rj = kernel.rows / 2;
    int ri = kernel.cols / 2;
    cv::Mat padded;
    cv::copyMakeBorder(img, padded, rj, rj, ri, ri, cv::BORDER_REFLECT_101);

    cv::Mat result(img.size(), CV_8UC1); 

    for (int j = 0; j < img.rows; j++) {
        for (int i = 0; i < img.cols; i++) {
            float sum = 0;
            for (int kj = 0; kj < kernel.rows; kj++) {
                for (int ki = 0; ki < kernel.cols; ki++) {
                    uint8_t pixel = padded.at<uint8_t>(j + kj, i + ki);
                    sum += pixel * kernel.at<float>(kernel.rows - 1 - kj, kernel.cols - 1 - ki);
                }
            }
            result.at<uint8_t>(j, i) = cv::saturate_cast<uint8_t>(sum);
        }
    }
    return result;
}


cv::Mat laplace1(const cv::Mat& img, std::string direction) {
    cv::Mat kernel;
    if (direction == "upward") {
        kernel = cv::Mat_<float>({3, 3}, {0, -1,  0, -1,  4, -1, 0, -1, 0});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {0,  1, 0, 1, -4, 1, 0,  1, 0});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat laplace2(const cv::Mat& img, std::string direction) {
    cv::Mat kernel;
    if (direction == "upward") {
        kernel = cv::Mat_<float>({3, 3}, {-1, -1, -1, -1, 8, -1, -1, -1, -1});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {1, 1, 1, 1, -8, 1, 1, 1, 1});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat sobel(const cv::Mat& img, std::string direction) {
    cv::Mat kernel;
    if (direction == "horizontal") {
        kernel = cv::Mat_<float>({3, 3}, {-1, -2, -1, 0, 0, 0, 1, 2, 1});
    } else {
        kernel = cv::Mat_<float>({3, 3}, {-1, 0, 1, -2, 0, 2, -1, 0, 1});
    }
    return linearConvolutionWithWindow(img, kernel);
}


cv::Mat prewitt(const cv::Mat& img, std::string direction) {
    cv::Mat kernel;
    if (direction == "horizontal") {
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

cv::Mat saltAndPepperNoise(const cv::Mat& img, double p, std::mt19937& gen) {

    std::bernoulli_distribution pixel_value(0.5);
    std::uniform_int_distribution<int> pixel_values(0, 2);
    std::uniform_int_distribution<int> x_coordinates(0, img.rows - 1);
    std::uniform_int_distribution<int> y_coordinates(0, img.cols - 1);

    bool pixel;
    int x; 
    int y; 
    int affected_pixels = p * img.total();
    
    cv::Mat noisy_img = img.clone();
    for (int k = 0; k < affected_pixels; k++) {
        pixel = pixel_value(gen);
        x     = x_coordinates(gen);
        y     = y_coordinates(gen);

        noisy_img.at<uint8_t>(x, y) = (pixel == true) ? 255 : 0;
    }
    return noisy_img;
}







//cv::Mat bipolarNoise(const cv::Mat& img, double p, std::mt19937& gen);
//cv::Mat randomNoise(const cv::Mat& img, double p, std::mt19937& gen);
