#include "noise.hpp"
#include "statistics.hpp"


static std::pair<double, double> boxMuller(double mean, double sigma, std::mt19937& gen) {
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
    double sigma = c * getStd(img);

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
            noisy_img.at<uint8_t>(i, j) = cv::saturate_cast<uint8_t>(noisy_img.at<uint8_t>(i, j) * distr(gen));
        }
    }
    return noisy_img;
}
