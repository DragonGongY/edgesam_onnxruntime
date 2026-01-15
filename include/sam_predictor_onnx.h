#pragma once

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <memory>
#include <stdexcept>

class SamPredictorONNXCV2 {
private:
    static constexpr int IMG_SIZE = 1024;
    static const std::vector<float> pixel_mean;
    static const std::vector<float> pixel_std;

    std::unique_ptr<Ort::Session> encoder;
    std::unique_ptr<Ort::Session> decoder;
    std::unique_ptr<Ort::Env> env;
    Ort::MemoryInfo memory_info;

    cv::Mat features;
    int orig_h = 0;
    int orig_w = 0;
    float scale = 0.0f;

    std::vector<float> preprocess_image(const cv::Mat& image_rgb);
    cv::Mat postprocess_masks(const cv::Mat& low_res_mask);
    cv::Mat _scale_coords(const cv::Mat& coords);

public:
    SamPredictorONNXCV2(const std::string& encoder_path, const std::string& decoder_path);
    ~SamPredictorONNXCV2() = default;

    void reset();
    void set_image(const cv::Mat& image_bgr);
    
    std::pair<std::vector<cv::Mat>, std::vector<float>> predict(
        const cv::Mat& point_coords, 
        const std::vector<int>& point_labels
    );
    
    std::pair<std::vector<cv::Mat>, std::vector<float>> predict_with_box(
        const std::vector<int>& box
    );
};