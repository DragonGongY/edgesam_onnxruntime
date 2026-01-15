#include "sam_predictor_onnx.h"
#include <iostream>
#include <algorithm>

const std::vector<float> SamPredictorONNXCV2::pixel_mean = {123.675f, 116.28f, 103.53f};
const std::vector<float> SamPredictorONNXCV2::pixel_std = {58.395f, 57.12f, 57.375f};

SamPredictorONNXCV2::SamPredictorONNXCV2(const std::string& encoder_path, const std::string& decoder_path) 
    : memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    
    env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SamPredictor");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    
    // Check for CUDA availability
    auto available_providers = Ort::GetAvailableProviders();
    bool cuda_available = std::find(available_providers.begin(), available_providers.end(), "CUDAExecutionProvider") != available_providers.end();
    
    if (cuda_available) {
        OrtCUDAProviderOptions cuda_options;
        session_options.AppendExecutionProvider_CUDA(cuda_options);
    }
    
    encoder = std::make_unique<Ort::Session>(*env, encoder_path.c_str(), session_options);
    decoder = std::make_unique<Ort::Session>(*env, decoder_path.c_str(), session_options);
    
    reset();
}

void SamPredictorONNXCV2::reset() {
    features.release();
    orig_h = 0;
    orig_w = 0;
    scale = 0.0f;
}

std::vector<float> SamPredictorONNXCV2::preprocess_image(const cv::Mat& image_rgb) {
    orig_h = image_rgb.rows;
    orig_w = image_rgb.cols;
    
    scale = static_cast<float>(IMG_SIZE) / std::max(orig_h, orig_w);
    int new_h = static_cast<int>(std::round(orig_h * scale));
    int new_w = static_cast<int>(std::round(orig_w * scale));
    
    cv::Mat resized;
    cv::resize(image_rgb, resized, cv::Size(new_w, new_h));
    resized.convertTo(resized, CV_32FC3);
    
    cv::Mat padded = cv::Mat::zeros(IMG_SIZE, IMG_SIZE, CV_32FC3);
    resized.copyTo(padded(cv::Rect(0, 0, new_w, new_h)));
    
    // Normalize pixel values
    for (int y = 0; y < IMG_SIZE; ++y) {
        for (int x = 0; x < IMG_SIZE; ++x) {
            cv::Vec3f pixel = padded.at<cv::Vec3f>(y, x);
            padded.at<cv::Vec3f>(y, x)[0] = (pixel[0] - pixel_mean[0]) / pixel_std[0];
            padded.at<cv::Vec3f>(y, x)[1] = (pixel[1] - pixel_mean[1]) / pixel_std[1];
            padded.at<cv::Vec3f>(y, x)[2] = (pixel[2] - pixel_mean[2]) / pixel_std[2];
        }
    }
    
    // Convert to CHW format
    std::vector<cv::Mat> channels(3);
    cv::split(padded, channels);
    
    std::vector<float> input_data;
    input_data.reserve(3 * IMG_SIZE * IMG_SIZE);
    for (int c = 0; c < 3; ++c) {
        input_data.insert(input_data.end(), 
                         channels[c].begin<float>(), 
                         channels[c].end<float>());
    }
    
    return input_data;
}

void SamPredictorONNXCV2::set_image(const cv::Mat& image_bgr) {
    cv::Mat image_rgb;
    cv::cvtColor(image_bgr, image_rgb, cv::COLOR_BGR2RGB);
    
    std::vector<float> input_data = preprocess_image(image_rgb);
    
    // Create input tensor
    std::vector<int64_t> input_shape = {1, 3, IMG_SIZE, IMG_SIZE};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_data.size(), 
        input_shape.data(), input_shape.size()
    );
    
    // Run encoder
    std::vector<const char*> input_names = {"image"};
    std::vector<const char*> output_names = {"image_embeddings"};
    auto output_tensors = encoder->Run(
        Ort::RunOptions{nullptr}, input_names.data(), 
        &input_tensor, 1, output_names.data(), 1
    );
    
    // Extract features
    float* features_data = output_tensors[0].GetTensorMutableData<float>();
    std::vector<int64_t> features_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    
    int features_size = 1;
    for (int dim : features_shape) {
        features_size *= dim;
    }
    
    features = cv::Mat(features_size, 1, CV_32F, features_data).clone();
}

cv::Mat SamPredictorONNXCV2::_scale_coords(const cv::Mat& coords) {
    cv::Mat scaled_coords = coords.clone();
    scaled_coords.convertTo(scaled_coords, CV_32F);
    scaled_coords *= scale;
    return scaled_coords;
}

std::pair<std::vector<cv::Mat>, std::vector<float>> SamPredictorONNXCV2::predict(
    const cv::Mat& point_coords, 
    const std::vector<int>& point_labels
) {
    cv::Mat scaled_coords = _scale_coords(point_coords);
    
    // Prepare decoder inputs
    std::vector<int64_t> features_shape = {1, 256, 64, 64}; // Typical SAM encoder output shape
    std::vector<float> features_data(features.begin<float>(), features.end<float>());
    Ort::Value features_tensor = Ort::Value::CreateTensor<float>(
        memory_info, features_data.data(), features_data.size(),
        features_shape.data(), features_shape.size()
    );
    
    // Point coordinates tensor
    std::vector<int64_t> coords_shape = {1, static_cast<int64_t>(point_labels.size()), 2};
    std::vector<float> coords_data;
    coords_data.reserve(point_labels.size() * 2);
    for (int i = 0; i < point_labels.size(); ++i) {
        coords_data.push_back(scaled_coords.at<float>(0, i * 2));
        coords_data.push_back(scaled_coords.at<float>(0, i * 2 + 1));
    }
    Ort::Value coords_tensor = Ort::Value::CreateTensor<float>(
        memory_info, coords_data.data(), coords_data.size(),
        coords_shape.data(), coords_shape.size()
    );
    
    // Point labels tensor - convert int to float
    std::vector<float> labels_float(point_labels.begin(), point_labels.end());
    std::vector<int64_t> labels_shape = {1, static_cast<int64_t>(point_labels.size())};
    Ort::Value labels_tensor = Ort::Value::CreateTensor<float>(
        memory_info, labels_float.data(), labels_float.size(),
        labels_shape.data(), labels_shape.size()
    );
    
    // Run decoder
    std::vector<const char*> input_names = {"image_embeddings", "point_coords", "point_labels"};
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(std::move(features_tensor));
    input_tensors.push_back(std::move(coords_tensor));
    input_tensors.push_back(std::move(labels_tensor));
    
    std::vector<const char*> output_names = {"scores", "masks"};
    auto output_tensors = decoder->Run(
        Ort::RunOptions{nullptr}, input_names.data(), 
        input_tensors.data(), input_tensors.size(), output_names.data(), output_names.size()
    );
    
    // Process outputs
    float* scores_data = output_tensors[0].GetTensorMutableData<float>();
    float* masks_data = output_tensors[1].GetTensorMutableData<float>();
    
    std::vector<int64_t> scores_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    std::vector<int64_t> masks_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
    
    // Convert masks to cv::Mat format
    std::vector<cv::Mat> masks;
    int num_masks = masks_shape[1];
    int mask_height = masks_shape[2];
    int mask_width = masks_shape[3];
    
    for (int i = 0; i < num_masks; ++i) {
        cv::Mat mask = cv::Mat(mask_height, mask_width, CV_32F, 
                               masks_data + i * mask_height * mask_width).clone();
        masks.push_back(postprocess_masks(mask));
    }
    
    // Extract scores
    std::vector<float> scores;
    int num_scores = scores_shape[1];
    for (int i = 0; i < num_scores; ++i) {
        scores.push_back(scores_data[i]);
    }
    
    return {masks, scores};
}

std::pair<std::vector<cv::Mat>, std::vector<float>> SamPredictorONNXCV2::predict_with_box(
    const std::vector<int>& box
) {
    cv::Mat point_coords(1, 4, CV_32F);
    point_coords.at<float>(0, 0) = box[0];
    point_coords.at<float>(0, 1) = box[1];
    point_coords.at<float>(0, 2) = box[2];
    point_coords.at<float>(0, 3) = box[3];
    
    std::vector<int> point_labels = {2, 3}; // Box corner labels for SAM
    
    return predict(point_coords, point_labels);
}

cv::Mat SamPredictorONNXCV2::postprocess_masks(const cv::Mat& low_res_mask) {
    cv::Mat mask;
    cv::resize(low_res_mask, mask, cv::Size(IMG_SIZE, IMG_SIZE));
    
    // Crop to original scaled size
    int scaled_h = static_cast<int>(orig_h * scale);
    int scaled_w = static_cast<int>(orig_w * scale);
    mask = mask(cv::Rect(0, 0, scaled_w, scaled_h));
    
    // Resize to original size
    cv::resize(mask, mask, cv::Size(orig_w, orig_h));
    
    // Threshold
    cv::Mat binary_mask;
    cv::threshold(mask, binary_mask, 0.0, 255, cv::THRESH_BINARY);
    binary_mask.convertTo(binary_mask, CV_8U);
    
    return binary_mask;
}