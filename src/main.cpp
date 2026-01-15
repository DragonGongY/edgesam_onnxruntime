#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include "sam_predictor_onnx.h"

// Global variables for UI state
enum class Mode {
    POINT,
    BOX
};

Mode current_mode = Mode::POINT;
std::vector<cv::Point> points;
std::vector<int> labels;
cv::Rect current_box;
cv::Mat current_mask;
cv::Mat original_image;
SamPredictorONNXCV2* predictor_ptr = nullptr;

// Function declarations
cv::Mat draw_mask(const cv::Mat& image, const cv::Mat& mask);
cv::Mat draw_prompts(const cv::Mat& image);
void mouse_callback(int event, int x, int y, int flags, void* userdata);
void run_prediction();
void clear_prompts();

// Draw mask overlay
 cv::Mat draw_mask(const cv::Mat& image, const cv::Mat& mask) {
    if (mask.empty()) {
        return image.clone();
    }
    
    cv::Mat result = image.clone();
    cv::Mat colored_mask;
    cv::cvtColor(mask, colored_mask, cv::COLOR_GRAY2BGR);
    colored_mask.setTo(cv::Scalar(0, 255, 0), mask > 0);
    
    cv::addWeighted(result, 0.5, colored_mask, 0.5, 0, result);
    return result;
}

// Draw prompts (points or box)
cv::Mat draw_prompts(const cv::Mat& image) {
    cv::Mat result = image.clone();
    
    if (current_mode == Mode::POINT) {
        for (size_t i = 0; i < points.size(); ++i) {
            cv::Scalar color = (labels[i] == 1) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            cv::circle(result, points[i], 5, color, -1);
        }
    } else if (current_mode == Mode::BOX && current_box.width > 0 && current_box.height > 0) {
        cv::rectangle(result, current_box, cv::Scalar(255, 0, 0), 2);
    }
    
    return result;
}

// Mouse callback for point mode
void mouse_callback(int event, int x, int y, int flags, void* userdata) {
    if (current_mode != Mode::POINT) {
        return;
    }
    
    if (event == cv::EVENT_LBUTTONDOWN) {
        points.push_back(cv::Point(x, y));
        labels.push_back(1); // Positive point
        run_prediction();
    } else if (event == cv::EVENT_RBUTTONDOWN) {
        points.push_back(cv::Point(x, y));
        labels.push_back(0); // Negative point
        run_prediction();
    }
}

// Run prediction based on current mode
void run_prediction() {
    if (!predictor_ptr) return;
    
    try {
        if (current_mode == Mode::POINT) {
            if (points.empty()) {
                current_mask.release();
                return;
            }
            
            // Convert points to cv::Mat format
            cv::Mat point_coords(1, points.size() * 2, CV_32F);
            for (size_t i = 0; i < points.size(); ++i) {
                point_coords.at<float>(0, i * 2) = points[i].x;
                point_coords.at<float>(0, i * 2 + 1) = points[i].y;
            }
            
            auto [masks, scores] = predictor_ptr->predict(point_coords, labels);
            if (!masks.empty()) {
                current_mask = masks[0]; // Use the first mask
            }
            
        } else if (current_mode == Mode::BOX) {
            if (current_box.width == 0 || current_box.height == 0) {
                current_mask.release();
                return;
            }
            
            std::vector<int> box = {
                current_box.x, 
                current_box.y, 
                current_box.x + current_box.width, 
                current_box.y + current_box.height
            };
            
            auto [masks, scores] = predictor_ptr->predict_with_box(box);
            if (!masks.empty()) {
                current_mask = masks[0]; // Use the first mask
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Prediction error: " << e.what() << std::endl;
        current_mask.release();
    }
}

// Clear all prompts
void clear_prompts() {
    points.clear();
    labels.clear();
    current_box = cv::Rect();
    current_mask.release();
}

int main(int argc, char** argv) {
    const std::string ENCODER = "/mnt/e/projs/edgesam_onnx/weights/edge_sam_3x_encoder.onnx";
    const std::string DECODER = "/mnt/e/projs/edgesam_onnx/weights/edge_sam_3x_decoder.onnx";
    const std::string IMAGE_PATH = "/mnt/e/projs/edgesam_onnx/1.jpeg";
    
    try {
        // Initialize predictor
        SamPredictorONNXCV2 predictor(ENCODER, DECODER);
        predictor_ptr = &predictor;
        
        // Load image
        original_image = cv::imread(IMAGE_PATH);
        if (original_image.empty()) {
            std::cerr << "Failed to load image: " << IMAGE_PATH << std::endl;
            return -1;
        }
        
        // Set image for predictor
        predictor.set_image(original_image);
        
        // Create window and set mouse callback
        cv::namedWindow("EdgeSAM", cv::WINDOW_NORMAL);
        cv::setMouseCallback("EdgeSAM", mouse_callback);
        
        // Print controls
        std::cout << "Controls:" << std::endl;
        std::cout << "  p : point mode" << std::endl;
        std::cout << "  b : box mode" << std::endl;
        std::cout << "  left click  : positive point" << std::endl;
        std::cout << "  right click : negative point" << std::endl;
        std::cout << "  c : clear" << std::endl;
        std::cout << "  q : quit" << std::endl;
        
        // Main loop
        while (true) {
            cv::Mat visualization = original_image.clone();
            visualization = draw_prompts(visualization);
            visualization = draw_mask(visualization, current_mask);
            
            cv::imshow("EdgeSAM", visualization);
            
            int key = cv::waitKey(10) & 0xFF;
            
            if (key == 'p') {
                current_mode = Mode::POINT;
                current_box = cv::Rect();
                current_mask.release();
                std::cout << "→ Point mode" << std::endl;
                
            } else if (key == 'b') {
                current_mode = Mode::BOX;
                clear_prompts();
                std::cout << "→ Box mode" << std::endl;
                
                // Select ROI
                cv::Rect roi = cv::selectROI(
                    "EdgeSAM",
                    original_image,
                    false,  // fromCenter
                    false    // showCrosshair
                );
                
                if (roi.width > 0 && roi.height > 0) {
                    current_box = roi;
                    run_prediction();
                }
                
            } else if (key == 'c') {
                clear_prompts();
                std::cout << "→ Clear prompts" << std::endl;
                
            } else if (key == 'q') {
                break;
            }
        }
        
        cv::destroyAllWindows();
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    
    return 0;
}