cmake_minimum_required(VERSION 3.16)
project(EdgeSAM_CPP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(OpenCV REQUIRED)
set(ONNXRUNTIME_ROOT "/mnt/e/projs/cpp_projs/3rdparty/onnxruntime-linux-x64-1.23.2/")

# Include directories
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_ROOT}/include
    include
    )

# Source files
set(SOURCES
    src/sam_predictor_onnx.cpp
    src/main.cpp
)

# Header files
set(HEADERS
    include/sam_predictor_onnx.h
)

# Create executable
add_executable(sam_predictor_demo ${SOURCES} ${HEADERS})

# Link libraries
target_link_libraries(sam_predictor_demo 
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so
)

# Print configuration
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")