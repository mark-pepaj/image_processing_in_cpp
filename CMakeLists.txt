cmake_minimum_required(VERSION 3.16)
project(image_processing_in_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(image_processing_in_cpp
    src/main.cpp
    src/statistics.cpp
    src/filters.cpp
    src/noise.cpp
)

target_link_libraries(image_processing_in_cpp ${OpenCV_LIBS})
#target_compile_options(image_processing_in_cpp PRIVATE -Wall -Wextra -Wfloat-conversion)
