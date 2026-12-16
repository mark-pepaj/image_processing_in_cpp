# oldest CMake vresion allowed
cmake_minimum_required(VERSION 3.16)

# project name and that it uses c++
project(methods CXX)

# use c++17 and fail if the compiler can't
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# find OpenCV on your system or stop with an error
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

# build a program called methods from main.cpp
add_executable(methods main.cpp)

# connect that program to OpenCV
target_link_libraries(methods ${OpenCV_LIBS})

#target_compile_options(methods PRIVATE -Wall -Wextra)



