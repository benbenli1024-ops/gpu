cmake_minimum_required(VERSION 3.18)
project(cuda_hist_eq LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(cuda_hist_eq main.cu)
target_include_directories(cuda_hist_eq PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cuda_hist_eq PRIVATE ${OpenCV_LIBS})

set_target_properties(cuda_hist_eq PROPERTIES CUDA_SEPARABLE_COMPLIATION ON)
target_compile_options(cuda_hist_eq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)