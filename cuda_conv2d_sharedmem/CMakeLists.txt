cmake_minimum_required(VERSION 3.18)
project(cuda_conv2d_sharedmem LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(cuda_conv2d_sharedmem main.cu)

target_include_directories(cuda_conv2d_sharedmem PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cuda_conv2d_sharedmem PRIVATE ${OpenCV_LIBS})

# 让 nvcc 更像“正常工程”一点
set_target_properties(cuda_conv2d_sharedmem PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

# 可选：开启一些常用 flag（不喜欢可以删）
target_compile_options(cuda_conv2d_sharedmem PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)