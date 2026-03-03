cmake_minimum_required(VERSION 3.18)

project(cuda_preprocess LANGUAGES CXX CUDA)

# ======================================================
# 基础配置
# ======================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 生成 compile_commands.json（方便 VSCode / clangd）
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ======================================================
# 查找 OpenCV
# ======================================================

find_package(OpenCV REQUIRED)

# ======================================================
# 指定 GPU 架构（非常重要）
# 你可以根据自己显卡改，比如：
# 75=2080
# 86=30系
# 89=4090
# ======================================================

# 自动选择（推荐）
set(CMAKE_CUDA_ARCHITECTURES  native)

# 或者手动指定：
# set(CMAKE_CUDA_ARCHITECTURES 86)

# ======================================================
# 添加可执行文件
# ======================================================

add_executable(preprocess preprocess.cu)

# 打开 separable compilation（一般推荐）
set_target_properties(preprocess PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# ======================================================
# 优化选项
# ======================================================

target_compile_options(preprocess PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# ======================================================
# 链接库
# ======================================================

target_link_libraries(preprocess PRIVATE
    ${OpenCV_LIBS}
)

# ======================================================
# 输出信息
# ======================================================

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")