#include <cuda_runtime.h>

#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>

#define CUDA_CHECK(expr)                                                    \
  do {                                                                      \
    cudaError_t _err = (expr);                                              \
    if (_err != cudaSuccess) {                                              \
      std::cerr << __FILE__ << ":" << __LINE__ << " [CUDA_CHECK] " << #expr \
                << " failed" << std::endl;                                  \
      std::exit(-1);                                                        \
    }                                                                       \
  } while (0)

__global__ void bgr_to_rgb_norm_hwc_to_chw_kernel(
    const uchar3* __restrict__ input_bgr, float* __restrict__ output_chw,
    int width, int height, float mean0, float mean1, float mean2, float std0,
    float std1, float std2) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  int idx = y * width + x;

  uchar3 bgr = input_bgr[idx];

  // 范围 [0.0, 1.0]
  float b = static_cast<float>(bgr.x) * (1.0f / 255.0f);
  float g = static_cast<float>(bgr.y) * (1.0f / 255.0f);
  float r = static_cast<float>(bgr.z) * (1.0f / 255.0f);

  // bgr -> rgb
  float c0 = r;
  float c1 = g;
  float c2 = b;

  // normalize: (x - mean) / std
  c0 = (c0 - mean0) / std0;
  c1 = (c1 - mean1) / std1;
  c2 = (c1 - mean2) / std2;

  // hwc -> chw
  int area = width * height;
  // r[area], g[area], b[area]
  output_chw[0 * area + idx] = c0;
  output_chw[1 * area + idx] = c1;
  output_chw[2 * area + idx] = c2;
}

__global__ void bgr_to_gray_kernel(const uchar3* __restrict__ input_bgr,
                                   float* __restrict__ output_gray, int width,
                                   int height, int do_norm, float mean,
                                   float std) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  int idx = y * width + x;

  uchar3 bgr = input_bgr[idx];
  float b = static_cast<float>(bgr.x) * (1.0f / 255.0f);
  float g = static_cast<float>(bgr.y) * (1.0f / 255.0f);
  float r = static_cast<float>(bgr.z) * (1.0f / 255.0f);

  float gray = 0.299f * r + 0.587f * g + 0.114f * b;
  if (do_norm) {
    gray = (gray - mean) / std;
  }
  output_gray[idx] = gray;
}

/**
 * chw: [C][H][W]
 * - r[height][width] -> r[0, area-1]
 * - g[height][width] -> g[0, area-1]
 * - b[height][width] -> b[0, area-1]
 */
static void save_chw_channel_as_png(const std::vector<float>& chw, int width,
                                    int height, int channel,
                                    const std::string& filename) {
  int area = width * height;
  const float* ptr = chw.data() + channel * area;

  // 为了可视化，把值线性拉伸到 0~255（不是严格反归一化，仅用于查看）
  float vmin = ptr[0];
  float vmax = ptr[0];
  for (int i = 0; i < area; i++) {
    vmin = std::min(vmin, ptr[i]);
    vmax = std::max(vmax, ptr[i]);
  }
  float demon = (vmax - vmin);
  if (demon < 1e-12f) {
    demon = 1.0f;
  }

  cv::Mat out(height, width, CV_8UC1);
  for (int y = 0; y < height; y++) {
    unsigned char* row = out.ptr<unsigned char>(y);
    for (int x = 0; x < width; x++) {
      int idx = y * width + x;
      float v = (ptr[idx] - vmin) / demon;
      int iv = (int)std::lround(v * 255.0f);
      iv = std::max(0, std::min(255, iv));
      row[x] = (unsigned char)iv;
    }
  }

  cv::imwrite(filename, out);
}

static void save_gray_as_png(const std::vector<float>& gray, int width,
                             int height, const std::string& filename) {
  int area = width * height;
  float vmin = gray[0];
  float vmax = gray[0];
  for (int i = 1; i < area; i++) {
    vmin = std::min(vmin, gray[i]);
    vmax = std::max(vmax, gray[i]);
  }
  float denom = vmax - vmin;
  if (denom < 1e-12f) {
    denom = 1.0f;
  }

  cv::Mat out(height, width, CV_8UC1);
  for (int y = 0; y < height; y++) {
    unsigned char* row = out.ptr<unsigned char>(y);
    for (int x = 0; x < width; x++) {
      int idx = y * width + x;
      float v = (gray[idx] - vmin) / denom;
      int iv = (int)std::lround(v * 255.0f);
      iv = std::max(0, std::min(255, iv));
      row[x] = (unsigned char)iv;
    }
  }

  cv::imwrite(filename, out);
}

int main(int argc, char* argv[]) {
  std::string image_path = (argc >= 2) ? argv[1] : "image.jpg";

  cv::Mat img_bgr = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img_bgr.empty()) {
    std::cerr << "failed to read image: " << image_path << std::endl;
    return -1;
  }
  if (img_bgr.type() != CV_8UC3) {
    std::cerr << "expected CV_8UC3 image" << std::endl;
    return -1;
  }

  int width = img_bgr.cols;
  int height = img_bgr.rows;
  int area = width * height;
  std::cout << "image: " << image_path << " size=" << width << "x" << height
            << std::endl;

  // 你可以换成常见 ImageNet mean/std（按 RGB）
  // 例如 mean={0.485,0.456,0.406}, std={0.229,0.224,0.225}
  float mean_rgb[3] = {0.485f, 0.456f, 0.406f};
  float std_rgb[3] = {0.229f, 0.224f, 0.225f};

  bool gray_to_norm = false;
  float gray_mean = 0.5f;
  float gray_std = 0.25f;

  /**
   * Host 数据准备：把 cv::Mat 的 BGR 拷贝到连续的 uchar3 数组
   */
  std::vector<uchar3> h_bgr(area);
  for (int y = 0; y < height; y++) {
    // 取出图像第 y 行的首地址，并把它当作“每个像素是 3 字节”的数组来访问。
    const cv::Vec3b* row = img_bgr.ptr<cv::Vec3b>(y);
    for (int x = 0; x < width; x++) {
      int idx = y * width + x;
      cv::Vec3b bgr = row[x];
      h_bgr[idx] = make_uchar3(bgr[0], bgr[1], bgr[2]);
    }
  }

  /**
   * Device 内存分配
   */
  uchar3* d_bgr = nullptr;
  float* d_chw = nullptr;
  float* d_gray = nullptr;

  CUDA_CHECK(cudaMalloc(&d_bgr, area * sizeof(uchar3)));
  CUDA_CHECK(cudaMalloc(&d_chw, 3 * area * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gray, area * sizeof(float)));

  /**
   * H2D
   * Host to Device
   */
  CUDA_CHECK(cudaMemcpy(d_bgr, h_bgr.data(), area * sizeof(uchar3),
                        cudaMemcpyHostToDevice));

  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  bgr_to_rgb_norm_hwc_to_chw_kernel<<<grid, block>>>(
      d_bgr, d_chw, width, height, mean_rgb[0], mean_rgb[1], mean_rgb[2],
      std_rgb[0], std_rgb[1], std_rgb[2]);

  bgr_to_gray_kernel<<<grid, block>>>(
      d_bgr, d_gray, width, height, gray_to_norm ? 1 : 0, gray_mean, gray_std);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  /**
   * D2H
   * Deive to Host
   */
  std::vector<float> h_chw_gpu(3 * area);
  std::vector<float> h_gray_gpu(area);
  CUDA_CHECK(cudaMemcpy(h_chw_gpu.data(), d_chw, 3 * area * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_gray_gpu.data(), d_gray, area * sizeof(float),
                        cudaMemcpyDeviceToHost));

  /**
   * 保存可视化
   */
  save_chw_channel_as_png(h_chw_gpu, width, height, 0, "out_rgb_chw_c0.png");
  save_chw_channel_as_png(h_chw_gpu, width, height, 1, "out_rgb_chw_c1.png");
  save_chw_channel_as_png(h_chw_gpu, width, height, 2, "out_rgb_chw_c2.png");
  save_gray_as_png(h_gray_gpu, width, height, "out_gray.png");

  /**
   * 释放资源
   */
  CUDA_CHECK(cudaFree(d_bgr));
  CUDA_CHECK(cudaFree(d_chw));
  CUDA_CHECK(cudaFree(d_gray));

  std::cout << "ok" << std::endl;
  return 0;
}