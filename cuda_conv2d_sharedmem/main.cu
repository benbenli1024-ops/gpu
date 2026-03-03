#include <cuda_runtime.h>

#include <iostream>
#include <opencv2/opencv.hpp>

#define CUDA_CHECK(call)                                          \
  do {                                                            \
    cudaError __err = (call);                                     \
    if (__err != cudaSuccess) {                                   \
      std::cerr << __FILE__ << ":" << __LINE__                    \
                << " [CUDA] error: " << cudaGetErrorString(__err) \
                << std::endl;                                     \
      std::exit(-1);                                              \
    }                                                             \
  } while (0)

/**
 * 3x3 卷积 (存放在 constant memory)
 * 注意: constant memory 适合小而常用的常量数量(例如 3x3/5x5 kernel)
 */
// 普通 3x3 卷积核 (blur/sharpen/laplacian 等)
__constant__ float c_k3[9];
// Sobel X
__constant__ float c_sobelx[9];
// Sobel Y
__constant__ float c_sobely[9];
// 5x5 卷积
__constant__ float c_k5[25];

__device__ __forceinline__ int clamp_int(int x, int lo, int hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ unsigned char float_to_u8(float v) {
  v = v < 0.f ? 0.f : (v > 225.f ? 225.f : v);
  return static_cast<unsigned char>(v + 0.5f);
}

static void UploadK3(const float host_k[9]) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_k3, host_k, 9 * sizeof(float)));
}

static void UploadSobel(const float kx[9], const float ky[9]) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_sobelx, kx, 9 * sizeof(float)));
  CUDA_CHECK(cudaMemcpyToSymbol(c_sobely, ky, 9 * sizeof(float)));
}

static void UploadK5(const float host_k[25]) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_k5, host_k, 25 * sizeof(float)));
}

/**
 * 在 GPU 里，一个 block 不会处理整张图片，它只处理一小块区域，这一小块区域就叫
 * tile (瓦片) 核心点:
 * - 每个 block 处理一块 BLOCK x BLOCK 的输出像素
 * - 但为了做 3x3 巻积，需要读取周围一圈 halo (半径 R=1)
 * - 因此 shared memory tile 尺寸是 (BLOCK+2R) x (BLOCK +2R)
 */
template <int BLOCK>
__global__ void conv3x3_gray_shared(const unsigned char* __restrict__ in,
                                    unsigned char* __restrict__ out, int w,
                                    int h, bool do_abs, float scale) {
  // 3x3 半径
  constexpr int R = 1;
  // shared title 宽高
  constexpr int TILE = BLOCK + 2 * R;

  // shared memory: 存 tile(用 float 更方便做乘加: 也可用 uchar/half)
  __shared__ float smem[TILE][TILE];

  // 这里的 BLOCK 就等于 blockDim.x
  int ox = blockIdx.x * BLOCK + threadIdx.x;
  // 这里的 BLOCK 就等于 blockDim.y
  int oy = blockIdx.y * BLOCK + threadIdx.y;

  /**
   * 把 (BLOCK+2R) x (BLOCK+2R) 整块都搬进 shared memory
   * 但 block 里线程只有 BLOCK * BLOCK 个，所以循环步进方式搬运
   */
  for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
      /**
       * 往左偏 R 个元素
       * 往上偏 R 个元素
       */
      int ix = blockIdx.x * BLOCK + (tx - R);
      int iy = blockIdx.y * BLOCK + (ty - R);

      ix = clamp_int(ix, 0, w - 1);
      iy = clamp_int(iy, 0, h - 1);

      smem[ty][tx] = static_cast<float>(in[iy * w + ix]);
    }
  }

  /**
   * 等 block 内的所有线程都执行到这里后再一起往下走
   */
  __syncthreads();

  if (ox >= w || oy >= h) {
    return;
  }

  /**
   * 3x3 卷积:
   * 从 shared memory 读邻域
   * 当前输出像素在 tile 中的位置是 (threadIdx + R)
   */
  int sx = threadIdx.x + R;
  int sy = threadIdx.y + R;

  float acc = 0.f;
#pragma unroll
  for (int ky = -R; ky <= R; ky++) {
#pragma unroll
    for (int kx = -R; kx <= R; kx++) {
      float p = smem[sy + ky][sx + kx];
      float k = c_k3[(ky + R) * 3 + (kx + R)];
      acc += p * k;
    }
  }

  if (do_abs) {
    acc = fabsf(acc);
  }
  acc *= scale;

  out[oy * w + ox] = float_to_u8(acc);
}

template <int BLOCK>
__global__ void sobel3x3_gray_shared(const unsigned char* __restrict__ in,
                                     unsigned char* __restrict__ out, int w,
                                     int h, float scale) {
  constexpr int R = 1;
  constexpr int TILE = BLOCK + 2 * R;

  __shared__ float smem[TILE][TILE];
  for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
      int ix = blockIdx.x * BLOCK + (tx - R);
      int iy = blockIdx.y * BLOCK + (ty - R);
      ix = clamp_int(ix, 0, w - 1);
      iy = clamp_int(iy, 0, h - 1);
      smem[ty][tx] = static_cast<float>(in[iy * w + ix]);
    }
  }

  __syncthreads();

  int ox = blockIdx.x * BLOCK + threadIdx.x;
  int oy = blockIdx.y * BLOCK + threadIdx.y;
  if (ox >= w || oy >= h) {
    return;
  }

  int sx = threadIdx.x + R;
  int sy = threadIdx.y + R;

  float gx = 0.f;
  float gy = 0.f;

#pragma unroll
  for (int ky = -R; ky <= R; ky++) {
#pragma unroll
    for (int kx = -R; kx <= R; kx++) {
      float p = smem[sy + ky][sx + kx];
      float kxv = c_sobelx[(ky + R) * 3 + (kx + R)];
      float kyv = c_sobely[(ky + R) * 3 + (kx + R)];

      gx += p * kxv;
      gy += p * kyv;
    }
  }

  float mag = sqrtf(gx * gx + gy * gy);
  mag *= scale;

  out[oy * w + ox] = float_to_u8(mag);
}

template <int BLOCK>
__global__ void conv5x5_gray_shared(const unsigned char* __restrict__ in,
                                    unsigned char* __restrict__ out, int w,
                                    int h, bool do_abs, float scale) {
  constexpr int R = 2;
  constexpr int TILE = BLOCK + 2 * R;

  __shared__ float smem[TILE][TILE];
  for (int ty = threadIdx.y; ty < TILE; ty += BLOCK) {
    for (int tx = threadIdx.x; tx < TILE; tx += BLOCK) {
      int ix = blockIdx.x * BLOCK + (tx - R);
      int iy = blockIdx.y * BLOCK + (ty - R);
      ix = clamp_int(ix, 0, w - 1);
      iy = clamp_int(iy, 0, h - 1);
      smem[ty][tx] = static_cast<float>(in[iy * w + ix]);
    }
  }
  __syncthreads();

  int ox = blockIdx.x * BLOCK + threadIdx.x;
  int oy = blockIdx.y * BLOCK + threadIdx.y;
  if (ox >= w || oy >= h) {
    return;
  }

  int sx = threadIdx.x + R;
  int sy = threadIdx.y + R;

  float acc = 0.f;
#pragma unroll
  for (int ky = -R; ky <= R; ky++) {
#pragma unroll
    for (int kx = -R; kx <= R; kx++) {
      float p = smem[sy + ky][sx + kx];
      float k = c_k5[(ky + R) * 5 + (kx + R)];
      acc += p * k;
    }
  }

  if (do_abs) {
    acc = fabsf(acc);
  }
  acc *= scale;

  out[oy * w + ox] = float_to_u8(acc);
}

static cv::Mat RunOpOnGPU(const cv::Mat& gray_u8, const std::string& op) {
  if (gray_u8.empty() || gray_u8.type() != CV_8UC1) {
    throw std::runtime_error("RunOpOnGPU: input must be CV_8UC1 gray image.");
  }

  const int w = gray_u8.cols;
  const int h = gray_u8.rows;
  const size_t bytes = static_cast<size_t>(w) * h * sizeof(unsigned char);

  unsigned char* d_in = nullptr;
  unsigned char* d_out = nullptr;

  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, gray_u8.data, bytes, cudaMemcpyHostToDevice));

  constexpr int BLOCK = 16;
  dim3 block(BLOCK, BLOCK);
  dim3 grid((w + BLOCK - 1) / BLOCK, (h + BLOCK - 1) / BLOCK);

  if (op == "sharpen") {
    // 常见 shapren: 中心增强，周围抑制
    const float k3[9] = {0.f, -1.f, 0.f, -1.f, 5.f, -1.f, 0.f, -1.f, 0.f};
    UploadK3(k3);
    conv3x3_gray_shared<BLOCK><<<grid, block>>>(d_in, d_out, w, h, false, 1.f);
  } else if (op == "laplacian") {
    // Laplacian 常见的 4-neighbor 版本
    const float k3[9] = {0.f, 1.f, 0.f, 1.f, -4.f, 1.f, 0.f, 1.f, 0.f};
    UploadK3(k3);
    conv3x3_gray_shared<BLOCK><<<grid, block>>>(d_in, d_out, w, h, true, 4.f);
  } else if (op == "sobel") {
    const float kx[9] = {-1.f, 0.f, 1.f, -2.f, 0.f, 2.f, -1.f, 0.f, 1.f};
    const float ky[9] = {-1.f, -2.f, -1.f, 0.f, 0.f, 0.f, 1.f, 2.f, 1.f};
    UploadSobel(kx, ky);
    sobel3x3_gray_shared<BLOCK><<<grid, block>>>(d_in, d_out, w, h, 1.0f);
  } else if (op == "blur") {
    const float row[5] = {1.f, 4.f, 5.f, 4.f, 1.f};
    float k5[25];
    float sum = 0.f;
    for (int y = 0; y < 5; y++) {
      for (int x = 0; x < 5; x++) {
        k5[y * 5 + x] = row[y] * row[x];
        sum += k5[y * 5 + x];
      }
    }
    for (int i = 0; i < 25; i++) {
      k5[i] /= sum;
    }

    UploadK5(k5);
    conv5x5_gray_shared<BLOCK><<<grid, block>>>(d_in, d_out, w, h, false, 1.f);
  } else {
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    throw std::runtime_error("unknown op. use: blur/sharpen/sobel/laplacian");
  }

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cv::Mat out(h, w, CV_8UC1);
  CUDA_CHECK(cudaMemcpy(out.data, d_out, bytes, cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  return out;
}

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <image_path> <op>" << std::endl
              << " op: blur | sharpen | sobel | laplacian" << std::endl;
    return -1;
  }

  std::string img_path = argv[1];
  std::string op = argv[2];

  cv::Mat bgr = cv::imread(img_path, cv::IMREAD_COLOR);
  if (bgr.empty()) {
    std::cerr << "failed to read image: " << img_path << std::endl;
    return -1;
  }

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  try {
    cv::Mat out = RunOpOnGPU(gray, op);
    std::string out_path = "out_" + op + ".png";
    cv::imwrite(out_path, out);

    std::cout << "saved: " << out_path << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
