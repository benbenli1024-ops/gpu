#include <cuda_runtime.h>

#include <opencv2/opencv.hpp>

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    cudaError_t __err = (call);                                        \
    if (__err != cudaSuccess) {                                        \
      std::cout << __FILE__ << ":" << __LINE__                         \
                << "[CUDA_CHECK] error: " << cudaGetErrorString(__err) \
                << std::endl;                                          \
    }                                                                  \
  } while (0)

struct CudaTimer {
  cudaEvent_t _start;
  cudaEvent_t _stop;

  CudaTimer() : _start(nullptr), _stop(nullptr) {
    cudaEventCreate(&_start);
    cudaEventCreate(&_stop);
  }

  ~CudaTimer() {
    if (_start) {
      cudaEventDestroy(_start);
    }

    if (_stop) {
      cudaEventDestroy(_stop);
    }
  }

  void tic(cudaStream_t stream = 0) { cudaEventRecord(_start, stream); }

  float toc(cudaStream_t stream = 0) {
    cudaEventRecord(_stop, stream);
    cudaEventSynchronize(_stop);
    float ms;
    cudaEventElapsedTime(&ms, _start, _stop);
    return ms;
  }
};

/**
 * naive 直方图(全局 atomicAdd)
 * 参数说明:
 * - in: 输入图像灰图 (uint8)
 * - N: 像素总和 (w*h)
 * - hist: 输出直方图(256 bins, uint32)
 */
__global__ void hist_naive_global_atomic(const unsigned char* __restrict__ in,
                                         int N,
                                         unsigned int* __restrict__ hist) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = idx; i < N; i += stride) {
    unsigned char v = in[i];
    // 全局原子累加: 执点冲突（尤其图像大量像素集中的某些固定灰度）
    atomicAdd(&hist[(int)v], 1u);
  }
}

__global__ void hist_block_private_shared(const unsigned char* __restrict__ in,
                                          int N,
                                          unsigned int* __restrict__ hist) {
  /**
   * block 内的线程分工，所以 stride = blockDim.x
   */
  __shared__ unsigned int shist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    shist[i] = 0u;
  }
  __syncthreads();

  /**
   * kernel 级别的 thread idx
   * kernel 级别的线程分工，所以 stride = kernel 内的线程总数
   */
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;

  for (int i = idx; i < N; i += stride) {
    unsigned char v = in[i];
    atomicAdd(&shist[(int)v], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    unsigned int c = shist[i];
    if (c) {
      atomicAdd(&hist[i], c);
    }
  }
}

/**
 * 并行前缀和， 例如:
 * hist = [3, 1, 0, 2, ...]
 * cdf[256]
 * cdf[0] = 3
 * cdf[1] = 3+1 = 4
 * cdf[2] = 3+1+0 = 4
 * cdf[3] = 3+1+0+2 = 6
 */
__global__ void cdf_scan_256(const unsigned int* __restrict__ hist,
                             unsigned int* __restrict__ cdf) {
  /**
   *  一共 256 个线程，每个线程复制一个点到 __shared_ 内存
   */
  __shared__ unsigned int temp[256];
  int t = threadIdx.x;
  temp[t] = hist[t];
  __syncthreads();

  /**
   * 每个线程计算 logN 次
   */
  for (int offset = 1; offset < 256; offset <<= 1) {
    unsigned int val = 0;
    if (t >= offset) {
      val = temp[t - offset];
    }
    __syncthreads();

    temp[t] += val;
    __syncthreads();
  }

  cdf[t] = temp[t];
}

__global__ void build_lut_from_cdf_256(const unsigned int* __restrict__ cdf,
                                       unsigned char* __restrict__ lut, int N) {
  __shared__ unsigned int cdf_min;
  int t = threadIdx.x;

  /**
   * 找 cdf_min: 第一个非零 cdf
   * 这里用一个简单方式: 线程 0 顺序找 (256 很小，开销可忽略)
   */
  if (t == 0) {
    unsigned int v = 0;
    for (int i = 0; i < 256; i++) {
      v = cdf[i];
      if (v != 0) {
        break;
      }
    }
    cdf_min = v;
  }
  __syncthreads();

  unsigned int c = cdf[t];

  // N - cdf_min 可能为0(例如全图同一灰度)
  unsigned int denom = (unsigned int)N - cdf_min;
  unsigned char out = 0;

  if (denom > 0) {
    // 注意: cdf[i] 可能 < cdf_min (对于前面的 0 bins), 此是 clamp 到 0
    int num = (int)c - (int)cdf_min;
    if (num < 0) {
      num = 0;
    }

    float x = (float)num / (float)denom;
    float y = x * 255.f;
    float yi = (int)(y + 0.5f);
    if (yi < 0) {
      yi = 0;
    }
    if (yi > 255) {
      yi = 255;
    }
    out = (unsigned char)yi;
  } else {
    // 极端: 图像所有像素都一样，均衡化没意义(输出全 0 或全原值都行)
    out = 0;
  }

  lut[t] = out;
}

__global__ void apply_lut_u8(const unsigned char* __restrict__ in,
                             unsigned char* __restrict__ out, int N,
                             const unsigned char* __restrict__ lut) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = idx; i < N; i += stride) {
    unsigned char v = in[i];
    out[i] = lut[(int)v];
  }
}

static cv::Mat HistEqGPU(const cv::Mat& gray_u8, const std::string& mode) {
  if (gray_u8.empty() || gray_u8.type() != CV_8UC1) {
    throw std::runtime_error("HistEqGPU: input must be CV_8UC1 gray image.");
  }

  const int w = gray_u8.cols;
  const int h = gray_u8.rows;
  const int N = w * h;

  const size_t bytes_img = (size_t)N * sizeof(unsigned char);
  const size_t bytes_hist = 256 * sizeof(unsigned int);
  const size_t bytes_cdf = 256 * sizeof(unsigned int);
  const size_t bytes_lut = 256 * sizeof(unsigned char);

  unsigned char* d_in = nullptr;
  unsigned char* d_out = nullptr;
  unsigned int* d_hist = nullptr;
  unsigned int* d_cdf = nullptr;
  unsigned char* d_lut = nullptr;

  CUDA_CHECK(cudaMalloc(&d_in, bytes_img));
  CUDA_CHECK(cudaMalloc(&d_out, bytes_img));
  CUDA_CHECK(cudaMalloc(&d_hist, bytes_hist));
  CUDA_CHECK(cudaMalloc(&d_cdf, bytes_cdf));
  CUDA_CHECK(cudaMalloc(&d_lut, bytes_lut));

  CUDA_CHECK(cudaMemcpy(d_in, gray_u8.data, bytes_img, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_hist, 0, bytes_hist));

  /**
   * 配置: 直方图 kernel 的 block/grid
   * 经验: 256 threads 常用; grid 取一定数量让 GPU 吃满
   */
  const int block = 256;
  int grid = (N + block - 1) / block;

  /**
   * 防止 grid 过大，一般给个上限
   * 这里粗暴给 4096 上限，够用且不至于 launch 太多 block
   */
  if (grid > 4096) {
    grid = 4096;
  }

  CudaTimer timer;

  // 1) Histogram
  timer.tic();
  if (mode == "naive") {
    hist_naive_global_atomic<<<grid, block>>>(d_in, N, d_hist);
  } else if (mode == "block") {
    hist_block_private_shared<<<grid, block>>>(d_in, N, d_hist);
  } else {
    throw std::runtime_error("mode must be 'naive' or 'block'");
  }

  CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
  float ms_hist = timer.toc();

  // 2) CDF scan (单 block 256 threads)
  timer.tic();
  cdf_scan_256<<<1, 256>>>(d_hist, d_cdf);
  CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
  float ms_scan = timer.toc();

  // 3) Build LUT (单 block 256 threads)
  timer.tic();
  build_lut_from_cdf_256<<<1, 256>>>(d_cdf, d_lut, N);
  CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
  float ms_lut = timer.toc();

  // 4）Apply LUT
  timer.tic();
  apply_lut_u8<<<grid, block>>>(d_in, d_out, N, d_lut);
  CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
  float ms_apply = timer.toc();

  cv::Mat out(h, w, CV_8UC1);
  CUDA_CHECK(cudaMemcpy(out.data, d_out, bytes_img, cudaMemcpyDeviceToHost));

  std::cout << "[GPU] mode=" << mode << " hist=" << ms_hist << " ms"
            << " scan=" << ms_scan << " ms"
            << " lut=" << ms_lut << " ms"
            << " apply=" << ms_apply << " ms"
            << " total=" << (ms_hist + ms_scan + ms_lut + ms_apply) << " ms"
            << std::endl;

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_hist));
  CUDA_CHECK(cudaFree(d_cdf));
  CUDA_CHECK(cudaFree(d_lut));
  return out;
}

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <image_path> <mode>" << std::endl
              << " mode: naive | block" << std::endl;
    return -1;
  }

  std::string img_path = argv[1];
  std::string mode = argv[2];

  cv::Mat bgr = cv::imread(img_path, cv::IMREAD_COLOR);
  if (bgr.empty()) {
    std::cerr << "Failed to read image: " << img_path << std::endl;
    return -1;
  }

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  cv::imwrite("out_gray.png", gray);

  try {
    cv::Mat eq = HistEqGPU(gray, mode);
    std::string out_path = "out_eq" + mode + ".png";
    cv::imwrite(out_path, eq);
    std::cout << "Saved: " << out_path << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}