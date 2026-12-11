// gemm_step.cuh（§70）：真 cuBLAS GEMM 口径的"一层权重读 + 计算"
//
// 为什么需要它：
//   旧口径把一个 decode step 拆成两个**串行** kernel —— `wla_attn_kernel`（FMA 假算）
//   + `wla_tick_cost_kernel`（独立读 layer_cost_bytes × L 遍）。真实 decode 的权重
//   HBM 读发生在 GEMM 内部、与 MAC 重叠 ⇒ t = max(t_compute, t_bw)（roofline）；
//   旧口径是 t = t_compute + t_bw ⇒ **结构性偏差**（把可重叠的两段加了起来）。
//
// 本组件把两者合成一次真 GEMM：
//     Y[N×batch] = W[N×K] × X[K×batch]        （列主序，fp16 输入 / fp32 累加）
//   · 权重字节 = N×K×2 = layer_bytes（与 batch 无关）⇒ memory-bound decode 的本质
//   · 算力 ∝ batch ⇒ 大 batch 自然会翻到 compute-bound（roofline）
//   · W 直接复用引擎已有的 layer-cost buffer（只读，内容无关：HBM 顺序读的代价
//     只取决于字节数与访问模式）
//
// 口径纪律：
//   · 默认 off ⇒ 历史行为逐位不变；
//   · `--slow-gpu M` 在本口径下 = "每层多发 M 次"（量化到整数），即"整卡都慢 M 倍"
//     （更接近混 SKU / MIG 分数卡），而**不再是**"只多读 M 遍权重"；
//   · 调用方须先 cudaSetDevice(dev) 再 init（缓冲是设备私有的）。
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <algorithm>

#include "common/cuda_check.cuh"

// cuBLAS 调用检查（本头自带，避免依赖包含顺序：cuda_check.cuh 是 pragma once，
// 若它先被别的头引入，条件宏就不会再展开）
#define CUBLAS_CHECK(call)                                                    \
  do {                                                                        \
    cublasStatus_t st__ = (call);                                             \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
      std::fprintf(stderr, "[CUBLAS ERROR] %s:%d  %s -> status %d\n", __FILE__, \
                   __LINE__, #call, (int)st__);                               \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

namespace ferry {

struct GemmStep {
  bool on = false;
  int k = 4096;        // 每层 K（Llama-3.1-8B hidden = 4096）
  int n = 0;           // 每层 N = layer_bytes / (K × 2B)
  int max_batch = 1;   // X/Y 缓冲支持的最大 batch
  size_t wbytes = 0;   // 一层权重字节数
  cublasHandle_t h = nullptr;
  const void* w = nullptr;  // 权重矩阵（借用引擎的 layer-cost buffer）
  void* x = nullptr;
  void* y = nullptr;

  // 返回 true = 可用。失败（layer_bytes 太小等）时自动置 on=false 并打一行原因，
  // 调用方应回退到旧口径（而不是崩掉）。
  bool init(int dev, size_t layer_bytes, int kk, int max_b, const void* wbuf,
            const char* tag) {
    on = false;
    if (layer_bytes == 0 || wbuf == nullptr) {
      std::fprintf(stderr, "[gemm:%s] 无 layer-cost buffer，回退旧口径\n", tag);
      return false;
    }
    k = kk > 0 ? kk : 4096;
    const size_t elems = layer_bytes / sizeof(short);
    if (elems < (size_t)k) {
      std::fprintf(stderr,
                   "[gemm:%s] layer-cost 太小（%.2f MB < K×2B），回退旧口径\n",
                   tag, (double)layer_bytes / 1048576.0);
      return false;
    }
    n = (int)(elems / (size_t)k);
    max_batch = max_b > 0 ? max_b : 1;
    wbytes = layer_bytes;
    w = wbuf;
    CUDA_CHECK(cudaSetDevice(dev));
    CUBLAS_CHECK(cublasCreate(&h));
    CUDA_CHECK(cudaMalloc(&x, (size_t)k * max_batch * sizeof(short)));
    CUDA_CHECK(cudaMalloc(&y, (size_t)n * max_batch * sizeof(short)));
    CUDA_CHECK(cudaMemset(x, 0x11, (size_t)k * max_batch * sizeof(short)));
    // 预热：cuBLAS 首次调用会分配 workspace 并做 kernel 选择（可达百 ms）。
    // 不预热则第一个 tick 被污染（实测 p99 20ms → 258ms，短跑 makespan 失真）。
    {
      const float a1 = 1.0f, b0 = 0.0f;
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, k, &a1, w,
                                CUDA_R_16F, n, x, CUDA_R_16F, k, &b0, y,
                                CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    on = true;
    std::fprintf(stderr,
                 "[gemm:%s] 真 GEMM 口径：每层 W[%d×%d] %.1fMB × X[%d×batch]，"
                 "batch≤%d\n",
                 tag, n, k, (double)wbytes / 1048576.0, k, max_batch);
    return true;
  }

  void destroy() {
    if (h) {
      cublasDestroy(h);
      h = nullptr;
    }
    if (x) {
      cudaFree(x);
      x = nullptr;
    }
    if (y) {
      cudaFree(y);
      y = nullptr;
    }
    on = false;
  }

  // 每层发 rep 次；batch ≤ max_batch（超出即截断）。返回实际发出的 GEMM 次数。
  int run(cudaStream_t cs, int batch, int rep) {
    if (!on || batch <= 0) return 0;
    if (batch > max_batch) batch = max_batch;
    CUBLAS_CHECK(cublasSetStream(h, cs));
    const float alpha = 1.0f, beta = 0.0f;
    const int r = rep > 0 ? rep : 1;
    for (int t = 0; t < r; ++t) {
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, batch, k,
                                &alpha, w, CUDA_R_16F, n, x, CUDA_R_16F, k,
                                &beta, y, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }
    return r;
  }
};

}  // namespace ferry
