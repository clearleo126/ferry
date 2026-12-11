cmake_minimum_required(VERSION 3.18)
project(Ferry LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA 架构外部传入，不硬编码：
#   WSL 4060 Laptop: cmake -DCMAKE_CUDA_ARCHITECTURES=89 ..
#   集群 4x3090:     cmake -DCMAKE_CUDA_ARCHITECTURES=86 ..
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ------------------------------------------------------------------
# 模块库
# ------------------------------------------------------------------

# common: 错误检查宏、计时工具
add_library(ferry_common INTERFACE)
target_include_directories(ferry_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# link: 跨节点 TCP 链路（真多节点数据面底座；纯 C++，不依赖 CUDA，
#       可在没有 GPU 的节点上单独跑链路体检）
add_library(ferry_link STATIC
  src/comm/node_link.cpp
)
target_include_directories(ferry_link PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_link PUBLIC ferry_common Threads::Threads)

# config: 环境变量/配置解析（纯 C++，无 CUDA 依赖）
add_library(ferry_config STATIC
  src/config/config.cpp
)
target_include_directories(ferry_config PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_config PUBLIC ferry_common)

# comm: host-staged 通信层（pinned ring + 双 stream 流水）
add_library(ferry_comm STATIC
  src/comm/host_staged_channel.cpp
)
target_include_directories(ferry_comm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_comm PUBLIC ferry_common CUDA::cudart)

# topo: 拓扑/设备探测（依赖 CUDA driver/runtime API）
add_library(ferry_topo STATIC
  src/topo/topo.cpp
)
target_include_directories(ferry_topo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_topo PUBLIC ferry_config CUDA::cudart)

find_package(CUDAToolkit REQUIRED)

# ------------------------------------------------------------------
# 可执行程序
# ------------------------------------------------------------------

# probe: 拓扑探测 + host-staged 吞吐基准（P0 工具，WSL/集群通用）
add_executable(probe
  src/probe/main.cu
)
target_link_libraries(probe PRIVATE ferry_topo ferry_config ferry_common)

# bench_node_link: 跨节点链路体检（RTT + 单向吞吐；真多节点第一步）
add_executable(bench_node_link
  src/benches/bench_node_link.cpp
)
target_link_libraries(bench_node_link PRIVATE ferry_link)

# bench_comm: 通信层验收（正确性 + 吞吐对比 P1 batched）
add_executable(bench_comm
  src/benches/bench_comm.cu
)
target_link_libraries(bench_comm PRIVATE ferry_comm ferry_topo ferry_config ferry_common)

# queue: GPU 本地有界环队列（header-only device code）
add_library(ferry_queue INTERFACE)
target_include_directories(ferry_queue INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_queue INTERFACE ferry_common)

# bench_queue: 本地队列验收（正确性 + per-thread vs wave-batched 吞吐）
add_executable(bench_queue
  src/benches/bench_queue.cu
)
target_link_libraries(bench_queue PRIVATE ferry_queue ferry_config ferry_common)

# runtime: 批处理跨卡重分配 + 批粒度自适应（header-only）
add_library(ferry_runtime INTERFACE)
target_include_directories(ferry_runtime INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_runtime INTERFACE ferry_comm ferry_config ferry_common)

# bench_redistribute: 重分配验收（H1 批处理收益 / H2 批粒度自适应）
add_executable(bench_redistribute
  src/benches/bench_redistribute.cu
)
target_link_libraries(bench_redistribute PRIVATE ferry_runtime ferry_comm ferry_config ferry_common)

# bench_overlap: 计算通信重叠验收（H3）
add_executable(bench_overlap
  src/benches/bench_overlap.cu
)
target_link_libraries(bench_overlap PRIVATE ferry_runtime ferry_comm ferry_config ferry_common)

# workloads: 合成任务流 + baseline A/B/C 执行器（header-only）
add_library(ferry_workloads INTERFACE)
target_include_directories(ferry_workloads INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ferry_workloads INTERFACE ferry_comm ferry_runtime ferry_config ferry_common)

# run_synthetic: Workload B 端到端实验（吞吐 + p50/p99 + 通信量）
add_executable(run_synthetic
  src/benches/run_synthetic.cu
)
target_link_libraries(run_synthetic PRIVATE ferry_workloads ferry_comm ferry_runtime ferry_config ferry_common)

# run_missstream: Workload A 端到端实验（QSA-style miss 流 × A/B/C）
add_executable(run_missstream
  src/benches/run_missstream.cu
)
target_link_libraries(run_missstream PRIVATE ferry_workloads ferry_comm ferry_runtime ferry_config ferry_common)

# run_ablation: R4 消融矩阵（M1×M2×M3 开关全组合 + CSV）
add_executable(run_ablation
  src/benches/run_ablation.cu
)
target_link_libraries(run_ablation PRIVATE ferry_workloads ferry_comm ferry_runtime ferry_config ferry_common)

# run_multigpu: N 卡控制面（A/B/C × 到达偏斜，水位批窃取）
add_executable(run_multigpu
  src/benches/run_multigpu.cu
)
target_link_libraries(run_multigpu PRIVATE ferry_workloads ferry_comm ferry_runtime ferry_config ferry_common)

# run_wla_multigpu: Workload A N 卡闭环（C1：请求级迁移 + 连续批 decode）
add_executable(run_wla_multigpu
  src/benches/run_wla_multigpu.cu
)
# CUDA::cublas：--gemm 用真 GEMM 替换 wla_attn_kernel + wla_tick_cost_kernel
# （结构假：真实 decode 的权重读发生在 GEMM 内部、与 MAC 重叠，而非独立 kernel）
target_link_libraries(run_wla_multigpu PRIVATE ferry_workloads ferry_comm ferry_runtime ferry_config ferry_common CUDA::cublas)

# run_wla_multinode: Workload A 真多节点执行器（两进程 + 真 socket 数据面）
add_executable(run_wla_multinode
  src/benches/run_wla_multinode.cu
)
target_link_libraries(run_wla_multinode PRIVATE ferry_workloads ferry_comm ferry_link ferry_runtime ferry_config ferry_common CUDA::cublas)

# wla_counterfact: 离线字节反事实分析（读取 FERRY_WLA_SNAPSHOT 产生的快照）
add_executable(wla_counterfact
  src/tools/wla_counterfact.cpp
)
target_link_libraries(wla_counterfact PRIVATE ferry_workloads ferry_config ferry_common)

# miss_trace_info: 真实 trace 体检（头部校验 + LRU 命中率 + slab 容量）
add_executable(miss_trace_info
  src/tools/miss_trace_info.cpp
)
target_link_libraries(miss_trace_info PRIVATE ferry_workloads ferry_config ferry_common)

# run_mig_path: 迁移路径微基准（双跳携带 vs host 真值直发；小实验 A）
add_executable(run_mig_path
  src/benches/run_mig_path.cu
)
target_link_libraries(run_mig_path PRIVATE ferry_comm ferry_config ferry_common)

# run_mig_interference: 迁移↔回填共道干扰（外部性 C_external；小实验 B）
add_executable(run_mig_interference
  src/benches/run_mig_interference.cu
)
target_link_libraries(run_mig_interference PRIVATE ferry_comm ferry_config ferry_common)

# bench_graph_dma: decode 阶段 DMA × CUDA Graph 可行性探针（支线筛查，不入主线）
add_executable(bench_graph_dma
  src/benches/bench_graph_dma.cu
)
# 设备侧图发射（E5b）需要 relocatable device code
set_target_properties(bench_graph_dma PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# bench_miss_contention: v32 数据面探针（host 共享介质争用 × SM/CE 路径边界）
add_executable(bench_miss_contention
  src/benches/bench_miss_contention.cu
)
target_include_directories(bench_miss_contention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# nccl：集合通信背景负载发生器（--mode nccl）
find_library(NCCL_LIB nccl)
target_link_libraries(bench_miss_contention PRIVATE ferry_common CUDA::cudart ${NCCL_LIB})

# ------------------------------------------------------------------
# 后续模块（P2 中逐步添加，先占位说明）
#   workloads/: Workload A/B 生成器
#   benches/: baseline A/B/C 与微基准
# ------------------------------------------------------------------