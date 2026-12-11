// wla_multinode.cuh: Workload A 的真多节点执行器（真 socket 数据面）
//
// 设计见 dist/mn_proto.h。与单进程版（runtime/wla_multigpu.cuh）的关系：
// **一行未动它**，只复用 kernel / 偏移函数 / C2 变换 / LRU 语义。
//
// 覆盖范围（"精简面"）：mode A(0)/C(2)/E(3)/RR(5)；kv-mode delta；prefix-group/
// cap-mode；--layer-cost-mb；--slow-gpu；--len-dist；E/mvcc/mig-scope。
// 未接入：precheck/est-flip/steal-thread/delta-naive/drop/full。
//
// 运行时自适应控制器（--ctrl 1，见 runtime/mn_ctrl.h）：
//   · 外环 75ms 迟滞状态机：S0 隔离（B_cap<B_low，禁窃取+mvcc off）
//     / S1 保守（限流）/ S2 乐观（mvcc on + 全速）；
//   · 内环：延迟膨胀驱动的 AIMD 令牌桶（不是 Q_link —— 串行阻塞下在途恒 0）；
//   · 启动标定 kHomeCopy 大块测链路容量（单 chunk 端到端吞吐会被 RTT 低估 5 倍）。
//
// 正确性支柱：
//   · LRU 只在 coordinator 存在（含远端卡）⇒ 命中判定、迁移 emit、handoff
//     全在一处，不存在双端漂移；
//   · worker 无调度状态：按下发指令做 CUDA；
//   · in_tick_[g] = "coordinator 正在动 g 的 LRU"（本地卡覆盖整段 exec，
//     远端卡覆盖 build→TickDone）⇒ 窃取的"双侧出 tick"握手据此判定；
//   · 窃取持 steal_lock_ 串行 ⇒ 至多一条迁移在飞，Gather/Scatter 单槽即可。
//
// 口径（与单进程版有意不同，写清楚避免误比）：
//   · refill_events = **回填的块数**（c4 为单位）。单进程版是"提交次数"
//     （受自适应分批边界影响，本地/远端不可比）⇒ 这里统一成块数，
//     使"本地卡"与"远端卡"在同一口径下可比。
//   · 迁移并发：narrow（--steal-lock-wide 0）⇒ 状态临界区后释放全局锁，
//     改由按卡传输租约约束；wide（默认历史语义）全程串行。
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "comm/host_staged_channel.cuh"
#include "comm/node_link.h"
#include "common/cuda_check.cuh"
#include "common/timer.cuh"
#include "dist/mn_proto.h"
#include "runtime/adaptive_batch.cuh"
#include "runtime/mn_ctrl.h"
#include "runtime/wla_multigpu.cuh"
#include "workloads/miss_trace.cuh"

namespace ferry {
namespace mn {

// ── §52 迁移数据面独立 socket ──
// 只有承载"整段 KV payload"的迁移帧走第二条链路（link1）：
//   · kScatter   ：coord→worker，A→B 迁移的 blob（大）
//   · kGatherData：worker→coord，B→A 迁移的 blob（大）
// 控制/调度帧（kTickExec/kTickDone/kRefill*/kOpDone/kGather/kMigLocal/kHomeCopy）
// 仍走主链路（link0）。动机：主链路下行被 ~10MB 的 kTickExec 帧占据，迁移 blob
// 排在它后面吃队头阻塞（§51）——把大 blob 挪到无竞争的 link1 即可打断。
inline bool mn_is_mig_frame(uint32_t t) {
  return t == kScatter || t == kGatherData;
}

// ─────────────────────────── 缓冲读写 ───────────────────────────
struct BufW {
  std::vector<char> b;
  void raw(const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    b.insert(b.end(), c, c + n);
  }
  template <typename T>
  void pod(const T& v) { raw(&v, sizeof(T)); }
  void u32(uint32_t v) { pod(v); }
  void u64(uint64_t v) { pod(v); }
};
struct BufR {
  const char* p;
  size_t n, o = 0;
  BufR(const char* p_, size_t n_) : p(p_), n(n_) {}
  void raw(void* d, size_t k) {
    if (o + k > n) {
      std::fprintf(stderr, "[mn] 帧截断 (%zu+%zu>%zu)\n", o, k, n);
      std::abort();
    }
    std::memcpy(d, p + o, k);
    o += k;
  }
  template <typename T>
  T pod() { T v; raw(&v, sizeof(T)); return v; }
  uint32_t u32() { return pod<uint32_t>(); }
  uint64_t u64() { return pod<uint64_t>(); }
  const char* rest() const { return p + o; }
  size_t left() const { return n - o; }
};

struct MnStats {
  double makespan_ms = 0.0;
  double p50_step_ms = 0.0, p99_step_ms = 0.0;
  double throughput_steps = 0.0;
  // 每请求平均 TPOT（=(完成−首步)/max(1,len−1)）的分布 + 相对 SLO 达标率。
  // 用途：路由只优化吞吐，看不见"慢节点上的长尾请求"；TPOT p99 是唯一能
  // 暴露 straggler 的指标（§68）。
  double tpot_p50_ms = 0.0, tpot_p99_ms = 0.0, tpot_max_ms = 0.0;
  double slo_frac = 0.0;   // frac(tpot ≤ slo_x × 本批 p50)
  double slo_x = 2.0;      // 相对 SLO 倍数（CLI --slo-x）
  size_t migrated_bytes = 0;
  uint64_t steals = 0, migrated_reqs = 0;
  uint64_t refill_events = 0;
  size_t refill_bytes = 0;
  double imbalance = 0.0;
  double hit_rate = 0.0;
  size_t trace_miss_bytes = 0;
  int n_gpus = 0;
  uint64_t ctrl_bytes = 0, mig_net_bytes = 0, refill_net_bytes = 0;
  uint64_t mig_msgs = 0, refill_reqs = 0;
  uint64_t home_reqs = 0;
  uint64_t steal_refused = 0;
  uint64_t mvcc_inflight = 0, mvcc_steps_ahead = 0;
  size_t home_bytes = 0;
  MnCtrlStats ctrl;  // 控制器遥测（--ctrl 1 时有效）
  // 迁移吞吐分段（诊断 0.42 GB/s 的构成；口径 = 跨节点迁移 case(3) A→B）
  uint64_t migseg_n = 0;          // 样本数（每次跨节点 chunk 一条）
  size_t migseg_bytes = 0;        // 累计迁移字节
  double migseg_gather_ms = 0;    // 本地：索引 H2D + gather kernel + sync + D2H 拷贝
  double migseg_build_ms = 0;     // BufW 组装（含 payload memcpy 进发送缓冲）
  double migseg_send_ms = 0;      // send_ctrl（写 socket，阻塞到写完）
  double migseg_wait_ms = 0;      // wait_op_done（等对端落地回执，含 RTT + 对端 memcpy/scatter）
  // rx 线程占用诊断（§50 续）
  uint64_t rx_frames = 0, rx_ack_frames = 0;
  uint64_t rx_bytes = 0, rf_bytes_in = 0;  // 全部 vs 仅 refill 响应
  double rx_busy_ms = 0;                   // rx 处理函数累计占用
  // 被动清场（--drain）。时间都从触发时刻起算。未触发时为 -1。
  int drain_arm = 0;          // 0 关 1 recompute 2 blind 3 hybrid 4 select
  int drain_gpu = -1, drain_dest = -1, drain_cross = 0;
  double drain_trigger_ms = -1, drain_ms = -1;
  double drain_moved_tail_ms = -1, drain_dest_tail_ms = -1;
  double drain_bw_gbs = 0, drain_deadline_ms = 0;
  int drain_deadline_met = -1;  // 1 腾空≤期限 / 0 超过 / -1 未设期限
  uint64_t drain_moved = 0, drain_bytes = 0;
  uint64_t drain_ship_reqs = 0, drain_drop_reqs = 0;
  uint64_t drain_excl = 0, drain_shared = 0, drain_dead = 0;
};

struct MnGpuLocal {
  int g = -1, dev = -1;
  char* cache = nullptr;
  char* out = nullptr;
  char* stage = nullptr;      // 索引表(idx_cap) + 数据区(kMigChunkReqs×seg)
  size_t stage_cap = 0;
  char* h_idx = nullptr;      // pinned 索引表
  char* h_io = nullptr;       // pinned 收发数据（kMigChunkReqs×seg）
  size_t h_io_cap = 0;
  cudaStream_t cs = nullptr;
  float* cost = nullptr;
  std::unique_ptr<HostStagedChannel> refill_ch;
};

struct MnLru {
  std::vector<std::vector<std::deque<uint64_t>>> dq;
  std::vector<std::vector<std::unordered_set<uint64_t>>> st;
  std::unique_ptr<std::atomic<int>[]> members;  // [组] 该组在本卡的常驻成员数
};

// 策略（多节点版；语义与单进程版 WlaStealPolicy 同口径，去掉 vchan 相关项 —
// 这里网络是真的，b_ref 是实测/设定的参照带宽）
struct MnPolicy {
  bool cost_filter = false;   // E 开关（mode==3）
  double b_ref_gbs = 16.6;    // 跨节点参照带宽（E 成本模型 + 远端回填税）
  double b_local_gbs = 0.0;   // 同节点带宽（0 = 跟随 b_ref）
  double cost_scale = 3.0;    // κ：策略保守度
  double margin = 2.0;        // value ≥ margin×cost 才迁
  int mig_scope = 0;          // 0=hot 1=home 2=auto
  bool remote_tax = false;    // E 计入"迁移后远端回填税"
  bool tax_legacy = false;    // 旧税记账（仅 ablation）
  int len_est = 0;            // 0=oracle 1=budget 2=median 3=quantile
  int miss_est = 0;           // 0=oracle 1=window
  int len_prior = 0;
  double miss_prior_hit = 0.0;
  bool mvcc = false;          // 乐观快照握手
  bool mig_pipe = true;       // §54：整批多 chunk 先发齐再等待（流水）
  bool lock_wide = false;     // true = 迁移全程串行（ablation）
  bool hier_steal = true;     // 分层窃取：优先同节点 victim
  double trace_hit_rate = 0.0;  // 全 trace 静态命中率（oracle miss_b 用）
  MnCtrlCfg ctrl;             // 运行时自适应控制器（--ctrl 1 时启用）
};

// ─────────────────────────── 远端 tick 计划 ───────────────────────────
// 一条 (r,s) 在远端卡上的执行说明。dst 槽偏移按"连续块 run"合并。
struct MnPlanReq {
  int32_t r = 0, s = 0;
  std::vector<std::array<uint32_t, 2>> blob_runs;   // {dst_off_c4, nblk}
  std::vector<std::array<uint64_t, 3>> slab_runs;   // {dst_off_c4, nblk, slab_off}
  std::vector<char> blob;                            // 本 (r,s) 的回填字节（若走 blob）
};

// ═══════════════════════════════════════════════════════════════════
//  worker：无调度状态的 CUDA 执行器
// ═══════════════════════════════════════════════════════════════════
class MnWorker {
 public:
  MnWorker(const std::vector<int>& devs, const std::vector<bool>& local,
           const MissSpec& sp, int attn_iters, double layer_cost_mb,
           bool gemm = false, int gemm_k = 4096)
      : devs_(devs), local_(local), sp_(sp), attn_iters_(attn_iters),
        gemm_on_(gemm), gemm_k_(gemm_k) {
    n_ = (int)devs_.size();
    R_ = sp_.num_requests;
    c4_ = sp_.c4_bytes();
    max_blocks_ = wla_slab_cap(sp_);
    seg_ = (size_t)sp_.num_layers * sp_.hot_blocks * c4_;
    idx_cap_ = (size_t)kMigChunkReqs * sp_.num_layers * sp_.hot_blocks * sizeof(uint64_t);
    gp_.resize(n_);
    for (int g = 0; g < n_; ++g) {
      if (!local_[g]) continue;
      MnGpuLocal& u = gp_[g];
      u.g = g;
      u.dev = devs_[g];
      CUDA_CHECK(cudaSetDevice(u.dev));
      CUDA_CHECK(cudaMalloc(&u.cache, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMalloc(&u.out, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMemset(u.cache, 0, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMemset(u.out, 0, (size_t)R_ * seg_));
      u.stage_cap = idx_cap_ + (size_t)kMigChunkReqs * seg_;
      CUDA_CHECK(cudaMalloc(&u.stage, u.stage_cap));
      CUDA_CHECK(cudaMallocHost(&u.h_idx, idx_cap_));
      u.h_io_cap = (size_t)kMigChunkReqs * seg_;
      CUDA_CHECK(cudaMallocHost(&u.h_io, u.h_io_cap));
      CUDA_CHECK(cudaStreamCreate(&u.cs));
      if (layer_cost_mb > 0.0) {
        cost_bytes_ = (size_t)(layer_cost_mb * 1048576.0);
        CUDA_CHECK(cudaMalloc(&u.cost, cost_bytes_));
        CUDA_CHECK(cudaMemset(u.cost, 0x5a, cost_bytes_));
      }
    }
    if (layer_cost_mb > 0.0) CUDA_CHECK(cudaMalloc(&cost_sink_, sizeof(float)));
    // §70：真 GEMM 口径（每卡一个，权重 buffer 是设备私有的）
    if (gemm_on_) {
      gemm_.resize((size_t)n_);
      for (int g = 0; g < n_; ++g) {
        if (!local_[g]) continue;
        CUDA_CHECK(cudaSetDevice(devs_[g]));
        if (!gemm_[(size_t)g].init(devs_[g], cost_bytes_, gemm_k_, R_,
                                   gp_[g].cost, "wk")) {
          gemm_on_ = false;
          break;
        }
      }
    }
    // 本节点内 D2D 通道（同节点迁移用）
    mig_.resize(n_);
    for (int v = 0; v < n_; ++v) {
      mig_[v].resize(n_);
      for (int c = 0; c < n_; ++c)
        if (v != c && local_[v] && local_[c])
          mig_[v][c].reset(new HostStagedChannel(devs_[v], devs_[c], 4, 4 << 20, 2));
    }
    // host pinned slab（确定性重建，与 coordinator 逐字节相同）
    slab_bytes_ = (size_t)R_ * sp_.num_layers * max_blocks_ * c4_;
    CUDA_CHECK(cudaMallocHost(&slab_, slab_bytes_));
    {
      const size_t tb = std::min<size_t>(16 << 20, slab_bytes_);
      std::vector<__half> tile(tb / sizeof(__half));
      std::mt19937_64 rng(11);
      for (auto& v : tile)
        v = __float2half((float)((int)(rng() % 2000) - 1000) / 500.0f);
      for (size_t off = 0; off < slab_bytes_; off += tb)
        std::memcpy(slab_ + off, tile.data(), std::min(tb, slab_bytes_ - off));
    }
    q_.resize(n_);
    // mutex / condition_variable 不可移动 ⇒ 用 unique_ptr 数组
    qm_.reset(new std::mutex[n_]);
    qcv_.reset(new std::condition_variable[n_]);
    stop_ = std::make_shared<std::atomic<bool>>(false);
  }

  ~MnWorker() {
    if (stop_) stop_->store(true);
    for (auto& t : th_)
      if (t.joinable()) t.join();
    if (rf_.joinable()) rf_.join();
    for (int g = 0; g < n_; ++g) {
      if (!local_[g]) continue;
      MnGpuLocal& u = gp_[g];
      CUDA_CHECK(cudaSetDevice(u.dev));
      if (u.cache) cudaFree(u.cache);
      if (u.out) cudaFree(u.out);
      if (u.stage) cudaFree(u.stage);
      if (u.cost) cudaFree(u.cost);
      if (u.cs) cudaStreamDestroy(u.cs);
      if (u.refill_ch) u.refill_ch->sync();
      if (u.h_idx) cudaFreeHost(u.h_idx);
      if (u.h_io) cudaFreeHost(u.h_io);
    }
    if (cost_sink_) cudaFree(cost_sink_);
    for (auto& gs : gemm_) gs.destroy();
    if (slab_) cudaFreeHost(slab_);
  }

  void attach(std::unique_ptr<NodeLink> ctrl) { ctrl_ = std::move(ctrl); }
  // §52：迁移数据面独立链路（大 payload 帧走它，打断与 tick 帧的队头阻塞）
  void attach_mig(std::unique_ptr<NodeLink> mig) { mig_link_ = std::move(mig); }
  NodeLink* pick_link(uint32_t t) {
    return (mn_is_mig_frame(t) && mig_link_) ? mig_link_.get() : ctrl_.get();
  }
  void send_frame(uint32_t t, const void* d, size_t n) {
    NodeLink* l = pick_link(t);
    if (l) l->send(t, d, n);
  }

  // worker 侧诊断读数
  void print_stats() const {
    std::fprintf(stderr,
                 "[mn-worker] rx frames=%llu bytes=%.0fMB busy=%.0fms | "
                 "tick=%.0fMB scatter=%.0fMB\n",
                 (unsigned long long)rx_frames_.load(), rx_bytes_.load() / 1e6,
                 rx_busy_us_.load() / 1e3, rx_tick_bytes_.load() / 1e6,
                 rx_scatter_bytes_.load() / 1e6);
    const double mt = (double)std::max<uint64_t>(1, proc_tick_n_.load());
    const double ms = (double)std::max<uint64_t>(1, proc_sc_n_.load());
    const double mg = (double)std::max<uint64_t>(1, proc_ga_n_.load());
    std::fprintf(stderr,
                 "[mn-queued] tick n=%llu qwait=%.2fms/次 proc=%.2fms/次 | "
                 "mig qwait=%.2fms/次 | "
                 "kScatter(落地) n=%llu proc=%.2fms/次 | "
                 "kGather(取数) n=%llu proc=%.2fms/次 | "
                 "scatter_local: enq=%.2fms sync=%.2fms(每次 kScatter)\n",
                 (unsigned long long)proc_tick_n_.load(),
                 qwait_tick_us_.load() / 1e3 / mt, proc_tick_us_.load() / 1e3 / mt,
                 qwait_mig_us_.load() / 1e3 / (ms + mg),
                 (unsigned long long)proc_sc_n_.load(),
                 proc_sc_us_.load() / 1e3 / ms,
                 (unsigned long long)proc_ga_n_.load(),
                 proc_ga_us_.load() / 1e3 / mg, sc_enq_us_.load() / 1e3 / ms,
                 sc_sync_us_.load() / 1e3 / ms);
  }

  // 启动每卡执行线程 + 回填服务线程，阻塞到 stop
  void serve() {
    for (int g = 0; g < n_; ++g) {
      if (!local_[g]) continue;
      th_.emplace_back([this, g] { gpu_loop(g); });
    }
    rf_ = std::thread([this] { refill_loop(); });
    while (!stop_->load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    for (auto& t : th_)
      if (t.joinable()) t.join();
    if (rf_.joinable()) rf_.join();
  }

  // rx 线程调用：按卡路由到队列（非阻塞）
  void on_frame(uint32_t type, const char* d, size_t n) {
    const uint64_t t0 = us_now();
    rx_frames_.fetch_add(1);
    rx_bytes_.fetch_add(n);
    on_frame_dispatch(type, d, n);
    rx_busy_us_.fetch_add(us_now() - t0);
  }

  void on_frame_dispatch(uint32_t type, const char* d, size_t n) {
    int g = -1;
    bool is_mig = false;  // 迁移类帧 → 独立的迁移队列（与 tick 并行落地，§51）
    switch (type) {
      case kTickExec: {
        BufR r(d, n);
        TickExecHdr h = r.pod<TickExecHdr>();
        g = h.g;
        rx_tick_bytes_.fetch_add(n);
        break;
      }
      case kMigLocal:
      case kScatter: {
        BufR r(d, n);
        OffsHdr h = r.pod<OffsHdr>();
        g = h.consumer_gpu;
        is_mig = (type == kScatter);  // 仅跨节点散射走迁移线程；B→B 仍在 tick 线程
        rx_scatter_bytes_.fetch_add(n);
        break;
      }
      case kGather: {
        BufR r(d, n);
        OffsHdr h = r.pod<OffsHdr>();
        g = h.victim_gpu;
        is_mig = true;
        break;
      }
      case kRefillReq: {
        std::lock_guard<std::mutex> lk(rfq_m_);
        rfq_.emplace_back(d, d + n);
        rfq_cv_.notify_one();
        return;
      }
      case kHomeCopy: {
        // 内容两端一致（确定性重建）⇒ 收端只回执、不落盘。真系统里这段是
        // host→host 的真流量，这里忠实保"量"（走完 socket 才算完）。
        BufR r(d, n);
        HomeCopyHdr h = r.pod<HomeCopyHdr>();
        BufW w;
        OpDone od{};
        od.op_id = h.op_id;
        od.op = kHomeCopy;
        w.pod(od);
        send_frame(kOpDone, w.b.data(), w.b.size());
        return;
      }
      case kShutdown:
        std::fprintf(stderr, "[mn] worker 收到 shutdown\n");
        stop_->store(true);
        return;
      default:
        return;
    }
    if (g < 0 || g >= n_) return;
    (void)is_mig;
    std::lock_guard<std::mutex> lk(qm_[g]);
    q_[g].emplace_back(type, std::vector<char>(d, d + n));
    q_[g].back().t_enq_us = us_now();  // §53
    qcv_[g].notify_one();
  }

 private:
  struct Cmd {
    uint32_t type;
    std::vector<char> payload;
    uint64_t t_enq_us = 0;  // §53：入队时刻 µs（队列等待 = 出队 − 入队）
    Cmd(uint32_t t, std::vector<char> p) : type(t), payload(std::move(p)) {}
  };

  void gpu_loop(int g) {
    CUDA_CHECK(cudaSetDevice(devs_[g]));
    while (!stop_->load()) {
      Cmd c(0, {});
      {
        std::unique_lock<std::mutex> lk(qm_[g]);
        qcv_[g].wait_for(lk, std::chrono::milliseconds(20),
                         [&] { return !q_[g].empty() || stop_->load(); });
        if (q_[g].empty()) continue;
        c = std::move(q_[g].front());
        q_[g].pop_front();
      }
      // §53：队列等待（帧到达→本线程开始处理；迁移帧若排在 tick 之后即在此计入）
      const uint64_t qw = us_now() - c.t_enq_us;
      const char* d = c.payload.data();
      const size_t n = c.payload.size();
      if (c.type == kTickExec) {
        qwait_tick_us_.fetch_add(qw);
        proc_tick_n_.fetch_add(1);
        const uint64_t p0 = us_now();
        exec_tick(d, n);
        proc_tick_us_.fetch_add(us_now() - p0);
      } else if (c.type == kMigLocal) {
        const uint64_t p0 = us_now();
        do_mig_local(d, n);
        (void)p0;
      } else if (c.type == kScatter) {
        qwait_mig_us_.fetch_add(qw);
        proc_sc_n_.fetch_add(1);
        const uint64_t p0 = us_now();
        do_scatter(d, n);
        proc_sc_us_.fetch_add(us_now() - p0);
      } else if (c.type == kGather) {
        qwait_mig_us_.fetch_add(qw);
        proc_ga_n_.fetch_add(1);
        const uint64_t p0 = us_now();
        do_gather(d, n);
        proc_ga_us_.fetch_add(us_now() - p0);
      }
    }
  }

  void attn(int g, int r, int l, double tick_slow) {
    MnGpuLocal& u = gp_[g];
    const int q = wla_grp(sp_, r);
    const int L = sp_.num_layers;
    const __half* src =
        reinterpret_cast<const __half*>(u.cache + (size_t)(q * L + l) * sp_.hot_blocks * c4_);
    __half* dst =
        reinterpret_cast<__half*>(u.out + (size_t)(q * L + l) * sp_.hot_blocks * c4_);
    const uint64_t ne = (size_t)sp_.hot_blocks * c4_ / sizeof(__half);
    const int iters = (int)std::llround((double)attn_iters_ * tick_slow);
    wla_attn_kernel<<<(int)((ne + 255) / 256), 256, 0, u.cs>>>(src, dst, ne, iters);
    CUDA_CHECK_LAST();
  }

  void exec_tick(const char* d, size_t n) {
    BufR r(d, n);
    TickExecHdr h = r.pod<TickExecHdr>();
    const int g = h.g;
    MnGpuLocal& u = gp_[g];
    std::vector<ReqExec> rs((size_t)std::max(0, h.n_req));
    for (int i = 0; i < h.n_req; ++i) rs[i] = r.pod<ReqExec>();
    // 变长段：逐 req 的 blob_runs / slab_runs，最后是 blob
    std::vector<std::vector<std::array<uint32_t, 2>>> br(rs.size());
    std::vector<std::vector<std::array<uint64_t, 3>>> sr(rs.size());
    for (size_t i = 0; i < rs.size(); ++i) {
      for (int j = 0; j < rs[i].n_blob; ++j) {
        std::array<uint32_t, 2> a{};
        a[0] = r.u32();
        a[1] = r.u32();
        br[i].push_back(a);
      }
      for (int j = 0; j < rs[i].n_slab; ++j) {
        std::array<uint64_t, 3> a{};
        a[0] = r.u32();
        a[1] = r.u32();
        a[2] = r.u64();
        sr[i].push_back(a);
      }
    }
    const char* blob = r.rest();
    const size_t blob_n = r.left();
    if (blob_n < (size_t)h.blob_bytes) {
      std::fprintf(stderr, "[mn/worker] blob 不足 %zu<%llu\n", blob_n,
                   (unsigned long long)h.blob_bytes);
      std::abort();
    }
    uint64_t rb = 0, re = 0;
    size_t blob_off = 0;
    const int words = (int)(c4_ / sizeof(uint4));
    (void)words;
    const uint64_t t0 = us_now();
    for (size_t i = 0; i < rs.size(); ++i) {
      const int rr = rs[i].r;
      CUDA_CHECK(cudaSetDevice(u.dev));
      for (auto& run : br[i]) {
        const size_t dst = (size_t)run[0] * c4_;
        const size_t bk = (size_t)run[1] * c4_;
        CUDA_CHECK(cudaMemcpyAsync(u.cache + dst, blob + blob_off, bk,
                                   cudaMemcpyHostToDevice, u.cs));
        blob_off += bk;
        rb += bk;
        re += run[1];  // 块数口径（与本地车道一致）
      }
      for (auto& run : sr[i]) {
        const size_t dst = (size_t)run[0] * c4_;
        const size_t bk = (size_t)run[1] * c4_;
        CUDA_CHECK(cudaMemcpyAsync(u.cache + dst, slab_ + run[2], bk,
                                   cudaMemcpyHostToDevice, u.cs));
        rb += bk;
        re += run[1];
      }
      for (int l = 0; l < sp_.num_layers; ++l)
        attn(g, rr, l, gemm_on_ ? 1.0 : h.tick_slow);
    }
    // §70：真 GEMM 口径（优先）；否则回退旧的"独立权重读 kernel"。
    // batch = 本 tick 真正执行的请求数 ⇒ 权重读与 batch 无关、算力 ∝ batch。
    if (gemm_on_ && g < (int)gemm_.size() && gemm_[(size_t)g].on) {
      const int rep = std::max(1, (int)std::llround((double)h.tick_slow));
      const int batch = h.n_req > 0 ? (int)h.n_req : 1;
      for (int l = 0; l < sp_.num_layers; ++l)
        gemm_[(size_t)g].run(u.cs, batch, rep);
    } else if (h.loops > 0 && u.cost) {
      const size_t n4 = cost_bytes_ / sizeof(uint4);
      wla_tick_cost_kernel<<<1024, 256, 0, u.cs>>>(
          reinterpret_cast<const uint4*>(u.cost), n4, h.loops, cost_sink_);
      CUDA_CHECK_LAST();
    }
    CUDA_CHECK(cudaStreamSynchronize(u.cs));
    const double tick_ms = (double)(us_now() - t0) / 1000.0;
    BufW w;
    TickDoneHdr hd{};
    hd.g = g;
    hd.n_exec = h.n_req;
    hd.refill_bytes = rb;
    hd.refill_events = re;
    hd.tick_ms = tick_ms;
    w.pod(hd);
    for (size_t i = 0; i < rs.size(); ++i) w.pod<int32_t>(rs[i].r);
    send_frame(kTickDone, w.b.data(), w.b.size());
  }

  void do_scatter(const char* d, size_t n) {
    BufR r(d, n);
    OffsHdr h = r.pod<OffsHdr>();
    const int g = h.consumer_gpu;
    MnGpuLocal& u = gp_[g];
    std::vector<uint64_t> offs(h.n_offs);
    for (uint32_t i = 0; i < h.n_offs; ++i) offs[i] = r.u64();
    const char* blob = r.rest();
    if (r.left() < (size_t)h.blob_bytes) {
      std::fprintf(stderr, "[mn/worker] scatter blob 不足\n");
      std::abort();
    }
    scatter_local(g, offs, (const char*)blob, (size_t)h.blob_bytes);
    BufW w;
    OpDone od{};
    od.op_id = h.op_id;
    od.op = kScatter;
    w.pod(od);
    send_frame(kOpDone, w.b.data(), w.b.size());
  }

  void do_gather(const char* d, size_t n) {
    BufR r(d, n);
    OffsHdr h = r.pod<OffsHdr>();
    const int v = h.victim_gpu;
    MnGpuLocal& u = gp_[v];
    std::vector<uint64_t> offs(h.n_offs);
    for (uint32_t i = 0; i < h.n_offs; ++i) offs[i] = r.u64();
    // 分 chunk：gather 到 v.stage → D2H 到 host → 发回
    const size_t cap_off = idx_cap_ / sizeof(uint64_t);
    const size_t words = c4_ / sizeof(uint4);
    BufW w;
    OffsHdr sh{};
    sh.op_id = h.op_id;
    sh.victim_gpu = v;
    sh.consumer_gpu = h.consumer_gpu;
    sh.n_offs = h.n_offs;
    sh.blob_bytes = (uint64_t)offs.size() * c4_;
    w.pod(sh);
    for (uint64_t o : offs) w.u64(o);
    // 数据段：逐 chunk 处理，直接追加进 w
    std::vector<char> data;
    data.reserve(offs.size() * c4_);
    for (size_t base = 0; base < offs.size(); base += cap_off) {
      const size_t ns = std::min(cap_off, offs.size() - base);
      std::memcpy(u.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(u.dev));
      CUDA_CHECK(cudaMemcpyAsync(u.stage, u.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, u.cs));
      wla_slot_gather_kernel<<<(int)ns, 256, 0, u.cs>>>(
          u.cache, u.stage + idx_cap_,
          reinterpret_cast<const uint64_t*>(u.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(u.cs));
      const size_t bk = ns * c4_;
      const size_t old = data.size();
      data.resize(old + bk);
      CUDA_CHECK(cudaMemcpyAsync(data.data() + old, u.stage + idx_cap_, bk,
                                 cudaMemcpyDeviceToHost, u.cs));
      CUDA_CHECK(cudaStreamSynchronize(u.cs));
    }
    w.raw(data.data(), data.size());
    send_frame(kGatherData, w.b.data(), w.b.size());
  }

  void do_mig_local(const char* d, size_t n) {
    BufR r(d, n);
    OffsHdr h = r.pod<OffsHdr>();
    const int v = h.victim_gpu, g = h.consumer_gpu;
    std::vector<uint64_t> offs(h.n_offs);
    for (uint32_t i = 0; i < h.n_offs; ++i) offs[i] = r.u64();
    atransfer_offsets(v, g, offs);
    BufW w;
    OpDone od{};
    od.op_id = h.op_id;
    od.op = kMigLocal;
    w.pod(od);
    send_frame(kOpDone, w.b.data(), w.b.size());
  }

  // 本节点内 gather→通道→scatter
  void atransfer_offsets(int v, int g, const std::vector<uint64_t>& offs) {
    MnGpuLocal& uv = gp_[v];
    MnGpuLocal& ug = gp_[g];
    HostStagedChannel* ch = mig_[v][g].get();
    const size_t cap_off = idx_cap_ / sizeof(uint64_t);
    const size_t words = c4_ / sizeof(uint4);
    for (size_t base = 0; base < offs.size(); base += cap_off) {
      const size_t ns = std::min(cap_off, offs.size() - base);
      std::memcpy(uv.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(uv.dev));
      CUDA_CHECK(cudaMemcpyAsync(uv.stage, uv.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, uv.cs));
      wla_slot_gather_kernel<<<(int)ns, 256, 0, uv.cs>>>(
          uv.cache, uv.stage + idx_cap_,
          reinterpret_cast<const uint64_t*>(uv.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(uv.cs));
      const size_t bk = ns * c4_;
      ch->submit(uv.stage + idx_cap_, bk, ug.stage + idx_cap_);
      ch->sync();
      std::memcpy(ug.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(ug.dev));
      CUDA_CHECK(cudaMemcpyAsync(ug.stage, ug.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, ug.cs));
      wla_slot_scatter_kernel<<<(int)ns, 256, 0, ug.cs>>>(
          ug.stage + idx_cap_, ug.cache,
          reinterpret_cast<const uint64_t*>(ug.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(ug.cs));
    }
  }

  // 把 blob 写进 g 的 cache（scatter 语义）
  void scatter_local(int g, const std::vector<uint64_t>& offs, const char* blob,
                     size_t blob_bytes) {
    MnGpuLocal& u = gp_[g];
    const size_t cap_off = idx_cap_ / sizeof(uint64_t);
    const size_t words = c4_ / sizeof(uint4);
    size_t bo = 0;
    const uint64_t t_before = us_now();  // §53
    for (size_t base = 0; base < offs.size(); base += cap_off) {
      const size_t ns = std::min(cap_off, offs.size() - base);
      const size_t bk = ns * c4_;
      std::memcpy(u.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(u.dev));
      CUDA_CHECK(cudaMemcpyAsync(u.stage, u.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, u.cs));
      CUDA_CHECK(cudaMemcpyAsync(u.stage + idx_cap_, blob + bo, bk,
                                 cudaMemcpyHostToDevice, u.cs));
      wla_slot_scatter_kernel<<<(int)ns, 256, 0, u.cs>>>(
          u.stage + idx_cap_, u.cache,
          reinterpret_cast<const uint64_t*>(u.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      // §53：把"入队"与"sync（等 kernel 跑完）"分开计时
      const uint64_t e0 = us_now();
      sc_enq_us_.fetch_add(e0 - t_before);
      CUDA_CHECK(cudaStreamSynchronize(u.cs));
      sc_sync_us_.fetch_add(us_now() - e0);
      bo += bk;
    }
    (void)blob_bytes;
  }

  // 回填服务：从本地 slab 出字节
  void refill_loop() {
    while (!stop_->load()) {
      std::vector<char> req;
      {
        std::unique_lock<std::mutex> lk(rfq_m_);
        rfq_cv_.wait_for(lk, std::chrono::milliseconds(20),
                         [&] { return !rfq_.empty() || stop_->load(); });
        if (rfq_.empty()) continue;
        req = std::move(rfq_.front());
        rfq_.pop_front();
      }
      BufR r(req.data(), req.size());
      RefillHdr h = r.pod<RefillHdr>();
      BufW w;
      RefillRespHdr rp{};
      rp.id = h.id;
      rp.bytes = (uint64_t)h.n * c4_;
      w.pod(rp);
      for (uint32_t i = 0; i < h.n; ++i) {
        RefillElem e = r.pod<RefillElem>();
        w.raw(slab_ + wla_slab_off(sp_, e.req, e.layer, e.block), c4_);
      }
      ctrl_->send(kRefillResp, w.b.data(), w.b.size());
    }
  }

  static uint64_t us_now() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  std::vector<int> devs_;
  std::vector<bool> local_;
  MissSpec sp_;
  int attn_iters_, n_ = 0, R_ = 0;
  size_t c4_ = 0, seg_ = 0, idx_cap_ = 0;
  uint64_t max_blocks_ = 0;
  size_t cost_bytes_ = 0;
  float* cost_sink_ = nullptr;
  // §70：真 GEMM 口径（每卡一个；默认 off ⇒ 历史行为逐位不变）
  bool gemm_on_ = false;
  int gemm_k_ = 4096;
  std::vector<GemmStep> gemm_;
  char* slab_ = nullptr;
  size_t slab_bytes_ = 0;
  std::vector<MnGpuLocal> gp_;
  std::vector<std::vector<std::unique_ptr<HostStagedChannel>>> mig_;
  std::vector<std::deque<Cmd>> q_;
  std::unique_ptr<std::mutex[]> qm_;
  std::unique_ptr<std::condition_variable[]> qcv_;
  std::vector<std::thread> th_;
  // rx 诊断（worker 侧）
  std::atomic<uint64_t> rx_frames_{0}, rx_bytes_{0}, rx_busy_us_{0};
  std::atomic<uint64_t> rx_tick_bytes_{0}, rx_scatter_bytes_{0};
  // §53 队列/落地分段：qwait = 帧到达→开始处理（迁移帧排队等 tick 即在此）
  std::atomic<uint64_t> qwait_tick_us_{0}, qwait_mig_us_{0};
  std::atomic<uint64_t> proc_tick_us_{0}, proc_tick_n_{0};
  // 分开 kScatter(A→B 落地) 与 kGather(B→A 取数据)：两者开销完全不同
  std::atomic<uint64_t> proc_sc_us_{0}, proc_sc_n_{0};
  std::atomic<uint64_t> proc_ga_us_{0}, proc_ga_n_{0};
  std::atomic<uint64_t> sc_enq_us_{0}, sc_sync_us_{0};  // scatter_local 入队 vs sync
  std::deque<std::vector<char>> rfq_;
  std::mutex rfq_m_;
  std::condition_variable rfq_cv_;
  std::thread rf_;
  std::shared_ptr<std::atomic<bool>> stop_;
  std::unique_ptr<NodeLink> ctrl_;
  std::unique_ptr<NodeLink> mig_link_;  // §52：迁移数据面独立 socket
};

// ═══════════════════════════════════════════════════════════════════
//  trace 准备（两端各自做，输入相同 ⇒ 结果逐位相同）
// ═══════════════════════════════════════════════════════════════════
inline MissTrace prepare_trace(MissSpec& sp, bool* real_out = nullptr) {
  std::string tp;
  const bool real = ferry_miss_trace_path(&tp);
  if (real_out) *real_out = real;
  MissTrace tr;
  MissTraceInfo info;
  if (real) {
    tr = load_miss_trace(tp, sp, &info);
    std::fprintf(stderr,
                 "[trace] real model trace: %s | R=%d S=%d L=%d sel=%d "
                 "unique_blocks=%llu slab_blocks=%d hit=%.3f\n",
                 tp.c_str(), info.requests, info.steps, info.layers,
                 sp.sel_blocks, (unsigned long long)info.unique_blocks,
                 sp.slab_blocks, tr.hit_rate);
  } else {
    tr = replay_miss_stream(sp);
    wla_apply_prefix_sharing(tr, sp);
    wla_recompute_stats(tr, sp);
  }
  return tr;
}

// ═══════════════════════════════════════════════════════════════════
//  coordinator：持全部调度状态 + 全部 LRU；本地卡真跑，远端卡派发
// ═══════════════════════════════════════════════════════════════════
class MnCoordinator {
 public:
  MnCoordinator(const std::vector<int>& devs, const std::vector<bool>& local,
                const std::vector<int>& node_of, const MissSpec& sp,
                const MissTrace& tr, int mode, WlaKvMode kv,
                const AdaptiveBatchPolicy& bpol, const MnPolicy& pol,
                int steal_batch, int attn_iters, double layer_cost_mb,
                const std::vector<double>& slow_mult, double slow_at_ms,
                bool speed_aware, bool rr_dispatch,
                const std::vector<double>& hot_scale = std::vector<double>(),
                int route = 0,
                const std::vector<double>& route_w = std::vector<double>(),
                bool gemm = false, int gemm_k = 4096)
      : devs_(devs), local_(local), node_of_(node_of), sp_(sp), tr_(tr),
        mode_(mode), kv_(kv), bpol_(bpol), pol_(pol), steal_batch_(steal_batch),
        attn_iters_(attn_iters), slow_mult_(slow_mult), slow_at_ms_(slow_at_ms),
        speed_aware_(speed_aware), rr_(rr_dispatch), hot_scale_(hot_scale),
        route_(route), route_w_(route_w), gemm_on_(gemm), gemm_k_(gemm_k) {
    n_ = (int)devs_.size();
    R_ = sp_.num_requests;
    c4_ = sp_.c4_bytes();
    // 容量异构（§63/§65）：hot_scale_[g] 缺省 1.0 ⇒ 历史逐位不变。
    hot_scale_.resize((size_t)n_, 1.0);
    for (int g = 0; g < n_; ++g)
      if (hot_scale_[g] <= 0.0) hot_scale_[g] = 1.0;
    // 派发权重（§68）：缺省全 1.0 ⇒ wrr/wll 退化为等权 RR（历史行为不变）。
    route_w_.resize((size_t)n_, 1.0);
    for (int g = 0; g < n_; ++g)
      if (route_w_[g] <= 0.0) route_w_[g] = 1.0;
    wrr_acc_.assign((size_t)n_, 0.0);
    if (rr_dispatch) route_ = 1;  // mode 5 恒为等权 RR
    // §67：回填实现口径（off = channel，历史行为；on = 真实引擎式异步 H2D）。
    refill_direct_ = (std::getenv("FERRY_REFILL_DIRECT") != nullptr);
    max_blocks_ = wla_slab_cap(sp_);
    seg_ = (size_t)sp_.num_layers * sp_.hot_blocks * c4_;
    ngrp_ = sp_.prefix_group > 1 ? (R_ + sp_.prefix_group - 1) / sp_.prefix_group
                                 : R_;
    while ((int)node_of_.size() < n_) node_of_.push_back((int)node_of_.size());
    mengine_ = (mode_ >= 4) ? 2 : mode_;
    pull_steal_ = (mode_ == 2 || mode_ == 3 || mode_ == 6 || mode_ == 7);
    cost_filter_ = (mode_ == 3);
    // 控制器需要运行时在 S1/S2 之间开合 mvcc ⇒ mvcc 的"能力"由 CLI 决定，
    // 实际是否使用由 ctrl.want_mvcc() 每 tick 决定（见 steal_from）。
    mvcc_capable_ = pol_.mvcc;
    ctrl_on_ = pol_.ctrl.enable;
    lock_wide_ = pol_.lock_wide;
    mig_pipe_ = pol_.mig_pipe;
    mig_scope_ = pol_.mig_scope;
    stateful_ = (sp_.prefix_group > 1) ||
                (kv_ != WlaKvMode::Full && mengine_ != 0);
    // E 的 oracle miss_b：每步 miss 字节 = sel_blocks × L × c4 × (1−hit)
    // §68.8 关键修正：税拆成「系数 × miss 率」——
    //   tax = remain_avg × sel × miss_rate / cap1   （layers 与 c4 相消）
    // 系数构造时算定；**miss_rate 在运行期用实测观测刷新**（见 ctrl_loop）。原因：
    // trace_hit_rate 是"无限容量"命中率（实测 ≈0.93），而 hot/group 容量下真实
    // miss 率 ≈0.21 ⇒ 用 trace_hit 会把 tax 低估约 3×（标定 1.73 vs 实测 8.5–20）。
    // 构造时只能用静态命中率给出保守初值；**auto scope 的"是否搬 home"也必须在
    // 运行期用同一个 miss 率重判**（否则会自相矛盾：按 0.93 判"不搬 home"、
    // 却按 0.21 报税）。
    {
      const double remain_avg = 0.5 * (double)sp_.steps;
      pred_remain_avg_ = remain_avg;
      pred_miss_b_coef_ = (double)sp_.sel_blocks * (double)sp_.num_layers * c4_;
      pred_home_b_ = (double)max_blocks_ * (double)sp_.num_layers * c4_;
      pred_cap1_ = (double)wla_group_cap(sp_, 1);
      pred_tax_coef_hot_ =
          (pred_cap1_ > 0.0) ? (remain_avg * (double)sp_.sel_blocks / pred_cap1_)
                             : 0.0;
      refresh_pred_tax(1.0 - pol_.trace_hit_rate);
    }
    // §68.7 预测回填税（**无需先迁移即可算**，用于控制器的首次判据）：
    // 迁移一个请求后，若它的 home 仍在原节点，它剩余每步的 miss 都要跨网回原节点
    // 取 ⇒ 税/字节 = (期望剩余步数 × 每步 miss 字节) / 该请求热集字节。
    //   · hot （mig_scope=0）：home 不搬 ⇒ 税长期存在（实测 14–20，§55 报 10×）
    //   · home（mig_scope=1）：home 一次搬走 ⇒ 之后 miss 本地 ⇒ 税 = 0
    //   · auto（mig_scope=2）：按**引擎自己的 do_home 判据**判断（税预估 vs 一次性
    //     home 成本）；若判为不搬 home，就与 hot 同税
    // 为什么必须先验算而不能等实测：b_xfer 需要一次真实迁移才有样本，此时若回落到
    // b_cap 做"试探"，这一次试探就已经造成 ~50% 的亏损（§68.6 实测）；先验税让
    // 控制器在**第一次迁移之前**就算出"迁了不划算"。
    // 🔒 LRU 逐 (卡,组,层) 锁的开关。
    // 为什么 narrow 模式必须锁：narrow 允许不共享卡的两条迁移并发 ⇒ 同一张卡
    // 的 lru_ 可能被两个线程碰：
    //   · card v 的线程在 steal_from(v,…) 里 kv_handoff(v2, v) **写** lru_[v]
    //   · 另一 thief 在 emit_offsets(v) **读** lru_[v]
    // 此时 v 不在 tick 内 ⇒ in_tick_[v] 挡不住（它不是 tick，是 steal_from）。
    // wide 模式（=历史语义）全程持 steal_lock_，且"每张卡的 lru_ 只被它自己
    // 的线程碰"这条不变量成立（victim 出 tick、consumer 就是调用者）⇒ 无需锁。
    // mvcc 模式本就要求并发读写 LRU（victim 在途 tick）⇒ 也要锁。
    // 控制器可能在运行时把 mvcc 打开 ⇒ 按"能力"而非"当前值"决定是否加锁。
    lru_lock_ = !lock_wide_ || mvcc_capable_;
    trace_on_ = (std::getenv("FERRY_MN_TRACE") != nullptr);
    if (const char* ms = std::getenv("FERRY_MIG_SLEEP_US"))  // §72 诊断
      mig_sleep_us_ = std::max(0, std::atoi(ms));
    idx_cap_ = (size_t)kMigChunkReqs * sp_.num_layers * sp_.hot_blocks *
               sizeof(uint64_t);
    cap_off_ = idx_cap_ / sizeof(uint64_t);
    // §72 C3'：把 chunk 缩小以**激活述内流水**（`transfer()` 的 pipe 分支要求
    // `offs > cap_off_`；默认 cap_off_ = 4 请求，而实际偷取 ~1 请求 ⇒ 从不触发）。
    // FERRY_MIG_CHUNK_DIV=k ⇒ 每个请求的 KV 再拆成 k 块（offsets/chunk = L·hot/k）
    // ⇒ 一次偷取产生多 chunk、各 chunk 的往返相互重叠。默认 1（不拆）。
    if (const char* cd = std::getenv("FERRY_MIG_CHUNK_DIV")) {
      const int k = std::max(1, std::atoi(cd));
      const size_t off = std::max<size_t>(
          1, (size_t)sp_.num_layers * sp_.hot_blocks / (size_t)k);
      if (off < cap_off_) cap_off_ = off;  // 只允许缩小（staging 仍按 kMigChunkReqs 分配）
    }

    local_q_.resize(n_);
    next_step_.assign(R_, 0);
    home_node_.assign(R_, -1);
    done_ms_.assign(R_, 0.0);
    first_ms_.assign(R_, -1.0);  // 首步完成时刻（TPOT 起点；-1 = 未开始）
    per_gpu_done_.assign(n_, 0);
    grp_members_.assign((size_t)n_ * ngrp_, 0);
    in_tick_.assign(n_, false);
    done_ready_.assign(n_, false);
    pending_done_.resize(n_);
    tick_resident_.assign(n_, {});
    inflight_todo_.assign(n_, {});
    step_busy_.reset(new std::atomic<uint32_t>[R_]);
    for (int r = 0; r < R_; ++r) step_busy_[r].store(0);
    xfer_lock_.reset(new std::mutex[n_]);
    pend_.resize(n_);  // §54 每卡一条在途迁移槽
    // v34 MVCC：逐 (卡,组,层) 细粒度锁（mvcc 关闭时不加锁 = 零开销）
    kv_mtx_.reset(new std::mutex[(size_t)n_ * (size_t)ngrp_ * sp_.num_layers]);
    step_ema_g_.reset(new std::atomic<double>[n_]);
    for (int i = 0; i < n_; ++i) step_ema_g_[i].store(0.0);
    step_durs_.resize(n_);
    // 全卡 LRU
    lru_.resize(n_);
    for (int g = 0; g < n_; ++g) {
      auto& L = lru_[g];
      L.dq.assign(ngrp_, std::vector<std::deque<uint64_t>>(sp_.num_layers));
      L.st.assign(ngrp_,
                  std::vector<std::unordered_set<uint64_t>>(sp_.num_layers));
      L.members.reset(new std::atomic<int>[ngrp_]);
      for (int q = 0; q < ngrp_; ++q) L.members[q].store(0);
    }
    // 本地卡资源
    gp_.resize(n_);
    for (int g = 0; g < n_; ++g) {
      if (!local_[g]) continue;
      MnGpuLocal& u = gp_[g];
      u.g = g;
      u.dev = devs_[g];
      CUDA_CHECK(cudaSetDevice(u.dev));
      CUDA_CHECK(cudaMalloc(&u.cache, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMalloc(&u.out, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMemset(u.cache, 0, (size_t)R_ * seg_));
      CUDA_CHECK(cudaMemset(u.out, 0, (size_t)R_ * seg_));
      u.stage_cap = idx_cap_ + (size_t)kMigChunkReqs * seg_;
      CUDA_CHECK(cudaMalloc(&u.stage, u.stage_cap));
      CUDA_CHECK(cudaMallocHost(&u.h_idx, idx_cap_));
      u.h_io_cap = (size_t)kMigChunkReqs * seg_;
      CUDA_CHECK(cudaMallocHost(&u.h_io, u.h_io_cap));
      CUDA_CHECK(cudaStreamCreate(&u.cs));
      u.refill_ch.reset(new HostStagedChannel(u.dev, u.dev, 4, 4 << 20, 2));
      if (layer_cost_mb > 0.0) {
        cost_bytes_ = (size_t)(layer_cost_mb * 1048576.0);
        CUDA_CHECK(cudaMalloc(&u.cost, cost_bytes_));
        CUDA_CHECK(cudaMemset(u.cost, 0x5a, cost_bytes_));
      }
    }
    if (layer_cost_mb > 0.0) CUDA_CHECK(cudaMalloc(&cost_sink_, sizeof(float)));
    // §70：真 GEMM 口径（每卡一个；权重 buffer 复用 layer-cost buffer）
    if (gemm_on_) {
      gemm_.resize((size_t)n_);
      for (int g = 0; g < n_; ++g) {
        if (!local_[g]) continue;
        CUDA_CHECK(cudaSetDevice(devs_[g]));
        if (!gemm_[(size_t)g].init(devs_[g], cost_bytes_, gemm_k_, R_,
                                   gp_[g].cost, "co")) {
          gemm_on_ = false;
          break;
        }
      }
    }
    // 本地↔本地迁移通道
    mig_.resize(n_);
    for (int v = 0; v < n_; ++v) {
      mig_[v].resize(n_);
      for (int c = 0; c < n_; ++c)
        if (v != c && local_[v] && local_[c])
          mig_[v][c].reset(
              new HostStagedChannel(devs_[v], devs_[c], 4, 4 << 20, 2));
    }
    // host pinned slab（确定性重建；与 worker 逐字节相同）
    slab_bytes_ = (size_t)R_ * sp_.num_layers * max_blocks_ * c4_;
    CUDA_CHECK(cudaMallocHost(&slab_, slab_bytes_));
    fill_slab();
    // 运行时自适应控制器：外环以 period_ms 周期观测（只读本地状态）
    mctrl_.init(pol_.ctrl, n_, (double)max_blocks_ * (double)sp_.num_layers * c4_);
    mctrl_.seed_tax(pred_tax_);  // §68.7：先验税，使首次判据就扣税
    if (ctrl_on_) {
      ctrl_stop_.store(false);
      ctrl_th_ = std::thread([this] { ctrl_loop(); });
    }
    // build_schedule() 由 set_run_params() 调用（需要 skew/arrival/gap）
  }

  ~MnCoordinator() {
    ctrl_stop_.store(true);
    if (ctrl_th_.joinable()) ctrl_th_.join();
    moe_stop_.store(true);
    if (moe_th_.joinable()) moe_th_.join();
    if (moe_g_ >= 0 && moe_g_ < n_) {
      CUDA_CHECK(cudaSetDevice(devs_[moe_g_]));
      if (moe_dev_) { cudaFree(moe_dev_); moe_dev_ = nullptr; }
      if (moe_cs_) { cudaStreamDestroy(moe_cs_); moe_cs_ = nullptr; }
    }
    if (moe_host_) { cudaFreeHost(moe_host_); moe_host_ = nullptr; }
    for (int g = 0; g < n_; ++g) {
      if (!local_[g]) continue;
      CUDA_CHECK(cudaSetDevice(devs_[g]));
      MnGpuLocal& u = gp_[g];
      if (u.refill_ch) u.refill_ch->sync();
      if (u.cache) cudaFree(u.cache);
      if (u.out) cudaFree(u.out);
      if (u.stage) cudaFree(u.stage);
      if (u.cost) cudaFree(u.cost);
      if (u.cs) cudaStreamDestroy(u.cs);
      if (u.h_idx) cudaFreeHost(u.h_idx);
      if (u.h_io) cudaFreeHost(u.h_io);
    }
    if (cost_sink_) cudaFree(cost_sink_);
    for (auto& gs : gemm_) gs.destroy();
    if (slab_) cudaFreeHost(slab_);
  }

  void attach(std::unique_ptr<NodeLink> ctrl) { ctrl_ = std::move(ctrl); }
  // §52：迁移数据面独立链路（kScatter/kGatherData 走它）
  void attach_mig(std::unique_ptr<NodeLink> mig) { mig_link_ = std::move(mig); }
  // §52 诊断：两条链路的实际收发字节（验证路由是否生效）
  uint64_t ctrl_tx_bytes() const { return ctrl_ ? ctrl_->tx_bytes() : 0; }
  uint64_t ctrl_rx_bytes() const { return ctrl_ ? ctrl_->rx_bytes() : 0; }
  uint64_t mig_tx_bytes() const { return mig_link_ ? mig_link_->tx_bytes() : 0; }
  uint64_t mig_rx_bytes() const { return mig_link_ ? mig_link_->rx_bytes() : 0; }
  // §54：transfer() 次数与其中走流水（>1 chunk）的次数
  uint64_t mig_xfer_n() const { return mig_xfer_n_.load(); }
  uint64_t mig_pipe_xfer_n() const { return mig_pipe_xfer_n_.load(); }
  uint64_t mig_defer_n() const { return mig_defer_n_.load(); }

  // ── MoE expert offload 注入（同进程内的持续专家权重 H2D）──
  // 业务内生：8x7B 级 MoE 在 24GB 卡上必须把专家权重放 host、每步按需拉回。
  // 关键：它在**本进程内**发 H2D（共享本进程的 CUDA context 与 CE 队列）⇒ 与
  // refill 抢同一条 PCIe，而 **MPS（进程级工具）结构上无从插手** ⇒ 天然 MPS-proof。
  // g = 目标卡（本地卡下标）；mb = 每次拉取的专家权重体量；period_ms = 节流（0=打满）。
  void start_moe_offload(int g, double mb, double period_ms, double jitter_ms = 0.0) {
    moe_g_ = g;
    moe_mb_ = mb;
    moe_period_ms_ = period_ms;
    moe_jitter_ms_ = jitter_ms;
    if (mb <= 0.0 || g < 0 || g >= n_ || !local_[g]) return;
    const size_t bytes = (size_t)(mb * 1048576.0);
    CUDA_CHECK(cudaSetDevice(devs_[g]));
    CUDA_CHECK(cudaMalloc(&moe_dev_, bytes));
    CUDA_CHECK(cudaMallocHost(&moe_host_, bytes));
    std::memset(moe_host_, 0xA5, bytes);
    CUDA_CHECK(cudaStreamCreate(&moe_cs_));
    moe_stop_.store(false);
    moe_th_ = std::thread([this, bytes] { moe_loop(bytes); });
  }
  void print_moe_stats() const {
    if (moe_iter_.load() == 0) return;
    std::printf("  => [mn-moe] dev=%d %.0fMB iters=%llu H2D≈%.1fGB/s\n", moe_g_,
                moe_mb_, (unsigned long long)moe_iter_.load(), moe_gbs_.load());
  }
  void moe_loop(size_t bytes) {
    CUDA_CHECK(cudaSetDevice(devs_[moe_g_]));
    // 用 2MB 子块发拷贝：CE 队列呈细粒度平滑占用，避免单个大拷贝把 refill 卡住
    // （大块 + 与 tick 共振会造成"要么没事、要么锁死"的双峰）。
    const size_t chunk = std::min<size_t>(bytes, (size_t)(2u << 20));
    const double t0 = ms_now();
    uint64_t iters = 0;
    double moved = 0.0;
    while (!moe_stop_.load()) {
      const double a = ms_now();
      for (size_t off = 0; off < bytes; off += chunk) {
        const size_t nb = std::min(chunk, bytes - off);
        CUDA_CHECK(cudaMemcpyAsync((char*)moe_dev_ + off,
                                   (const char*)moe_host_ + off, nb,
                                   cudaMemcpyHostToDevice, moe_cs_));
      }
      CUDA_CHECK(cudaStreamSynchronize(moe_cs_));
      ++iters;
      moved += (double)bytes;
      moe_iter_.store(iters);
      const double secs = std::max(1e-6, (ms_now() - t0) / 1e3);
      moe_gbs_.store((moved / 1073741824.0) / secs);
      if (moe_period_ms_ > 0.0) {
        const double el = ms_now() - a;
        if (el < moe_period_ms_)
          std::this_thread::sleep_for(std::chrono::microseconds(
              (long)((moe_period_ms_ - el) * 1000.0)));
      }
      // 抖动：打散与引擎 tick 的相位共振（验证"灾难=相位锁定"而非 MPS 机制）
      if (moe_jitter_ms_ > 0.0) {
        const double j =
            moe_jitter_ms_ * (double)((iters * 2654435761ull) % 1000ull) / 1000.0;
        std::this_thread::sleep_for(
            std::chrono::microseconds((long)(j * 1000.0)));
      }
    }
  }

  // rx 线程调用：非阻塞（只投递 + notify）
  void on_frame(uint32_t type, const char* d, size_t n) {
    const double t_rx0 = ms_now();  // rx 线程占用诊断（§50 续）
    rx_frames_.fetch_add(1);
    rx_bytes_.fetch_add(n);
    switch (type) {
      case kOpDone: {
        // ack 帧到达时刻（用于拆"对端处理" vs "本端 rx 排队"）
        rx_ack_frames_.fetch_add(1);
        break;
      }
      default:
        break;
    }
    switch (type) {
      case kTickDone: {
        BufR r(d, n);
        TickDoneHdr h = r.pod<TickDoneHdr>();
        RemoteDone rd;
        rd.tick_ms = h.tick_ms;
        rd.refill_bytes = h.refill_bytes;
        rd.refill_events = h.refill_events;
        rd.exec.resize((size_t)std::max(0, h.n_exec));
        for (int i = 0; i < h.n_exec; ++i) rd.exec[i] = r.pod<int32_t>();
        {
          std::lock_guard<std::mutex> lk(mtx_);
          pending_done_[h.g] = std::move(rd);
          done_ready_[h.g] = true;
          in_tick_[h.g] = false;
        }
        cv_.notify_all();
        break;
      }
      case kGatherData: {
        BufR r(d, n);
        OffsHdr h = r.pod<OffsHdr>();
        OpBlob ob;
        ob.offs.resize(h.n_offs);
        for (uint32_t i = 0; i < h.n_offs; ++i) ob.offs[i] = r.u64();
        ob.blob.resize((size_t)h.blob_bytes);
        if (h.blob_bytes) r.raw(ob.blob.data(), (size_t)h.blob_bytes);
        {
          std::lock_guard<std::mutex> lk(op_mtx_);
          op_blobs_[h.op_id] = std::move(ob);
        }
        op_cv_.notify_all();
        break;
      }
      case kOpDone: {
        BufR r(d, n);
        OpDone od = r.pod<OpDone>();
        {
          std::lock_guard<std::mutex> lk(op_mtx_);
          op_done_set_.insert(od.op_id);
        }
        op_cv_.notify_all();
        break;
      }
      case kRefillResp: {
        BufR r(d, n);
        RefillRespHdr h = r.pod<RefillRespHdr>();
        rf_bytes_in_.fetch_add((uint64_t)h.bytes);
        std::vector<char> blob((size_t)h.bytes);
        if (h.bytes) r.raw(blob.data(), (size_t)h.bytes);
        {
          std::lock_guard<std::mutex> lk(rf_mtx_);
          rf_map_[h.id] = std::move(blob);
          rf_ready_ = true;
        }
        rf_cv_.notify_all();
        break;
      }
      default:
        break;
    }
    rx_busy_us_.fetch_add((uint64_t)((ms_now() - t_rx0) * 1e3));
  }

  // 发一大块 kHomeCopy（收端只回执、不落盘），返回 {实发字节, 端到端 ms}。
  // 用于：启动标定（测链路容量）与 S0 独立小块探针（运行期持续观测）。
  std::pair<size_t, double> send_bulk_once(size_t bytes, int timeout_ms = -1) {
    if (!ctrl_ || bytes == 0) return {0, 0.0};
    const uint64_t op_id = op_id_.fetch_add(1) + 1;
    const double t0 = ms_now();
    size_t sent = 0;
    for (size_t off = 0; off < bytes; off += (16u << 20)) {
      const size_t nb = std::min<size_t>(16u << 20, bytes - off);
      BufW w;
      HomeCopyHdr h{};
      h.op_id = op_id;
      h.bytes = (uint64_t)nb;
      h.req = -1;
      w.pod(h);
      w.raw(slab_ + off, nb);  // 内容无意义（收端丢弃），只用于计时
      send_ctrl(kHomeCopy, w);
      sent += nb;
    }
    if (!wait_op_done(op_id, timeout_ms)) return {0, 0.0};
    return {sent, ms_now() - t0};
  }

  // 启动标定：用 kHomeCopy（收端只回执、不落盘）发一大块，测**单向聚合带宽**。
  // 为什么不能用迁移样本：单 chunk 端到端时间含 RTT 与对端 memcpy，4MB 时
  // 固定开销占主导 ⇒ 实测 0.47GB/s，而链路有 2.5GB/s（差 5 倍）。若拿它做
  // "带宽够不够"的判定，控制器会永久锁在 S0。
  void calibrate_link() {
    if (!ctrl_on_ || !ctrl_) return;
    bool any_remote = false;
    for (int g = 0; g < n_; ++g)
      if (!local_[g]) any_remote = true;
    if (!any_remote) return;
    const size_t bytes = std::min<size_t>(64u << 20, slab_bytes_);
    if (bytes == 0) return;
    // 3 次取中位：loopback 下单次测量方差很大（同一配置 1.10~1.52GB/s），
    // 而取最小值会把控制器永久压进 S0（容量低于 b_low 门槛）。
    std::vector<double> bs;
    bs.reserve(3);
    for (int i = 0; i < 3; ++i) {
      const auto r = send_bulk_once(bytes);
      if (r.first > 0 && r.second > 0.0)
        bs.push_back(((double)r.first / mnc::kGB) / (r.second / 1e3));
    }
    if (bs.empty()) return;
    std::sort(bs.begin(), bs.end());
    mctrl_.seed_capacity_gbs(bs[bs.size() / 2]);
  }

  // S0 独立小块探针（§45）：控制器在隔离态请求一次探测，外环线程执行。
  // 关键：**不复用迁移路径** —— 不搬任何真实请求，因此不留远端回填税
  // （旧实现让"隔离态"仍迁移整批，实测 refill +38%~+76%）。
  // 超时保护：run() 结束（对端 shutdown）后外环可能仍在本轮探测 ⇒ 3s 放弃。
  void probe_link() {
    if (!ctrl_on_ || !ctrl_ || !ctrl_run_active_.load()) return;
    bool any_remote = false;
    for (int g = 0; g < n_; ++g)
      if (!local_[g]) any_remote = true;
    if (!any_remote) return;
    const size_t bytes = std::min<size_t>(
        (size_t)(pol_.ctrl.probe_mb * (1 << 20)), slab_bytes_);
    if (bytes == 0) return;
    const auto r = send_bulk_once(bytes, 3000);
    if (r.first > 0) mctrl_.on_probe(r.first, r.second);
  }

  MnStats run() {
    HostTimer ht;
    ht.tick();
    t0_ = std::chrono::steady_clock::now();
    ctrl_run_active_.store(true);  // 允许外环做 S0 探针
    calibrate_link();
    // 标定耗时不计入 makespan 与到达时刻基准 ⇒ 重新起表
    ht.tick();
    const double t0 = ht.toc_ms();
    t0_ = std::chrono::steady_clock::now();
    std::atomic<bool> stop_disp{false};
    std::thread disp([&] {
      while (!stop_disp.load()) {
        dispatch_cb(t0, ht);
        if (all_arrived()) break;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    std::vector<std::thread> execs;
    for (int g = 0; g < n_; ++g)
      execs.emplace_back([this, g, t0, &ht] {
        if (local_[g])
          local_loop(g, t0, ht);
        else
          remote_loop(g, t0, ht);
      });
    for (auto& t : execs) t.join();
    stop_disp.store(true);
    disp.join();
    ctrl_run_active_.store(false);  // 先关探测，再让对端退出（避免探测等回执挂死）
    if (ctrl_) ctrl_->send(kShutdown, nullptr, 0);

    MnStats st;
    st.n_gpus = n_;
    st.makespan_ms = ht.toc_ms() - t0;
    st.migrated_bytes = migrated_bytes_.load();
    st.steals = steals_.load();
    st.migrated_reqs = migrated_reqs_.load();
    st.refill_events = refill_events_.load();
    st.refill_bytes = refill_bytes_.load();
    st.throughput_steps = (double)R_ / (st.makespan_ms / 1000.0);
    st.ctrl_bytes = ctrl_tx_.load();
    st.mig_net_bytes = mig_net_bytes_.load();
    st.refill_net_bytes = refill_net_bytes_.load();
    st.mig_msgs = mig_msgs_.load();
    st.refill_reqs = refill_reqs_.load();
    st.steal_refused = steal_refused_.load();
    st.mvcc_inflight = mvcc_inflight_.load();
    st.mvcc_steps_ahead = mvcc_steps_ahead_.load();
    st.home_reqs = home_reqs_.load();
    st.home_bytes = home_bytes_.load();
    st.ctrl = mctrl_.stats();
    st.migseg_n = migseg_n_.load();
    st.migseg_bytes = migseg_bytes_.load();
    st.migseg_gather_ms = migseg_gather_us_.load() / 1e3;
    st.migseg_build_ms = migseg_build_us_.load() / 1e3;
    st.migseg_send_ms = migseg_send_us_.load() / 1e3;
    st.migseg_wait_ms = migseg_wait_us_.load() / 1e3;
    st.rx_frames = rx_frames_.load();
    st.rx_ack_frames = rx_ack_frames_.load();
    st.rx_bytes = rx_bytes_.load();
    st.rf_bytes_in = rf_bytes_in_.load();
    st.rx_busy_ms = rx_busy_us_.load() / 1e3;
    st.drain_arm = drain_arm_;
    st.drain_gpu = drain_gpu_;
    st.drain_dest = drain_dest_;
    st.drain_cross = drain_cross_hit_;
    st.drain_bw_gbs = drain_bw_gbs_;
    st.drain_deadline_ms = drain_deadline_ms_;
    st.drain_trigger_ms = drain_fired_.load() ? drain_trigger_ms_ : -1;
    st.drain_ms = drain_fired_.load() ? drain_vacant_ms_ : -1;
    st.drain_moved = drain_nmoved_;
    st.drain_bytes = drain_bytes_;
    st.drain_ship_reqs = drain_ship_reqs_;
    st.drain_drop_reqs = drain_drop_reqs_;
    st.drain_excl = drain_excl_;
    st.drain_shared = drain_shared_;
    st.drain_dead = drain_dead_;
    if (drain_fired_.load()) {
      auto tail_of = [&](const std::vector<int>& ids) {
        double m = -1;
        for (int r : ids) {
          if (r < 0 || r >= R_) continue;
          const double fin = done_ms_[r] > 0.0 ? done_ms_[r] : st.makespan_ms;
          m = std::max(m, fin - drain_trigger_ms_);
        }
        return m;
      };
      st.drain_moved_tail_ms = tail_of(drain_moved_ids_);
      st.drain_dest_tail_ms = tail_of(drain_dest_ids_);
      if (drain_deadline_ms_ > 0.0 && drain_vacant_ms_ >= 0.0)
        st.drain_deadline_met = drain_vacant_ms_ <= drain_deadline_ms_ ? 1 : 0;
    }
    {
      std::vector<double> all;
      for (auto& v : step_durs_) all.insert(all.end(), v.begin(), v.end());
      std::sort(all.begin(), all.end());
      if (!all.empty()) {
        st.p50_step_ms = all[all.size() / 2];
        st.p99_step_ms = all[(size_t)(0.99 * (all.size() - 1))];
      }
      const double mean = (double)R_ / n_;
      double var = 0;
      for (int g = 0; g < n_; ++g) {
        const double dd = (double)per_gpu_done_[g] - mean;
        var += dd * dd;
      }
      st.imbalance = std::sqrt(var / n_) / (mean > 0 ? mean : 1.0);
    }
    // 每请求 TPOT 分布（§68）：(完成 − 首步) / max(1, len−1)。
    // 路由只能优化吞吐（makespan）；慢节点上的长尾请求要靠 TPOT p99 才看得见。
    {
      std::vector<double> tp;
      tp.reserve((size_t)R_);
      for (int r = 0; r < R_; ++r) {
        const double f = first_ms_[r], d = done_ms_[r];
        const int len = wla_len_of(sp_, r);
        const double span = (f >= 0.0 && d > f) ? (d - f) : 0.0;
        tp.push_back(span / (double)std::max(1, len - 1));
      }
      std::sort(tp.begin(), tp.end());
      if (!tp.empty()) {
        st.tpot_p50_ms = tp[tp.size() / 2];
        st.tpot_p99_ms = tp[(size_t)(0.99 * (tp.size() - 1))];
        st.tpot_max_ms = tp.back();
        st.slo_x = slo_x_;
        const double thr =
            (slo_ms_ > 0.0) ? slo_ms_ : slo_x_ * st.tpot_p50_ms;
        if (thr > 0.0) {
          size_t ok = 0;
          for (double v : tp) ok += (v <= thr);
          st.slo_frac = (double)ok / (double)tp.size();
        }
      }
    }
    int bad = 0;
    for (int r = 0; r < R_; ++r)
      if (next_step_[r] != wla_len_of(sp_, r)) ++bad;
    if (bad)
      std::printf("  [mn-audit] step_mismatch=%d/%d\n", bad, R_);
    return st;
  }

 private:
  struct Req {
    int dest;
    double arrive_ms;
  };
  struct RemoteDone {
    double tick_ms = 0.0;
    uint64_t refill_bytes = 0, refill_events = 0;
    std::vector<int> exec;
  };
  struct OpBlob {
    std::vector<uint64_t> offs;
    std::vector<char> blob;
  };

  bool is_coord() const {
    for (int g = 0; g < n_; ++g)
      if (local_[g]) return g == 0;
    return false;
  }

  void fill_slab() {
    const size_t tb = std::min<size_t>(16 << 20, slab_bytes_);
    std::vector<__half> tile(tb / sizeof(__half));
    std::mt19937_64 rng(11);
    for (auto& v : tile)
      v = __float2half((float)((int)(rng() % 2000) - 1000) / 500.0f);
    for (size_t off = 0; off < slab_bytes_; off += tb)
      std::memcpy(slab_ + off, tile.data(), std::min(tb, slab_bytes_ - off));
  }

  // 请求归属与到达（与单进程版逐字同口径：rng(7)、grp 为单位、80/20）
  void build_schedule() {
    reqs_.resize(R_);
    arrive_ms_.resize(R_);
    std::mt19937_64 rng(7);
    double t = 0.0;
    std::vector<int> grp_dest(ngrp_, -1);
    for (int r = 0; r < R_; ++r) {
      const int grp = wla_grp(sp_, r);
      if (grp_dest[grp] < 0) {
        if (skew_ == "imbalanced") {
          const int half = std::max(1, n_ / 2);
          std::uniform_real_distribution<double> u(0.0, 1.0);
          int d = (u(rng) < 0.8) ? (int)(rng() % half)
                                 : half + (int)(rng() % std::max(1, n_ - half));
          grp_dest[grp] = std::min(d, n_ - 1);
        } else {
          grp_dest[grp] = grp % n_;
        }
      }
      reqs_[r].dest = grp_dest[grp];
      if (arrival_ == "bursty")
        t += (r % 16 == 0) ? 40.0 * gap_ms_ : 0.1 * gap_ms_;
      else
        t += gap_ms_;
      reqs_[r].arrive_ms = t;
      arrive_ms_[r] = t;
    }
  }

  // ── 记账 ──
  bool all_done() const { return completed_.load() == (size_t)R_; }
  bool all_arrived() const { return next_arrive_.load() == (size_t)R_; }
  double ms_now() const {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0_)
        .count();
  }
  double slow_mult(int g) const {
    if (slow_mult_.empty() || ms_now() < slow_at_ms_) return 1.0;
    return slow_mult_[g];
  }
  double capacity(int g) const {
    if (!speed_aware_) return 1.0;
    double sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < n_; ++i) {
      const double ti = step_ema_g_[i].load();
      if (ti > 0.0) { sum += ti; ++cnt; }
    }
    const double mine = step_ema_g_[g].load();
    if (cnt < n_ || sum <= 0.0 || mine <= 0.0) return 1.0;
    return mine / (sum / n_);
  }
  size_t fair_share(int g) const {
    const size_t ar = next_arrive_.load() - completed_.load();
    if (!speed_aware_) return (ar + (size_t)n_ - 1) / (size_t)n_;
    double cs = 0.0;
    for (int i = 0; i < n_; ++i) cs += capacity(i);
    const double mine = capacity(g);
    if (cs <= 0.0 || mine <= 0.0) return (ar + (size_t)n_ - 1) / (size_t)n_;
    return (size_t)std::ceil((double)ar * mine / cs);
  }
  void update_step_ema(int g, double tick_ms, size_t executed) {
    if (executed == 0) return;
    const double per = tick_ms / (double)executed;
    {  // 全局（E 的价值项输入：每请求步成本）
      const double prev = step_ms_ema_.load();
      step_ms_ema_.store(0.9 * prev + 0.1 * per);
    }
    // 每卡一份：存**吞吐**（请求/ms）——per-request 耗时在低占用时被固定
    // 成本稀释（与单进程版同口径，见其注释）
    const double thr = tick_ms > 0.0 ? (double)executed / tick_ms : 0.0;
    const double prev = step_ema_g_[g].load();
    step_ema_g_[g].store(prev > 0.0 ? 0.9 * prev + 0.1 * thr : thr);
  }
  size_t occ(int g) {
    std::lock_guard<std::mutex> lk(mtx_);
    return local_q_[g].size();
  }
  // 外环线程：周期采样（队列长度 + 每卡每请求步耗时）喂给控制器。
  // 只读，不参与任何决策执行 ⇒ 不影响正确性。
  void ctrl_loop() {
    const auto period = std::chrono::duration<double, std::milli>(
        pol_.ctrl.period_ms);
    std::vector<int> ql((size_t)n_, 0);
    std::vector<double> st((size_t)n_, 0.0);
    while (!ctrl_stop_.load()) {
      std::this_thread::sleep_for(period);
      if (ctrl_stop_.load()) break;
      // run() 尚未开始（等对端连接 / 已结束）：不推进状态机，避免把启动空转
      // 计入 S0 直方图与 warmup 周期。
      if (!ctrl_run_active_.load()) continue;
      {
        std::lock_guard<std::mutex> lk(mtx_);
        for (int g = 0; g < n_; ++g) ql[(size_t)g] = (int)local_q_[g].size();
      }
      for (int g = 0; g < n_; ++g) {
        const double thr = step_ema_g_[g].load();  // 请求/ms
        st[(size_t)g] = thr > 0.0 ? 1.0 / thr : 0.0;
      }
      // §68.7 回填税快照：tax = 迁移诱发的跨网回填字节 / 迁移字节。
      // 分子用既有的 refill_net_bytes_（被迁请求的远端 tick blob）——实测它在
      // 无迁移时恒为 0，故它整体就是"迁移诱发"的那部分；比值 ≈ 14–19（§55 报 10×）。
      // 分母用累计迁移字节。控制器据此把决策带宽折成 B_net = B_xfer/(1+tax)。
      // §68.8：先验税在运行期用**实测 miss 率**刷新（trace_hit 是无限容量口径，
      // 会把税低估 ~3×）；样本不足时保留构造时的保守值。auto scope 的
      // "是否搬 home" 也用同一个 miss 率重判，避免两个口径互相矛盾。
      {
        const uint64_t sel_n = obs_sel_.load(std::memory_order_relaxed);
        const uint64_t mis_n = obs_mis_.load(std::memory_order_relaxed);
        if (sel_n >= kObsWarmup)
          refresh_pred_tax((double)mis_n / (double)sel_n);
        mctrl_.seed_tax(pred_tax_);
      }
      mctrl_.on_tax(refill_net_bytes_.load(),
                    (uint64_t)migrated_bytes_.load());
      mctrl_.tick(ms_now(), ql, st);
      // S0 探针：控制器请求一次独立小块探测 ⇒ 本线程执行（不碰任何真实请求）。
      // 放在 tick 之后：tick 里才可能置位 probe_pending_。
      if (ctrl_ && ctrl_run_active_.load() && mctrl_.take_probe()) {
        probe_link();
      }
    }
  }
  void grp_member_add(int g, int q, int d) {
    grp_members_[(size_t)g * ngrp_ + q] += d;
  }
  void yield_steal_window() {
    if (!steal_pending_.load()) return;
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait_for(lk, std::chrono::milliseconds(2),
                 [&] { return !steal_pending_.load(); });
  }
  void send_ctrl(uint32_t type, const BufW& w) {
    // §52：迁移大 payload 帧走独立链路，打断与 tick 帧的队头阻塞
    NodeLink* l =
        (mn_is_mig_frame(type) && mig_link_) ? mig_link_.get() : ctrl_.get();
    if (!l) return;
    ctrl_tx_ += w.b.size();
    l->send(type, w.b.data(), w.b.size());
  }
  // FERRY_MN_TRACE=1：逐 tick / 每次窃取打一行到 stderr（定位挂死用）
  bool trace_on_ = false;  // ctor 里按 FERRY_MN_TRACE 置位
  void tr(const char* fmt, ...) {
    if (!trace_on_) return;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "[mn-trace %.1fms] ", ms_now());
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
  }

  // ── 分发 ──
  // ── 派发选卡（§68：--route 三档基线的唯一入口）──
  // route_: 0=home（历史：按 imbalanced/balanced 排程的预置 dest，缺省）
  //         1=rr（等权轮转） 2=wrr（静态加权轮转） 3=wll（加权最小负载）
  int pick_rr() { return (int)(rr_counter_++ % (size_t)n_); }
  // 加权最小负载：选 队列长度/权重 最小的卡（用运行中 local_q_，每到一个就更新）
  int pick_wll() {
    int best = 0;
    double bv = 0.0;
    for (int g = 0; g < n_; ++g) {
      const double v = ((double)local_q_[g].size() + 1.0) / route_w_[g];
      if (g == 0 || v < bv) { bv = v; best = g; }
    }
    return best;
  }
  int pick_dest(int r, bool iso_dispatch) {
    // 控制器隔离态（S0）没有迁移兜底 ⇒ 派发必须自己扛住均衡。
    // §68 证 wll（按已兑现的队列长度）严格优于 RR（§57 曾把 S0 回落 RR）
    // ⇒ S0 默认走 wll；`--ctrl-s0-route rr` 可复现 §57 的旧行为。
    if (iso_dispatch) return s0_wll_ ? pick_wll() : pick_rr();
    if (route_ == 0) return rr_ ? pick_rr() : reqs_[r].dest;
    if (route_ == 1) return pick_rr();
    if (route_ == 2) {  // 平滑加权轮转（nginx WRR）：w 越大派出越多
      double sum = 0.0;
      int best = 0;
      for (int g = 0; g < n_; ++g) {
        wrr_acc_[g] += route_w_[g];
        sum += route_w_[g];
        if (wrr_acc_[g] > wrr_acc_[best]) best = g;
      }
      wrr_acc_[best] -= sum;
      return best;
    }
    return pick_wll();
  }

  void dispatch_cb(double t0, HostTimer& ht) {
    const double now = ht.toc_ms() - t0;
    std::unique_lock<std::mutex> lk(mtx_);
    // 控制器隔离态（S0）⇒ 不改用 mode2 的 cost-aware 放置。
    // mode2 的放置假设"之后可以窃取迁移"，一旦禁迁（S0），请求会被搁浅在错卡上
    //（实测 refill +70%，595k vs RR 349k）。§57 曾回落 RR，§68 起改为 **wll**
    //（按已兑现队列长度，实测严格优于 RR）⇒ 控制器下限 = wll。
    // 快照一次即可（避免逐请求加锁；相位变化对已到达的一批请求无实质影响）。
    // §68：route_≠0 时按所选路由派发（"路由+Ferry" 臂），route_=0 保持历史语义。
    const bool iso_dispatch = ctrl_on_ && mctrl_.in_isolate();
    size_t i = next_arrive_.load();
    while (i < (size_t)R_ && reqs_[i].arrive_ms <= now) {
      const int dest = pick_dest((int)i, iso_dispatch);
      home_node_[i] = node_of_[dest];
      local_q_[dest].push_back((int)i);
      grp_member_add(dest, wla_grp(sp_, (int)i), +1);
      ++i;
    }
    next_arrive_.store(i);
    cv_.notify_all();
  }

  // ── LRU ──
  int cap_of(int g, int q) const {
    int cap = wla_group_cap(sp_,
                            sp_.cap_mode == 1 ? lru_[g].members[q].load() : 1);
    // 容量异构（§63/§65）：仅缩放 LRU 容量目标；物理槽位/落地 slab 不受影响
    // ⇒ 容量 < hot_blocks 时块更早被逐出 → 该卡命中率下降 → 回填更多 → 变慢。
    if (g >= 0 && g < (int)hot_scale_.size() && hot_scale_[g] != 1.0)
      cap = std::max(1, (int)std::llround((double)cap * hot_scale_[g]));
    return cap;
  }
  bool kv_touch(int g, int r, int l, uint64_t blk) {
    const int q = wla_grp(sp_, r);
    KvGuard kg(kv_lk(g, q, l));  // mvcc 关闭时为空操作
    auto& d = lru_[g].dq[q][l];
    auto& s = lru_[g].st[q][l];
    const bool hit = s.count(blk) > 0;
    if (hit) {
      for (auto it = d.begin(); it != d.end(); ++it)
        if (*it == blk) { d.erase(it); break; }
      d.push_back(blk);
    } else {
      const int cap = cap_of(g, q);
      while ((int)d.size() >= cap) { s.erase(d.front()); d.pop_front(); }
      d.push_back(blk);
      s.insert(blk);
    }
    return hit;
  }
  void grp_trim(int g, int q) {
    if (sp_.cap_mode != 1) return;
    const int cap = cap_of(g, q);
    for (int l = 0; l < sp_.num_layers; ++l) {
      KvGuard kg(kv_lk(g, q, l));
      auto& d = lru_[g].dq[q][l];
      auto& s = lru_[g].st[q][l];
      while ((int)d.size() > cap) { s.erase(d.front()); d.pop_front(); }
    }
  }
  void kv_handoff(int v, int c, int r) {
    const int q = wla_grp(sp_, r);
    for (int l = 0; l < sp_.num_layers; ++l) {
      KvGuard2 kg(kv_mtx_.get(), kv_idx(v, q, l), kv_idx(c, q, l), lru_lock_);
      lru_[c].dq[q][l] = lru_[v].dq[q][l];
      lru_[c].st[q][l] = lru_[v].st[q][l];
    }
  }
  bool is_remote(int g, int r) const {
    return home_node_[r] >= 0 && node_of_[g] != home_node_[r];
  }
  // 真多节点拓扑（有卡共节点）⇒ 分层窃取/远端税才有意义
  bool multi_node() const {
    for (int g = 1; g < n_; ++g)
      if (node_of_[g] != node_of_[0]) return true;
    return false;
  }
  bool same_node(int a, int b) const { return node_of_[a] == node_of_[b]; }
  void set_home_node(int r, int node) {
    if (r >= 0 && r < (int)home_node_.size()) home_node_[r] = node;
  }
  // ── v34 MVCC 细粒度锁 ──
  size_t kv_idx(int g, int q, int l) const {
    return ((size_t)g * (size_t)ngrp_ + (size_t)q) * (size_t)sp_.num_layers +
           (size_t)l;
  }
  std::mutex* kv_lk(int g, int q, int l) const {
    if (!lru_lock_) return nullptr;
    return &kv_mtx_[kv_idx(g, q, l)];
  }
  struct KvGuard {
    std::unique_lock<std::mutex> lk;
    explicit KvGuard(std::mutex* m) : lk() {
      if (m) lk = std::unique_lock<std::mutex>(*m);
    }
  };
  struct KvGuard2 {
    std::unique_lock<std::mutex> a, b;
    KvGuard2(std::mutex* base, size_t ia, size_t ib, bool on) : a(), b() {
      if (!on || base == nullptr) return;
      if (ia > ib) std::swap(ia, ib);
      a = std::unique_lock<std::mutex>(base[ia]);
      if (ib != ia) b = std::unique_lock<std::mutex>(base[ib]);
    }
  };
  // ── E 决策输入（与单进程版 est_remain / est_miss_b 同口径）──
  double est_remain(int r) const {
    int len;
    if (pol_.len_est == 1) len = sp_.steps;           // budget
    else if (pol_.len_est == 2) len = pol_.len_prior; // 先验中位
    else if (pol_.len_est == 3) {                     // quantile：完成样本 p50
      const int p50 = done_len_p50();
      len = (p50 > 0) ? std::max(p50, (int)next_step_[r]) : sp_.steps;
    } else len = wla_len_of(sp_, r);                  // oracle
    const int rem = len - (int)next_step_[r];
    return rem > 0 ? (double)rem : 0.0;
  }
  double est_miss_b() const {
    if (pol_.miss_est == 1) {
      const uint64_t sel = obs_sel_.load(std::memory_order_relaxed);
      const uint64_t mis = obs_mis_.load(std::memory_order_relaxed);
      if (sel >= kObsWarmup)
        return (double)sp_.sel_blocks * sp_.num_layers * c4_ *
               (1.0 - (double)mis / (double)sel);
      return (double)sp_.sel_blocks * sp_.num_layers * c4_ *
             (1.0 - pol_.miss_prior_hit);
    }
    return miss_b_per_step_;
  }
  // §68.8/§68.9 先验税刷新：把「系数 × miss 率」里的 miss 率换成**运行期实测**，
  // 并用同一个 miss 率重判 auto scope 是否该搬 home（构造时只有静态命中率可用，
  // 会出现"按 0.93 判不搬 home、却按 0.21 报税"的自相矛盾）。
  void refresh_pred_tax(double miss_rate) {
    miss_rate = miss_rate < 0.0 ? 0.0 : (miss_rate > 1.0 ? 1.0 : miss_rate);
    const double est_tax_b =
        pred_remain_avg_ * pred_miss_b_coef_ * miss_rate;
    const bool moves_home =
        (mig_scope_ == 1) || (mig_scope_ == 2 && est_tax_b > pred_home_b_);
    pred_tax_coef_ = moves_home ? 0.0 : pred_tax_coef_hot_;
    pred_tax_ = pred_tax_coef_ * miss_rate;
  }
  void obs_selects(uint64_t sel, uint64_t mis) {
    obs_sel_.fetch_add(sel, std::memory_order_relaxed);
    obs_mis_.fetch_add(mis, std::memory_order_relaxed);
  }
  void obs_done(int len) {
    std::lock_guard<std::mutex> lk(done_mu_);
    done_lens_.push_back(len);
  }
  int done_len_p50() const {
    std::lock_guard<std::mutex> lk(done_mu_);
    if (done_lens_.size() < 3) return 0;
    std::vector<int> v = done_lens_;
    auto it = v.begin() + (long)v.size() / 2;
    std::nth_element(v.begin(), it, v.end());
    return *it;
  }
  size_t kv_live(int g, int r) const {
    const int q = wla_grp(sp_, r);
    size_t tot = 0;
    for (int l = 0; l < sp_.num_layers; ++l) {
      KvGuard kg(kv_lk(g, q, l));
      tot += lru_[g].st[q][l].size();
    }
    return tot;
  }
  // E 的成本过滤：候选自队尾起（最近到达 = 剩余最多），取通过过滤的最长前缀。
  // 语义与单进程版 WlaStealPolicy+WlaMultiGpuCtx::cost_filter_ok 逐条同口径
  // （唯一的差异：网络是真的，所以"参照带宽"直接用 pol_.b_ref_gbs）。
  size_t cost_filter_ok(int g, int v, size_t take) {
    const double bw_eff =
        ((multi_node() && !same_node(v, g)) || pol_.b_local_gbs <= 0.0)
            ? pol_.b_ref_gbs
            : pol_.b_local_gbs;
    const double bw_ms_per_byte = 1e3 / (bw_eff * 1e9);
    const double step_ms = step_ms_ema_.load();
    size_t ok = 0;
    for (size_t j = 0; j < take; ++j) {
      const int r = local_q_[v][local_q_[v].size() - 1 - j];
      const double live_b = (double)kv_live(v, r) * (double)c4_;
      double cost_ms = pol_.cost_scale * live_b * bw_ms_per_byte +
                       kMigDeltaFixedMs;
      if (multi_node() && !same_node(v, g)) {
        const double tax_ms = est_remain(r) * est_miss_b() /
                              (pol_.b_ref_gbs * 1e9) * 1e3;
        const double cur_ms =
            (pol_.remote_tax && is_remote(g, r)) ? tax_ms : 0.0;
        double eff_ms = cur_ms;
        if (mig_scope_ != 0) {
          const double home_ms = (double)max_blocks_ *
                                 (double)sp_.num_layers * (double)c4_ /
                                 (pol_.b_ref_gbs * 1e9) * 1e3;
          eff_ms = (mig_scope_ == 1) ? home_ms : std::min(cur_ms, home_ms);
        }
        cost_ms += pol_.tax_legacy ? (eff_ms - cur_ms) : eff_ms;
      }
      const double value = est_remain(r) * step_ms;
      if (value >= pol_.margin * cost_ms)
        ++ok;
      else
        break;
    }
    return ok;
  }

  // ── tick 协议 ──
  std::vector<int> tick_begin(int g) { return tick_begin_ex(g, nullptr); }
  // §54：excl 里的请求"数据仍在落地"，本趟 tick 先持出（跳过），tick 后 drain。
  std::vector<int> tick_begin_ex(int g, const std::vector<int>* excl) {
    std::unique_lock<std::mutex> lk(mtx_);
    while (drain_pause_.load() == g) {
      lk.unlock();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      lk.lock();
    }
    in_tick_[g] = true;
    std::vector<int> res;
    res.reserve(local_q_[g].size());
    for (int r : local_q_[g]) {
      if (excl &&
          std::find(excl->begin(), excl->end(), r) != excl->end())
        continue;
      res.push_back(r);
    }
    tick_resident_[g] = res;
    inflight_todo_[g] = res;
    for (int r : res)
      if (step_busy_) step_busy_[r].fetch_or(1u << g, std::memory_order_release);
    return res;
  }
  bool step_busy(int r, int g) const {
    if (!step_busy_) return false;
    const uint32_t m = step_busy_[r].load(std::memory_order_acquire);
    return (m & ~(1u << g)) != 0;  // 排除自己那一位
  }
  void tick_end(int g, const std::vector<int>& resident,
                const std::vector<int>& executed, double now) {
    std::unique_lock<std::mutex> lk(mtx_);
    in_tick_[g] = false;
    for (int r : executed) {
      ++next_step_[r];
      if (next_step_[r] == 1) first_ms_[r] = now;  // TPOT 起点（§68）
    }
    for (int r : resident)
      if (step_busy_)
        step_busy_[r].fetch_and(~(1u << g), std::memory_order_acq_rel);
    tick_resident_[g].clear();
    inflight_todo_[g].clear();
    std::vector<int> trims;
    for (int r : resident) {
      auto& dq = local_q_[g];
      if (std::find(dq.begin(), dq.end(), r) == dq.end()) continue;
      if (next_step_[r] >= wla_len_of(sp_, r)) {
        obs_done(wla_len_of(sp_, r));  // 完成长度是可观测事件（quantile 用）
        for (auto it = dq.begin(); it != dq.end();) {
          if (*it == r) it = dq.erase(it);
          else ++it;
        }
        grp_member_add(g, wla_grp(sp_, r), -1);
        trims.push_back(wla_grp(sp_, r));
        done_ms_[r] = now;
        ++per_gpu_done_[g];
        completed_.fetch_add(1);
      }
    }
    // 兜底清扫：本卡队列里任何"已跑满长度"的请求都必须离队并计完成。
    // 为什么需要（2026-11-24 实测挂死）：远端卡的 tick 若 todo 为空（例如
    // 该请求的步已由别处记账），remove 循环原来只在 resident 内生效 ⇒
    // 一个已完成的请求会永久留在队列里，completed 永不到 R ⇒ 全机空转。
    // 只清扫"已满长度"的项，绝不改动未完成请求 ⇒ 不影响迁移/命中语义。
    {
      auto& dq = local_q_[g];
      for (auto it = dq.begin(); it != dq.end();) {
        const int r = *it;
        if (next_step_[r] >= wla_len_of(sp_, r)) {
          obs_done(wla_len_of(sp_, r));
          grp_member_add(g, wla_grp(sp_, r), -1);
          trims.push_back(wla_grp(sp_, r));
          done_ms_[r] = now;
          ++per_gpu_done_[g];
          completed_.fetch_add(1);
          it = dq.erase(it);
        } else {
          ++it;
        }
      }
    }
    std::sort(trims.begin(), trims.end());
    trims.erase(std::unique(trims.begin(), trims.end()), trims.end());
    for (int q : trims) grp_trim(g, q);
    cv_.notify_all();
  }
  void wait_arrival(int g) {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait_for(lk, std::chrono::microseconds(500),
                 [&] { return !local_q_[g].empty() || all_arrived(); });
  }

  // ── 本地 tick ──
  void attn_kernel(int g, int r, int l, double tick_slow) {
    MnGpuLocal& u = gp_[g];
    const int q = wla_grp(sp_, r);
    const int L = sp_.num_layers;
    const __half* src = reinterpret_cast<const __half*>(
        u.cache + (size_t)(q * L + l) * sp_.hot_blocks * c4_);
    __half* dst = reinterpret_cast<__half*>(
        u.out + (size_t)(q * L + l) * sp_.hot_blocks * c4_);
    const uint64_t ne = (size_t)sp_.hot_blocks * c4_ / sizeof(__half);
    const int iters = (int)std::llround((double)attn_iters_ * tick_slow);
    wla_attn_kernel<<<(int)((ne + 255) / 256), 256, 0, u.cs>>>(src, dst, ne,
                                                               iters);
    CUDA_CHECK_LAST();
  }

  void exec_step_local(int g, int r, int s, double tick_slow) {
    MnGpuLocal& u = gp_[g];
    const int L = sp_.num_layers, G = sp_.sel_blocks;
    const size_t base_ev = ((size_t)r * sp_.steps + s) * L * G;
    CUDA_CHECK(cudaSetDevice(u.dev));
    if (mengine_ == 0) {
      for (int l = 0; l < L; ++l) {
        for (int k = 0; k < G; ++k) {
          const MissEvent& e = tr_.events[base_ev + (size_t)l * G + k];
          CUDA_CHECK(cudaMemcpy(
              u.cache + wla_gslot_off(sp_, r, l, e.block_id),
              slab_ + wla_slab_off(sp_, r, l, e.block_id), c4_,
              cudaMemcpyHostToDevice));
          refill_events_.fetch_add(1);
          refill_bytes_.fetch_add(c4_);
        }
        attn_kernel(g, r, l, tick_slow);
      }
      return;
    }
    // C 引擎（mengine 2）：聚合本步 miss → 回填 → 逐层 attn
    std::vector<std::pair<int, uint64_t>> miss;  // (layer, block)
    miss.reserve((size_t)L * G);
    for (int l = 0; l < L; ++l)
      for (int k = 0; k < G; ++k) {
        const MissEvent& e = tr_.events[base_ev + (size_t)l * G + k];
        const bool m = stateful_ ? !kv_touch(g, r, l, e.block_id) : e.is_miss;
        if (m) miss.emplace_back(l, e.block_id);
      }
    obs_selects((uint64_t)L * G, (uint64_t)miss.size());  // window 命中率观测
    std::sort(miss.begin(), miss.end());
    miss.erase(std::unique(miss.begin(), miss.end()), miss.end());
    const int hot = sp_.hot_blocks;
    if (is_remote(g, r)) {
      // home 在远端：向 worker 要字节（真跨网），再逐 run H2D
      std::vector<RefillElem> elems(miss.size());
      for (size_t i = 0; i < miss.size(); ++i)
        elems[i] = RefillElem{r, miss[i].first, miss[i].second};
      const std::vector<char> blob = refill_fetch(elems);
      size_t bo = 0, i0 = 0;
      while (i0 < miss.size()) {
        const int l = miss[i0].first;
        const uint64_t b0 = miss[i0].second;
        size_t run = 1;
        while (i0 + run < miss.size() && miss[i0 + run].first == l &&
               miss[i0 + run].second == b0 + run)
          ++run;
        const size_t slot0 = (size_t)(b0 % (uint64_t)hot);
        if (slot0 + run <= (size_t)hot) {
          const size_t bk = run * c4_;
          CUDA_CHECK(cudaMemcpyAsync(u.cache + wla_gslot_off(sp_, r, l, b0),
                                     blob.data() + bo, bk,
                                     cudaMemcpyHostToDevice, u.cs));
          refill_bytes_.fetch_add(bk);
          refill_events_.fetch_add(run);
          i0 += run;
          bo += bk;
        } else {
          CUDA_CHECK(cudaMemcpyAsync(u.cache + wla_gslot_off(sp_, r, l, b0),
                                     blob.data() + bo, c4_,
                                     cudaMemcpyHostToDevice, u.cs));
          refill_bytes_.fetch_add(c4_);
          refill_events_.fetch_add(1);
          ++i0;
          bo += c4_;
        }
      }
    } else {
      HostStagedChannel* ch = u.refill_ch.get();
      // §67 代理（移植到多节点引擎）：FERRY_REFILL_DIRECT=1 走"真实引擎式"回填——
      //   slab_ 已是 pinned host（cudaMallocHost）⇒ 单次异步 H2D（去掉 channel 的
      //   冗余 H2H 腿与每笔 event 反压），且靠同流（u.cs）保序，**每步不再逐批 wait**。
      //   动机见 §66/§67：channel 的每笔 ~16µs 固定开销会让"容量异构"的 s 变成
      //   模拟器伪象；真机引擎是批量异步提交，故 s 必须在这个口径下标定。
      auto refill_copy = [&](const char* src, size_t nb, char* dst) {
        if (refill_direct_)
          CUDA_CHECK(
              cudaMemcpyAsync(dst, src, nb, cudaMemcpyHostToDevice, u.cs));
        else
          ch->submit(src, nb, dst);
      };
      size_t i0 = 0;
      while (i0 < miss.size()) {
        const double pending_mb =
            (double)(miss.size() - i0) * c4_ / (1 << 20);
        const double gmb = bpol_.choose_mb(pending_mb);
        const size_t take = std::min<size_t>(
            std::max<size_t>((size_t)(gmb * (1 << 20) / c4_), 1),
            miss.size() - i0);
        size_t kk = 0;
        while (kk < take) {
          const int l = miss[i0 + kk].first;
          const uint64_t b0 = miss[i0 + kk].second;
          size_t run = 1;
          while (kk + run < take && miss[i0 + kk + run].first == l &&
                 miss[i0 + kk + run].second == b0 + run)
            ++run;
          const size_t slot0 = (size_t)(b0 % (uint64_t)hot);
          if (slot0 + run <= (size_t)hot) {
            refill_copy(slab_ + wla_slab_off(sp_, r, l, b0), run * c4_,
                        u.cache + wla_gslot_off(sp_, r, l, b0));
            refill_bytes_.fetch_add(run * c4_);
          } else {
            for (size_t q = 0; q < run; ++q)
              refill_copy(slab_ + wla_slab_off(sp_, r, l, b0 + q), c4_,
                          u.cache + wla_gslot_off(sp_, r, l, b0 + q));
            refill_bytes_.fetch_add(run * c4_);
          }
          // refill_events 口径 = **回填的块数**（本地/远端车道一致；见头注释）
          refill_events_.fetch_add(run);
          kk += run;
        }
        if (!refill_direct_) ch->wait_last_arrival(u.cs);
        CUDA_CHECK(cudaSetDevice(u.dev));
        i0 += take;
      }
    }
    for (int l = 0; l < L; ++l) attn_kernel(g, r, l, tick_slow);
  }

  void local_loop(int g, double t0, HostTimer& ht) {
    CUDA_CHECK(cudaSetDevice(devs_[g]));
    double tick_slow = 1.0;
    uint64_t idle_spin = 0;
    while (true) {
      if (all_done()) { drain_pending(g); break; }  // §54 收尾落地
      yield_steal_window();
      // §54：上一条迁移若仍在飞，本趟 tick 持出其请求（数据未落地不能碰）。
      const std::vector<int>* excl = pend_[g].active ? &pend_[g].moved : nullptr;
      std::vector<int> resident = tick_begin_ex(g, excl);
      if (resident.empty()) {
        tick_end(g, resident, {}, ht.toc_ms() - t0);
        drain_pending(g);  // §54：无别的可 tick ⇒ 立即落地
        if (want_steal() && !pend_[g].active && steal_from(g, -1, steal_batch_) > 0)
          continue;
        if (!all_arrived()) { wait_arrival(g); continue; }
        if (++idle_spin > 20000) dump_stuck_once(g);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        continue;
      }
      idle_spin = 0;
      const double tt0 = ht.toc_ms() - t0;
      tick_slow = slow_mult(g);
      std::vector<int> executed;
      for (int r : resident) {
        const int s = next_step_[r];
        if (s >= wla_len_of(sp_, r)) continue;
        // v34：该请求这一步仍在别处的在途 tick 内 → 让过（原卡会记账）
        if (step_busy(r, g)) continue;
        exec_step_local(g, r, s, gemm_on_ ? 1.0 : tick_slow);
        executed.push_back(r);
      }
      CUDA_CHECK(cudaSetDevice(devs_[g]));
      // §70：真 GEMM 口径（优先）；否则回退旧的"独立权重读 kernel"。
      if (gemm_on_ && g < (int)gemm_.size() && gemm_[(size_t)g].on) {
        const int rep = std::max(1, (int)std::llround(tick_slow));
        const int batch = executed.empty() ? 1 : (int)executed.size();
        for (int l = 0; l < sp_.num_layers; ++l)
          gemm_[(size_t)g].run(gp_[g].cs, batch, rep);
      } else if (cost_bytes_ > 0 && gp_[g].cost) {
        const size_t n4 = cost_bytes_ / sizeof(uint4);
        const int loops =
            std::max(1, (int)std::llround((double)sp_.num_layers * tick_slow));
        wla_tick_cost_kernel<<<1024, 256, 0, gp_[g].cs>>>(
            reinterpret_cast<const uint4*>(gp_[g].cost), n4, loops, cost_sink_);
        CUDA_CHECK_LAST();
      }
      CUDA_CHECK(cudaStreamSynchronize(gp_[g].cs));
      const double tt1 = ht.toc_ms() - t0;
      tick_end(g, resident, executed, tt1);
      update_step_ema(g, tt1 - tt0, executed.size());
      note_drain(g, (int)executed.size());
      tr("local tick g=%d res=%zu exec=%zu t=%.1f", g, resident.size(),
         executed.size(), tt1);
      for (size_t i = 0; i < executed.size(); ++i)
        step_durs_[g].push_back(tt1 - tt0);
      drain_pending(g);  // §54：tick 与上一条迁移的传输重叠，tick 后才落地
      if (want_steal() && !all_done() && !pend_[g].active &&
          occ(g) < fair_share(g))
        steal_from(g, -1, steal_batch_);
    }
  }

  // ── 远端 tick ──
  void remote_loop(int g, double t0, HostTimer& ht) {
    uint64_t idle_spin = 0;
    while (true) {
      if (all_done()) { drain_pending(g); break; }  // §54 收尾落地
      yield_steal_window();
      // §54：上一条迁移若仍在飞，本趟 tick 持出其请求。
      const std::vector<int>* excl = pend_[g].active ? &pend_[g].moved : nullptr;
      std::vector<int> resident;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        while (drain_pause_.load() == g) {
          lk.unlock();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          lk.lock();
        }
        in_tick_[g] = true;
        resident.clear();
        for (int r : local_q_[g]) {
          if (excl && std::find(excl->begin(), excl->end(), r) != excl->end())
            continue;
          resident.push_back(r);
        }
        tick_resident_[g] = resident;
        inflight_todo_[g] = resident;
      }
      std::vector<int> todo;
      for (int r : resident)
        if (next_step_[r] < wla_len_of(sp_, r) && !step_busy(r, g))
          todo.push_back(r);
      {
        std::lock_guard<std::mutex> lk(mtx_);
        inflight_todo_[g] = todo;
        for (int r : todo)
          step_busy_[r].fetch_or(1u << g, std::memory_order_release);
      }
      if (todo.empty()) {
        // 仍走 tick_end：清 in_tick_/step_busy，并让兜底清扫清掉已完成项。
        // （原先这里手写清标志、跳过 tick_end ⇒ 已完成请求会永久滞留。）
        tick_end(g, resident, {}, ht.toc_ms() - t0);
        drain_pending(g);  // §54：无别的可 tick ⇒ 立即落地
        if (want_steal() && !pend_[g].active && steal_from(g, -1, steal_batch_) > 0)
          continue;
        if (!all_arrived()) {
          std::this_thread::sleep_for(std::chrono::microseconds(500));
          continue;
        }
        if (++idle_spin > 20000) dump_stuck_once(g);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        continue;
      }
      idle_spin = 0;
      const double tt0 = ht.toc_ms() - t0;
      const double tick_slow = slow_mult(g);
      BufW w = build_remote_tick(g, todo, tick_slow);
      {
        std::lock_guard<std::mutex> lk(mtx_);
        done_ready_[g] = false;
      }
      send_ctrl(kTickExec, w);
      tr("remote send g=%d todo=%zu", g, todo.size());
      RemoteDone rd;
      if (!wait_done(g, &rd)) break;
      const double tt1 = ht.toc_ms() - t0;
      tr("remote done g=%d exec=%zu", g, rd.exec.size());
      tick_end(g, resident, rd.exec, tt1);
      note_drain(g, (int)rd.exec.size());
      refill_events_.fetch_add(rd.refill_events);
      refill_bytes_.fetch_add((size_t)rd.refill_bytes);
      update_step_ema(g, rd.tick_ms, rd.exec.size());
      for (size_t i = 0; i < rd.exec.size(); ++i)
        step_durs_[g].push_back(rd.tick_ms);
      drain_pending(g);  // §54：tick 与上一条迁移的传输重叠，tick 后才落地
      if (want_steal() && !all_done() && !pend_[g].active &&
          occ(g) < fair_share(g))
        steal_from(g, -1, steal_batch_);
    }
  }

  bool wait_done(int g, RemoteDone* out) {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait(lk, [&] { return done_ready_[g] || all_done(); });
    if (!done_ready_[g]) return false;  // 全局已完成：本条不是有效回执
    *out = pending_done_[g];
    return true;
  }

  // 卡死诊断（一次性）：所有卡都空转却未完成时，把"请求到底在哪"打出来。
  // 只在真正卡死时触发（正常不会走到这里）。
  void dump_stuck_once(int g) {
    static std::atomic<bool> dumped{false};
    if (dumped.exchange(true)) return;
    std::lock_guard<std::mutex> lk(mtx_);
    std::fprintf(stderr,
                 "\n[mn-STUCK] g=%d completed=%zu/%d arrived=%zu | 各卡 local_q:",
                 g, completed_.load(), R_, next_arrive_.load());
    for (int i = 0; i < n_; ++i)
      std::fprintf(stderr, " %d:%zu", i, local_q_[i].size());
    std::fprintf(stderr, "\n  in_tick:");
    for (int i = 0; i < n_; ++i) std::fprintf(stderr, " %d:%d", i, (int)in_tick_[i]);
    std::fprintf(stderr, "\n  未完成请求(r:step/len@card):");
    int shown = 0;
    for (int r = 0; r < R_; ++r) {
      if (next_step_[r] >= wla_len_of(sp_, r)) continue;
      int card = -1;
      for (int i = 0; i < n_ && card < 0; ++i)
        if (std::find(local_q_[i].begin(), local_q_[i].end(), r) !=
            local_q_[i].end())
          card = i;
      std::fprintf(stderr, " r%d:%d/%d@%d(busy=%u)", r, next_step_[r],
                   wla_len_of(sp_, r), card,
                   step_busy_ ? step_busy_[r].load() : 0u);
      if (++shown >= 40) { std::fprintf(stderr, " …"); break; }
    }
    std::fprintf(stderr, "\n  队列实际内容(r:step/len,busy,tickRes):");
    for (int i = 0; i < n_; ++i)
      for (int r : local_q_[i])
        std::fprintf(stderr, " q%d:r%d=%d/%d busy=%u inTickRes=%d", i, r,
                     next_step_[r], wla_len_of(sp_, r),
                     step_busy_ ? step_busy_[r].load() : 0u,
                     (int)(std::find(tick_resident_[i].begin(),
                                     tick_resident_[i].end(), r) !=
                           tick_resident_[i].end()));
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
  }

  // 构造远端卡的 TickExec（含回填字节）。命中判定在这里发生（LRU 在本进程）。
  BufW build_remote_tick(int g, const std::vector<int>& todo,
                         double tick_slow) {
    const int L = sp_.num_layers, G = sp_.sel_blocks;
    const int hot = sp_.hot_blocks;
    struct Item {
      int r, s;
      std::vector<std::array<uint32_t, 2>> br;
      std::vector<std::array<uint64_t, 3>> sr;
      std::vector<char> blob;
    };
    std::vector<Item> items;
    for (int r : todo) {
      const int s = next_step_[r];
      Item it;
      it.r = r;
      it.s = s;
      const size_t base_ev = ((size_t)r * sp_.steps + s) * L * G;
      std::vector<std::pair<int, uint64_t>> miss;  // (layer, block)
      if (mengine_ == 0) {
        // A 引擎：**全部被选中块**逐块同步回填（不去重、不合并 run）——
        // 与 exec_step_local 的 mengine==0 分支逐字同口径。A 模式无迁移
        // ⇒ 不存在远端 home ⇒ 恒走 slab 车道。
        for (int l = 0; l < L; ++l)
          for (int k = 0; k < G; ++k) {
            const MissEvent& e = tr_.events[base_ev + (size_t)l * G + k];
            it.sr.push_back({(uint64_t)(wla_gslot_off(sp_, r, l, e.block_id) / c4_),
                             1, (uint64_t)wla_slab_off(sp_, r, l, e.block_id)});
          }
        // 账由 worker 在 TickDone 里报（这里不计数，否则双计）
        items.push_back(std::move(it));
        continue;
      }
      for (int l = 0; l < L; ++l)
        for (int k = 0; k < G; ++k) {
          const MissEvent& e = tr_.events[base_ev + (size_t)l * G + k];
          const bool m = stateful_ ? !kv_touch(g, r, l, e.block_id) : e.is_miss;
          if (m) miss.emplace_back(l, e.block_id);
        }
      obs_selects((uint64_t)L * G, (uint64_t)miss.size());
      std::sort(miss.begin(), miss.end());
      miss.erase(std::unique(miss.begin(), miss.end()), miss.end());
      const bool blob_lane = is_remote(g, r);
      size_t i0 = 0;
      while (i0 < miss.size()) {
        const int l = miss[i0].first;
        const uint64_t b0 = miss[i0].second;
        size_t run = 1;
        while (i0 + run < miss.size() && miss[i0 + run].first == l &&
               miss[i0 + run].second == b0 + run)
          ++run;
        const size_t slot0 = (size_t)(b0 % (uint64_t)hot);
        const size_t nrun = (slot0 + run <= (size_t)hot) ? run : 1;
        const uint32_t dst_c4 =
            (uint32_t)(wla_gslot_off(sp_, r, l, b0) / c4_);
        if (blob_lane) {
          it.br.push_back({dst_c4, (uint32_t)nrun});
          const size_t bk = nrun * c4_;
          const size_t old = it.blob.size();
          it.blob.resize(old + bk);
          for (size_t q = 0; q < nrun; ++q)
            std::memcpy(it.blob.data() + old + q * c4_,
                        slab_ + wla_slab_off(sp_, r, l, b0 + q), c4_);
        } else {
          it.sr.push_back({(uint64_t)dst_c4, (uint64_t)nrun,
                           (uint64_t)wla_slab_off(sp_, r, l, b0)});
        }
        i0 += nrun;
      }
      items.push_back(std::move(it));
    }
    uint64_t blob_total = 0;
    for (auto& it : items) blob_total += it.blob.size();
    BufW w;
    TickExecHdr h{};
    h.g = g;
    h.attn_iters = attn_iters_;
    h.loops = cost_bytes_ > 0
                  ? std::max(1, (int)std::llround((double)sp_.num_layers *
                                                  tick_slow))
                  : 0;
    h.n_req = (int32_t)items.size();
    h.tick_slow = tick_slow;
    h.blob_bytes = blob_total;
    w.pod(h);
    for (auto& it : items) {
      ReqExec re{};
      re.r = it.r;
      re.s = it.s;
      re.n_blob = (int32_t)it.br.size();
      re.n_slab = (int32_t)it.sr.size();
      w.pod(re);
    }
    for (auto& it : items) {
      for (auto& a : it.br) { w.u32(a[0]); w.u32(a[1]); }
      for (auto& a : it.sr) { w.u32((uint32_t)a[0]); w.u32((uint32_t)a[1]); w.u64(a[2]); }
    }
    for (auto& it : items)
      if (!it.blob.empty()) w.raw(it.blob.data(), it.blob.size());
    if (blob_total) refill_net_bytes_.fetch_add(blob_total);
    return w;
  }

  // ── 远端回填（case c：home 在 worker 节点）──
  // 用 id 配对：并发的本地卡可能同时在等各自的回填，单槽会串味。
  std::vector<char> refill_fetch(const std::vector<RefillElem>& elems) {
    if (elems.empty()) return {};
    const uint64_t id = rf_id_.fetch_add(1) + 1;
    BufW w;
    RefillHdr h{};
    h.id = id;
    h.n = (uint32_t)elems.size();
    w.pod(h);
    for (auto& e : elems) w.pod(e);
    refill_reqs_.fetch_add(1);
    refill_net_bytes_.fetch_add((uint64_t)elems.size() * c4_);
    {
      std::lock_guard<std::mutex> lk(rf_mtx_);
      rf_ready_ = false;
    }
    send_ctrl(kRefillReq, w);
    std::unique_lock<std::mutex> lk(rf_mtx_);
    rf_cv_.wait(lk, [&] { return rf_map_.count(id) > 0; });
    std::vector<char> out = std::move(rf_map_[id]);
    rf_map_.erase(id);
    // 清场开始后，跨节点回填和清场搬运走同一条被限速的管道。
    if (drain_fired_.load(std::memory_order_relaxed) && drain_bw_gbs_ > 0.0)
      pace_account((size_t)elems.size() * c4_);
    return out;
  }

  // ── 迁移 ──
  std::vector<uint64_t> emit_offsets(int v, const std::vector<int>& moved) {
    std::vector<uint64_t> out;
    for (int r : moved) {
      const int q = wla_grp(sp_, r);
      for (int l = 0; l < sp_.num_layers; ++l) {
        KvGuard kg(kv_lk(v, q, l));  // mvcc：与 victim 在途 tick 的 kv_touch 互斥
        for (uint64_t blk : lru_[v].st[q][l])
          out.push_back((uint64_t)wla_gslot_off(sp_, r, l, blk));
      }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

  // op id 配对（并发迁移：不同卡对的多条迁移会同时在飞）
  // timeout_ms < 0 = 无限等待；>=0 时超时返回 false（探测用，防对端退出后挂死）。
  bool wait_op_done(uint64_t op_id, int timeout_ms = -1) {
    std::unique_lock<std::mutex> lk(op_mtx_);
    auto pred = [&] { return op_done_set_.count(op_id) > 0; };
    if (timeout_ms < 0) {
      op_cv_.wait(lk, pred);
    } else if (!op_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                pred)) {
      return false;
    }
    op_done_set_.erase(op_id);
    return true;
  }
  OpBlob wait_op_blob(uint64_t op_id) {
    std::unique_lock<std::mutex> lk(op_mtx_);
    op_cv_.wait(lk, [&] { return op_blobs_.count(op_id) > 0; });
    OpBlob out = std::move(op_blobs_[op_id]);
    op_blobs_.erase(op_id);
    return out;
  }

  // §54 传输拆分：issue = 只发不等（可整批流水）；await = 等待并完成落地。
  // 调用方须持 v/g 的传输租约。四情形分派：case(1) 进程内无对端，issue 内做完全部。
  void issue_chunk(int v, int g, const std::vector<uint64_t>& offs, size_t base,
                   size_t ns, uint64_t op_id, double* tx_out, uint64_t* g_us,
                   uint64_t* b_us, uint64_t* s_us) {
    const bool lv = local_[v], lg = local_[g];
    const size_t words = c4_ / sizeof(uint4);
    const size_t bk = ns * c4_;
    *tx_out = ms_now();
    *g_us = 0;
    *b_us = 0;
    *s_us = 0;
    if (lv && lg) {
      // (1) 进程内：gather → 通道 → scatter（无对端，全部在此完成）
      MnGpuLocal& uv = gp_[v];
      MnGpuLocal& ug = gp_[g];
      std::memcpy(uv.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(uv.dev));
      CUDA_CHECK(cudaMemcpyAsync(uv.stage, uv.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, uv.cs));
      wla_slot_gather_kernel<<<(int)ns, 256, 0, uv.cs>>>(
          uv.cache, uv.stage + idx_cap_,
          reinterpret_cast<const uint64_t*>(uv.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(uv.cs));
      mig_[v][g]->submit(uv.stage + idx_cap_, bk, ug.stage + idx_cap_);
      mig_[v][g]->sync();
      std::memcpy(ug.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(ug.dev));
      CUDA_CHECK(cudaMemcpyAsync(ug.stage, ug.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, ug.cs));
      wla_slot_scatter_kernel<<<(int)ns, 256, 0, ug.cs>>>(
          ug.stage + idx_cap_, ug.cache,
          reinterpret_cast<const uint64_t*>(ug.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(ug.cs));
      *tx_out = ms_now();
    } else if (!lv && !lg) {
      // (2) B→B：worker 内部搬（零网络）
      BufW w;
      OffsHdr h{};
      h.op_id = op_id; h.victim_gpu = v; h.consumer_gpu = g;
      h.n_offs = (uint32_t)ns;
      w.pod(h);
      for (size_t i = 0; i < ns; ++i) w.u64(offs[base + i]);
      mig_msgs_.fetch_add(1);
      send_ctrl(kMigLocal, w);
      *tx_out = ms_now();
    } else if (lv && !lg) {
      // (3) A→B：本地 gather → 真过网 → B 散射
      const double ts0 = ms_now();
      MnGpuLocal& uv = gp_[v];
      std::memcpy(uv.h_idx, offs.data() + base, ns * sizeof(uint64_t));
      CUDA_CHECK(cudaSetDevice(uv.dev));
      CUDA_CHECK(cudaMemcpyAsync(uv.stage, uv.h_idx, ns * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice, uv.cs));
      wla_slot_gather_kernel<<<(int)ns, 256, 0, uv.cs>>>(
          uv.cache, uv.stage + idx_cap_,
          reinterpret_cast<const uint64_t*>(uv.stage), (int)ns, (int)words);
      CUDA_CHECK_LAST();
      CUDA_CHECK(cudaStreamSynchronize(uv.cs));
      CUDA_CHECK(cudaMemcpyAsync(uv.h_io, uv.stage + idx_cap_, bk,
                                 cudaMemcpyDeviceToHost, uv.cs));
      CUDA_CHECK(cudaStreamSynchronize(uv.cs));
      const double ts1 = ms_now();
      BufW w;
      OffsHdr h{};
      h.op_id = op_id; h.victim_gpu = v; h.consumer_gpu = g;
      h.n_offs = (uint32_t)ns; h.blob_bytes = (uint64_t)bk;
      w.pod(h);
      for (size_t i = 0; i < ns; ++i) w.u64(offs[base + i]);
      w.raw(uv.h_io, bk);
      const double ts2 = ms_now();
      mig_net_bytes_.fetch_add(bk);
      mig_msgs_.fetch_add(1);
      send_ctrl(kScatter, w);
      *tx_out = ms_now();
      *g_us = (uint64_t)((ts1 - ts0) * 1e3);
      *b_us = (uint64_t)((ts2 - ts1) * 1e3);
      *s_us = (uint64_t)((*tx_out - ts2) * 1e3);
    } else {
      // (4) B→A：只发 kGather（数据由对端 gather 后回传）
      BufW w;
      OffsHdr h{};
      h.op_id = op_id; h.victim_gpu = v; h.consumer_gpu = g;
      h.n_offs = (uint32_t)ns;
      w.pod(h);
      for (size_t i = 0; i < ns; ++i) w.u64(offs[base + i]);
      mig_msgs_.fetch_add(1);
      send_ctrl(kGather, w);
      *tx_out = ms_now();
    }
    // §72 诊断：固定迁移字节、只在跨节点「发出→等待回执」之间注入额外延迟，
    // 用于判定迁移成本是"延迟受限"（makespan 随延迟变差）还是"字节受限"（不变）。
    if (mig_sleep_us_ > 0 && !(lv && lg))
      std::this_thread::sleep_for(std::chrono::microseconds(mig_sleep_us_));
  }

  void await_chunk(int v, int g, const std::vector<uint64_t>& offs, size_t base,
                   size_t ns, uint64_t op_id, uint64_t bk, double tx,
                   uint64_t g_us, uint64_t b_us, uint64_t s_us) {
    const bool lv = local_[v], lg = local_[g];
    const double us = 1e3;
    if (lv && lg) return;  // 进程内已在 issue 完成
    if (!lv && !lg) {
      wait_op_done(op_id);
      const double t = ms_now();
      migseg_n_.fetch_add(1);
      migseg_bytes_.fetch_add(bk);
      migseg_wait_us_.fetch_add((uint64_t)((t - tx) * us));
      if (ctrl_on_) mctrl_.on_xfer(bk, t - tx, true);
      mctrl_.on_landed(bk);
      return;
    }
    if (lv && !lg) {
      wait_op_done(op_id);
      const double t = ms_now();
      migseg_n_.fetch_add(1);
      migseg_bytes_.fetch_add(bk);
      migseg_gather_us_.fetch_add(g_us);
      migseg_build_us_.fetch_add(b_us);
      migseg_send_us_.fetch_add(s_us);
      migseg_wait_us_.fetch_add((uint64_t)((t - tx) * us));
      // 控制器观测量：端到端（发出→对端落地回执）
      if (ctrl_on_) mctrl_.on_xfer(bk, t - tx, true);
      mctrl_.on_landed(bk);
      return;
    }
    // (4) B→A：等 blob（含对端 gather + 过网）→ 本地散射
    const size_t words = c4_ / sizeof(uint4);
    const OpBlob ob = wait_op_blob(op_id);
    const double t2 = ms_now();
    mig_net_bytes_.fetch_add((uint64_t)ob.blob.size());
    if (ctrl_on_) mctrl_.on_xfer((uint64_t)ob.blob.size(), t2 - tx, true);
    mctrl_.on_landed((uint64_t)ob.blob.size());
    MnGpuLocal& ug = gp_[g];
    CUDA_CHECK(cudaSetDevice(ug.dev));
    std::memcpy(ug.h_idx, offs.data() + base, ns * sizeof(uint64_t));
    CUDA_CHECK(cudaMemcpyAsync(ug.stage, ug.h_idx, ns * sizeof(uint64_t),
                               cudaMemcpyHostToDevice, ug.cs));
    CUDA_CHECK(cudaMemcpyAsync(ug.stage + idx_cap_, ob.blob.data(),
                               ob.blob.size(), cudaMemcpyHostToDevice, ug.cs));
    wla_slot_scatter_kernel<<<(int)ns, 256, 0, ug.cs>>>(
        ug.stage + idx_cap_, ug.cache,
        reinterpret_cast<const uint64_t*>(ug.stage), (int)ns, (int)words);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaStreamSynchronize(ug.cs));
    const double t3 = ms_now();
    migseg_n_.fetch_add(1);
    migseg_bytes_.fetch_add((uint64_t)ob.blob.size());
    migseg_send_us_.fetch_add(s_us);
    migseg_wait_us_.fetch_add((uint64_t)((t2 - tx) * us));
    migseg_gather_us_.fetch_add((uint64_t)((t3 - t2) * us));
  }

  // 一段偏移的一次搬运（同步版：issue + await）。调用方须持 v/g 的传输租约。
  void transfer_chunk(int v, int g, const std::vector<uint64_t>& offs,
                      size_t base, size_t ns, uint64_t op_id) {
    double tx;
    uint64_t gu, bu, su;
    issue_chunk(v, g, offs, base, ns, op_id, &tx, &gu, &bu, &su);
    await_chunk(v, g, offs, base, ns, op_id, ns * c4_, tx, gu, bu, su);
  }

  // home 迁移：把某请求整条上下文的 host 副本搬到消费节点（真流量，收端丢）
  void transfer_home(int g, int r, uint64_t op_id) {
    const size_t home_b = (size_t)max_blocks_ * sp_.num_layers * c4_;
    if (local_[g]) return;  // 同节点：host 副本本来就在本地，零网络
    const double tx0 = ms_now();
    // 分块发（单帧跨度受限；这里按 16MB 切）
    const size_t chunk = std::min<size_t>(16u << 20, home_b);
    for (size_t off = 0; off < home_b; off += chunk) {
      const size_t nb = std::min(chunk, home_b - off);
      BufW w;
      HomeCopyHdr h{};
      h.op_id = op_id;
      h.bytes = (uint64_t)nb;
      h.req = r;
      w.pod(h);
      w.raw(slab_ + (off % slab_bytes_), nb);  // 内容是确定性重建的副本
      mig_net_bytes_.fetch_add(nb);
      send_ctrl(kHomeCopy, w);
    }
    wait_op_done(op_id);
    // home 复制走独立通路（不进令牌桶），但它是真实跨节点大块流量 ⇒
    // 作为 B_eff 样本（不碰在途积压账）。
    if (ctrl_on_) mctrl_.on_xfer(home_b, ms_now() - tx0, true);
  }

  // ── §54 跨 steal 流水：一次迁移"已发出、尚未落地"的状态 ──
  struct PendMig {
    bool active = false;
    int v = -1;
    std::vector<int> moved;               // 正在落地的请求（本卡 tick 需持出）
    std::vector<uint64_t> offs;           // case(4) 本地 scatter 需要
    std::vector<size_t> bases, nss;
    std::vector<uint64_t> ids, bks;
    std::vector<double> txs;
    std::vector<uint64_t> gus, bus, sus;
    std::mutex* la = nullptr;             // 传输租约（延迟到落地时释放）
    std::mutex* lb = nullptr;
  };
  // 把 g 的上一条（已发出的）迁移落地并释放租约。g 自己的线程调用。
  void drain_pending(int g) {
    PendMig& pm = pend_[g];
    if (!pm.active) return;
    const int v = pm.v;
    for (size_t k = 0; k < pm.ids.size(); ++k)
      await_chunk(v, g, pm.offs, pm.bases[k], pm.nss[k], pm.ids[k], pm.bks[k],
                  pm.txs[k], pm.gus[k], pm.bus[k], pm.sus[k]);
    if (pm.la) pm.la->unlock();
    if (pm.lb) pm.lb->unlock();
    pm.active = false;
    pm.la = pm.lb = nullptr;
    pm.moved.clear();
    pm.offs.clear();
    pm.ids.clear();
    pm.bks.clear();
    pm.bases.clear();
    pm.nss.clear();
    pm.txs.clear();
    pm.gus.clear();
    pm.bus.clear();
    pm.sus.clear();
  }

  // 一段偏移的搬运。§54：整批多 chunk 时先把全部 chunk **发出**再统一等待，
  // 让各 chunk 的往返延迟相互重叠（原来是"发一条等一条"，延迟直接相加）。
  size_t transfer(int v, int g, const std::vector<uint64_t>& offs) {
    size_t bytes = 0;
    mig_xfer_n_.fetch_add(1);
    const bool pipe = mig_pipe_ && !(local_[v] && local_[g]) &&
                      offs.size() > cap_off_;  // 单 chunk / 进程内无流水可言
    if (pipe) {
      mig_pipe_xfer_n_.fetch_add(1);
      struct Job {
        size_t base, ns;
        uint64_t op_id, bk;
        double tx;
        uint64_t gu, bu, su;
      };
      std::vector<Job> jobs;
      for (size_t base = 0; base < offs.size(); base += cap_off_) {
        const size_t ns = std::min(cap_off_, offs.size() - base);
        Job j{};
        j.base = base;
        j.ns = ns;
        j.bk = ns * c4_;
        j.op_id = op_id_.fetch_add(1) + 1;
        issue_chunk(v, g, offs, base, ns, j.op_id, &j.tx, &j.gu, &j.bu, &j.su);
        jobs.push_back(j);
        bytes += j.bk;
      }
      for (const Job& j : jobs)
        await_chunk(v, g, offs, j.base, j.ns, j.op_id, j.bk, j.tx, j.gu, j.bu,
                    j.su);
      return bytes;
    }
    for (size_t base = 0; base < offs.size(); base += cap_off_) {
      const size_t ns = std::min(cap_off_, offs.size() - base);
      const uint64_t op_id = op_id_.fetch_add(1) + 1;
      transfer_chunk(v, g, offs, base, ns, op_id);
      bytes += ns * c4_;
    }
    return bytes;
  }

  // ── 被动清场 ──
  // 触发是外部的：victim 卡累计执行步数达到 drain_at 后，必须把驻留请求清走。
  // 不走负载均衡窃取。四个臂只差「清场时哪些块离开这张卡」：
  //   recompute  请求改挂到对端，KV 丢掉，对端按 miss 回填
  //   blind      全部 live 块都搬（Llumnix 式整段拷贝）
  //   hybrid     按组比较 live 字节与剩余 miss 字节，只搬更小的那一侧
  //   select     死块丢、对端已有的共享块不搬、其余块只搬一次；
  //              组的顺序按剩余工作减回填税
  void pace_account(size_t bytes) {
    if (bytes == 0 || drain_bw_gbs_ <= 0.0) return;
    const double acc =
        (double)drain_paced_.fetch_add(bytes) + (double)bytes;
    const double need =
        drain_trigger_ms_ + acc / (drain_bw_gbs_ * 1e9) * 1e3;
    const double now = ms_now();
    if (need > now)
      std::this_thread::sleep_for(std::chrono::microseconds(
          (uint64_t)((need - now) * 1000.0)));
  }
  void note_drain(int g, int nexec) {
    if (drain_arm_ == 0 || g != drain_gpu_ || nexec <= 0) return;
    if (drain_fired_.load(std::memory_order_relaxed)) return;
    const int prev = drain_steps_.fetch_add(nexec);
    if (prev + nexec < drain_at_steps_) return;
    if (drain_fired_.exchange(true)) return;
    drain_fire(g);
  }
  int pick_drain_dest(int v) {
    int best = -1, best_q = 0x7fffffff;
    auto consider = [&](bool cross_only) {
      for (int g = 0; g < n_; ++g) {
        if (g == v) continue;
        if (cross_only && node_of_[g] == node_of_[v]) continue;
        const int q = (int)local_q_[g].size();
        if (q < best_q) { best_q = q; best = g; }
      }
    };
    if (drain_cross_) consider(true);
    drain_cross_hit_ = best >= 0 ? 1 : 0;
    if (best < 0) consider(false);
    return best;
  }
  void kv_clear_group(int g, int q) {
    for (int l = 0; l < sp_.num_layers; ++l) {
      KvGuard kg(kv_lk(g, q, l));
      lru_[g].dq[q][l].clear();
      lru_[g].st[q][l].clear();
    }
  }
  void kv_union_blocks(int g, int q, int l, const std::vector<uint64_t>& blks) {
    KvGuard kg(kv_lk(g, q, l));
    auto& d = lru_[g].dq[q][l];
    auto& s = lru_[g].st[q][l];
    for (uint64_t b : blks)
      if (s.insert(b).second) d.push_back(b);
  }
  void drain_fire(int v) {
    drain_trigger_ms_ = ms_now();
    struct GPlan {
      int q = 0;
      double score = 0;
      bool ship = false;
      int nreq = 0;
      // skip = 目的卡上已经有的块（select 不搬；blind/hybrid 仍搬）
      std::vector<std::pair<int, uint64_t>> excl, shared, dead, skip;
    };
    std::vector<int> moving;
    std::vector<GPlan> plans;
    int dest = -1;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_.wait_for(lk, std::chrono::milliseconds(2000), [&] {
        return (!in_tick_[v] && (dest < 0 || !in_tick_[dest])) || all_done();
      });
      // dest 还没选定，上面的等待只保证 victim 已出 tick。先选目的卡再等它。
      dest = pick_drain_dest(v);
      if (dest < 0 || all_done()) {
        drain_vacant_ms_ = 0;
        return;
      }
      cv_.wait_for(lk, std::chrono::milliseconds(2000), [&] {
        return (!in_tick_[v] && !in_tick_[dest]) || all_done();
      });
      drain_pause_.store(dest);
      if (in_tick_[v] || in_tick_[dest] || all_done()) {
        drain_pause_.store(-1);
        drain_vacant_ms_ = ms_now() - drain_trigger_ms_;
        std::fprintf(stderr, "[mn-drain] 触发时卡仍在 tick，放弃本次清场\n");
        return;
      }
      drain_dest_ = dest;
      moving.assign(local_q_[v].begin(), local_q_[v].end());
      drain_dest_ids_.assign(local_q_[dest].begin(), local_q_[dest].end());
      drain_moved_ids_ = moving;
      if (moving.empty()) {
        drain_pause_.store(-1);
        drain_vacant_ms_ = ms_now() - drain_trigger_ms_;
        return;
      }
      struct FutKey {
        int q, l;
        uint64_t b;
        bool operator==(const FutKey& o) const {
          return q == o.q && l == o.l && b == o.b;
        }
      };
      struct FutHash {
        size_t operator()(const FutKey& k) const {
          return ((size_t)k.q * 1315423911u) ^ ((size_t)k.l * 2654435761u) ^
                 (size_t)k.b;
        }
      };
      std::unordered_map<FutKey, uint32_t, FutHash> fut;
      const size_t per = (size_t)sp_.num_layers * (size_t)sp_.sel_blocks;
      const size_t expect = (size_t)R_ * (size_t)sp_.steps * per;
      const bool indexed = per > 0 && tr_.events.size() == expect;
      const int pg = std::max(1, sp_.prefix_group);
      auto mark = [&](int r, int layer, uint64_t blk) {
        FutKey k{wla_grp(sp_, r), layer, blk};
        uint32_t& slot = fut[k];
        if (pg <= 32) slot |= 1u << (r % pg);
        else slot = 1;
      };
      if (indexed) {
        for (int r : moving) {
          const int s0 = next_step_[r];
          const int s1 = wla_len_of(sp_, r);
          for (int s = s0; s < s1; ++s) {
            const size_t base = ((size_t)r * (size_t)sp_.steps + (size_t)s) * per;
            for (size_t i = 0; i < per; ++i) {
              const MissEvent& e = tr_.events[base + i];
              mark(r, e.layer, e.block_id);
            }
          }
        }
      } else {
        std::unordered_set<int> want(moving.begin(), moving.end());
        for (const MissEvent& e : tr_.events) {
          if (!want.count(e.req)) continue;
          if (e.step < next_step_[e.req]) continue;
          mark(e.req, e.layer, e.block_id);
        }
      }
      std::unordered_map<int, GPlan> byq;
      const double bw = drain_bw_gbs_ > 0.0 ? drain_bw_gbs_ : pol_.b_ref_gbs;
      const double step_ms = step_ms_ema_.load();
      for (int r : moving) {
        GPlan& gp = byq[wla_grp(sp_, r)];
        gp.q = wla_grp(sp_, r);
        gp.nreq += 1;
        const double rem = est_remain(r);
        const double tax_ms =
            (bw > 0.0) ? rem * est_miss_b() / (bw * 1e9) * 1e3 : 0.0;
        gp.score += rem * step_ms - tax_ms;
      }
      for (auto& kv : byq) {
        GPlan& gp = kv.second;
        const int q = gp.q;
        size_t live = 0;
        for (int l = 0; l < sp_.num_layers; ++l) {
          KvGuard kg(kv_lk(v, q, l));
          live += lru_[v].st[q][l].size();
          for (uint64_t b : lru_[v].st[q][l]) {
            uint32_t m = 0;
            auto it = fut.find(FutKey{q, l, b});
            if (it != fut.end()) m = it->second;
            const int ntouch = pg <= 32 ? __builtin_popcount(m) : (int)m;
            bool on_dest = false;
            {
              KvGuard dg(kv_lk(dest, q, l));
              on_dest = lru_[dest].st[q][l].count(b) > 0;
            }
            if (ntouch <= 0) gp.dead.emplace_back(l, b);
            else if (on_dest) gp.skip.emplace_back(l, b);
            else if (ntouch >= 2) gp.shared.emplace_back(l, b);
            else gp.excl.emplace_back(l, b);
          }
        }
        const double live_b = (double)live * (double)c4_;
        double rec_b = 0;
        for (int r : moving)
          if (wla_grp(sp_, r) == q) rec_b += est_remain(r) * est_miss_b();
        if (drain_arm_ == 1) gp.ship = false;
        else if (drain_arm_ == 2) gp.ship = true;
        else if (drain_arm_ == 3) gp.ship = live_b <= rec_b;
        else gp.ship = true;
        plans.push_back(std::move(gp));
      }
      std::sort(plans.begin(), plans.end(),
                [](const GPlan& a, const GPlan& b) { return a.score > b.score; });
      local_q_[v].clear();
      for (int r : moving) grp_member_add(v, wla_grp(sp_, r), -1);
    }
    std::vector<uint64_t> offs;
    auto push_off = [&](int q, int l, uint64_t b) {
      const int repr = (sp_.prefix_group > 1) ? q * sp_.prefix_group : q;
      offs.push_back((uint64_t)wla_gslot_off(sp_, repr, l, b));
    };
    for (const GPlan& gp : plans) {
      drain_excl_ += gp.excl.size();
      drain_shared_ += gp.shared.size() + gp.skip.size();
      drain_dead_ += gp.dead.size();
      if (!gp.ship) {
        drain_drop_reqs_ += (uint64_t)gp.nreq;
        continue;
      }
      drain_ship_reqs_ += (uint64_t)gp.nreq;
      const bool all_live = drain_arm_ == 2 || drain_arm_ == 3;
      auto emit = [&](const std::vector<std::pair<int, uint64_t>>& xs) {
        for (auto& lb : xs) push_off(gp.q, lb.first, lb.second);
      };
      if (all_live) {
        emit(gp.excl);
        emit(gp.shared);
        emit(gp.dead);
        emit(gp.skip);
      } else {
        emit(gp.excl);
        emit(gp.shared);
      }
    }
    size_t bytes = 0;
    if (!offs.empty()) {
      const int a = std::min(v, dest), b = std::max(v, dest);
      xfer_lock_[a].lock();
      xfer_lock_[b].lock();
      bytes = transfer(v, dest, offs);
      xfer_lock_[b].unlock();
      xfer_lock_[a].unlock();
      pace_account(bytes);
    }
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (const GPlan& gp : plans) {
        const bool all_live = gp.ship && (drain_arm_ == 2 || drain_arm_ == 3);
        if (gp.ship) {
          auto inst = [&](const std::vector<std::pair<int, uint64_t>>& xs) {
            std::vector<uint64_t> one;
            int cur = -1;
            auto flush = [&] {
              if (cur >= 0 && !one.empty())
                kv_union_blocks(dest, gp.q, cur, one);
              one.clear();
            };
            for (auto& lb : xs) {
              if (lb.first != cur) { flush(); cur = lb.first; }
              one.push_back(lb.second);
            }
            flush();
          };
          if (all_live) {
            inst(gp.excl);
            inst(gp.shared);
            inst(gp.dead);
            inst(gp.skip);
          } else {
            inst(gp.excl);
            inst(gp.shared);
          }
        }
        kv_clear_group(v, gp.q);
        grp_trim(dest, gp.q);
      }
      for (int r : moving) {
        local_q_[dest].push_back(r);
        grp_member_add(dest, wla_grp(sp_, r), +1);
      }
      for (const GPlan& gp : plans) grp_trim(dest, gp.q);
      drain_vacant_ms_ = ms_now() - drain_trigger_ms_;
      drain_pause_.store(-1);
    }
    drain_bytes_ = bytes;
    drain_nmoved_ = (uint64_t)moving.size();
    migrated_bytes_.fetch_add(bytes);
    if (bytes) migrated_reqs_.fetch_add(moving.size());
    cv_.notify_all();
    std::fprintf(stderr,
                 "[mn-drain] arm=%d gpu=%d dest=%d cross=%d moved=%zu "
                 "bytes=%.2fMB excl=%llu shared=%llu dead=%llu vacant=%.1fms\n",
                 drain_arm_, v, dest, drain_cross_hit_, moving.size(),
                 bytes / 1048576.0, (unsigned long long)drain_excl_,
                 (unsigned long long)drain_shared_,
                 (unsigned long long)drain_dead_, drain_vacant_ms_);
  }

  size_t steal_from(int g, int v_sel, size_t k) {
    if (all_done()) return 0;
    tr("steal enter g=%d", g);
    std::unique_lock<std::mutex> slk(steal_lock_);
    tr("steal got_lock g=%d", g);
    // 控制器外环：S0 禁窃取（只放行低频小探针）。判定便宜，放在任何
    // 队列/LRU 动作之前 —— 保证被拒时零副作用。
    if (ctrl_on_ && !mctrl_.allow_steal()) return 0;
    // 运行时 mvcc：只有 S2 打开（S1/S0 关掉，走"双侧出 tick"的保守握手）。
    const bool mvcc_on = mvcc_capable_ && (!ctrl_on_ || mctrl_.want_mvcc());
    int v = v_sel;
    std::vector<int> moved;
    std::vector<uint64_t> offs;
    std::vector<std::pair<int, uint64_t>> home_moved;  // (r, 额外 home 字节)
    {
      std::unique_lock<std::mutex> lk(mtx_);
      if (v < 0) {
        // 分层窃取（pol_.hier_steal）：优先同节点 victim（迁移不跨网络），
        // 同节点全无盈余才考虑跨节点。仅真多节点拓扑下才有区别。
        int best = -1, best_x = -1;
        double be = 0.0, be_x = 0.0;
        for (int s = 0; s < n_; ++s) {
          if (s == g || local_q_[s].empty()) continue;
          const double ex = (double)local_q_[s].size() - (double)fair_share(s);
          if (ex <= 0.0) continue;
          if (pol_.hier_steal && multi_node() && !same_node(s, g)) {
            if (ex > be_x) { be_x = ex; best_x = s; }
          } else if (ex > be) {
            be = ex; best = s;
          }
        }
        v = (best >= 0) ? best : best_x;
      }
      if (v < 0 || v == g || local_q_[v].empty()) return 0;
      // 双侧出 tick。mvcc=1 时**不等 victim**（乐观快照：KV 块只追加不可变，
      // 缺块 = 一次普通 miss），只要求 thief 自己不在 tick 内。
      if (mvcc_on) {
        if (in_tick_[g] || all_done()) return 0;
        if (in_tick_[v]) mvcc_inflight_.fetch_add(1);
      } else {
        steal_pending_.fetch_add(1);
        cv_.wait_for(lk, std::chrono::milliseconds(200), [&] {
          return (!in_tick_[v] && !in_tick_[g]) || all_done();
        });
        if (in_tick_[v] || in_tick_[g] || all_done()) {
          steal_pending_.fetch_sub(1);
          return 0;
        }
      }
      const size_t cur = local_q_[v].size();
      const size_t fair = fair_share(v);
      if (cur <= fair) { if (!mvcc_on) steal_pending_.fetch_sub(1); return 0; }
      size_t take = std::min(std::min(k, cur - fair), cur / 2 + 1);
      if (take == 0) { if (!mvcc_on) steal_pending_.fetch_sub(1); return 0; }
      // E：成本过滤（价值 ≥ margin × 成本 的最长前缀）
      if (cost_filter_) {
        const size_t ok = cost_filter_ok(g, v, take);
        if (ok == 0) {
          steal_refused_.fetch_add(1);
          if (!mvcc_on) steal_pending_.fetch_sub(1);
          return 0;
        }
        take = ok;
      }
      // 候选挑选（§68）：默认选**剩余步数最大**的 take 个 —— 即"路由已无法纠正的
      // 在途偏离"：已经上卡、还要跑很久的请求坐在慢卡上，准入侧再也没有接口。
      // 旧口径（队尾 = 最新入队）抽走的恰是 wll 刚均衡过的那批 ⇒ 拆掉均衡又付一遍
      // 传输（实测 wll+迁移 1.58–1.99×，0/6）。`--steal-pick tail` 复现旧口径。
      std::vector<int> picks;  // 选中的下标（local_q_[v] 内）
      if (pick_remain_) {
        std::vector<std::pair<int, int>> cand;  // (剩余步数, 下标)
        cand.reserve(cur);
        for (size_t i = 0; i < cur; ++i) {
          const int rr = local_q_[v][i];
          cand.emplace_back(wla_len_of(sp_, rr) - next_step_[rr], (int)i);
        }
        const size_t m = std::min(take, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + m, cand.end(),
                          [](const std::pair<int, int>& a,
                             const std::pair<int, int>& b) {
                            return a.first > b.first;
                          });
        for (size_t j = 0; j < m; ++j) picks.push_back(cand[j].second);
        take = m;
      } else {
        for (size_t j = 0; j < take; ++j) picks.push_back((int)(cur - 1 - j));
      }
      // 先取候选（只读）并算偏移，再做准入预约：reserve 失败时队列与 LRU
      // 都还没动 ⇒ 零回滚。迁移必须整批原子完成（偏移表与 LRU 已交接）。
      for (int idx : picks) moved.push_back(local_q_[v][idx]);
      offs = emit_offsets(v, moved);
      // 控制器内环：整批字节一次性预约（只对真过网的情形限流；
      // 同节点 A→A 与 B→B 不消耗链路额度）
      if (ctrl_on_ && multi_node() && !same_node(v, g)) {
        if (!mctrl_.reserve(offs.size() * c4_)) {
          if (!mvcc_on) steal_pending_.fetch_sub(1);
          return 0;
        }
      }
      {  // 按降序下标删除（避免逐个 erase 时下标漂移）
        std::vector<int> desc = picks;
        std::sort(desc.begin(), desc.end(),
                  [](int a, int b) { return a > b; });
        for (int idx : desc) local_q_[v].erase(local_q_[v].begin() + idx);
      }
      for (auto it = moved.rbegin(); it != moved.rend(); ++it)
        local_q_[g].push_front(*it);
      for (int r : moved) {
        grp_member_add(v, wla_grp(sp_, r), -1);
        grp_member_add(g, wla_grp(sp_, r), +1);
      }
      // mvcc 遥测：被迁请求中仍在原卡在途 tick 内的个数（那一步由原卡记账，
      // 持有者靠 step_busy 让过 ⇒ 不重算、不丢）
      if (mvcc_on && in_tick_[v] && !inflight_todo_[v].empty()) {
        int c = 0;
        for (int r : moved)
          if (std::find(inflight_todo_[v].begin(), inflight_todo_[v].end(),
                        r) != inflight_todo_[v].end())
            ++c;
        if (c) mvcc_steps_ahead_.fetch_add((uint64_t)c);
      }
      for (int r : moved) kv_handoff(v, g, r);
      // 迁移范围 = home/auto：把整条上下文的 host 副本也搬过去（一次性）
      if (mig_scope_ != 0) {
        const double home_b = (double)max_blocks_ * sp_.num_layers * c4_;
        for (int r : moved) {
          const int q = wla_grp(sp_, r);
          size_t hot_b = 0;
          for (int l = 0; l < sp_.num_layers; ++l) {
            KvGuard kg(kv_lk(v, q, l));
            hot_b += lru_[v].st[q][l].size() * c4_;
          }
          const double remain = est_remain(r);
          const double tax = remain * est_miss_b();
          const bool do_home =
              (mig_scope_ == 1) || (mig_scope_ == 2 && tax > home_b);
          if (!do_home) continue;
          home_moved.emplace_back(r, (uint64_t)std::max(0.0, home_b - hot_b));
          home_bytes_ += (uint64_t)home_b;
          home_reqs_ += 1;
          set_home_node(r, node_of_[g]);  // 之后该请求的 miss 在本地
        }
      }
      if (!mvcc_on) steal_pending_.fetch_sub(1);
    }
    cv_.notify_all();
    // v30 L1：状态临界区结束 → 释放全局迁移锁，改由"按卡传输租约"约束
    // （不共享卡的两条迁移可真并发）。lock_wide 时保留旧语义（全程串行）。
    if (!lock_wide_) slk.unlock();
    std::mutex* pl_a = nullptr;
    std::mutex* pl_b = nullptr;
    if (!lock_wide_) {
      const int a = std::min(v, g), b = std::max(v, g);
      xfer_lock_[a].lock();
      pl_a = &xfer_lock_[a];
      xfer_lock_[b].lock();
      pl_b = &xfer_lock_[b];
    }
    size_t bytes = 0;
    // §54 跨 steal 流水：跨节点 + hot 范围 + narrow ⇒ 只"发出"，落地推迟到消费卡
    // 下一次 tick 之后（drain_pending），让迁移传输与该卡的 tick 重叠。
    const bool can_pipe =
        mig_pipe_ && !lock_wide_ && mig_scope_ == 0 && !(local_[v] && local_[g]);
    if (can_pipe) {
      PendMig& pm = pend_[g];
      pm.active = true;
      pm.v = v;
      pm.moved = moved;
      pm.offs = offs;
      pm.la = pl_a;
      pm.lb = pl_b;
      for (size_t base = 0; base < offs.size(); base += cap_off_) {
        const size_t ns = std::min(cap_off_, offs.size() - base);
        double tx;
        uint64_t gu, bu, su;
        const uint64_t op_id = op_id_.fetch_add(1) + 1;
        issue_chunk(v, g, offs, base, ns, op_id, &tx, &gu, &bu, &su);
        pm.bases.push_back(base);
        pm.nss.push_back(ns);
        pm.ids.push_back(op_id);
        pm.bks.push_back(ns * c4_);
        pm.txs.push_back(tx);
        pm.gus.push_back(gu);
        pm.bus.push_back(bu);
        pm.sus.push_back(su);
        bytes += ns * c4_;
      }
      mig_defer_n_.fetch_add(1);
    } else {
      bytes = transfer(v, g, offs);
      if (pl_a) pl_a->unlock();
      if (pl_b) pl_b->unlock();
    }
    for (auto& hm : home_moved)
      transfer_home(g, hm.first, op_id_.fetch_add(1) + 1);
    migrated_bytes_.fetch_add(bytes);
    migrated_reqs_.fetch_add(moved.size());
    steals_.fetch_add(1);
    return moved.size();
  }

  // ── 成员 ──
  std::vector<int> devs_;
  std::vector<bool> local_;
  std::vector<int> node_of_;
  MissSpec sp_;
  MissTrace tr_;
  int mode_, mengine_, n_ = 0, R_ = 0, ngrp_ = 0;
  WlaKvMode kv_;
  AdaptiveBatchPolicy bpol_;
  MnPolicy pol_;
  int steal_batch_, attn_iters_;
  std::vector<double> slow_mult_;
  // 每卡 KV 热集容量倍数（§63/§65 容量异构，--hot-scale "g:x[,g:x]"）。
  // g = **全局**设备下标（与 --gpus 同序号）：两进程共享同一份，故 coord/worker
  // 对"哪张卡小"的判断天然一致。只缩放 LRU 容量目标，不动缓冲/落地 slab。
  std::vector<double> hot_scale_;
  double slow_at_ms_ = 0.0;
  bool speed_aware_ = false, rr_ = false;
  bool cost_filter_ = false, lock_wide_ = false, mig_pipe_ = true;
  // 诊断（§72）：每个迁移 chunk 在「发出」与「等待对端回执」之间注入的额外延迟。
  // 固定迁移字节、只改往返延迟 ⇒ 用于判定迁移成本是"延迟受限"还是"字节受限"。
  // 默认为 0（零语义变化）。env: FERRY_MIG_SLEEP_US
  int mig_sleep_us_ = 0;
  bool mvcc_capable_ = false;  // CLI 是否允许 mvcc（控制器 S2 才能开）
  bool ctrl_on_ = false;
  MnCtrl mctrl_;
  std::thread ctrl_th_;
  std::atomic<bool> ctrl_stop_{false};
  std::atomic<bool> ctrl_run_active_{false};  // run() 期间才允许 S0 探针
  // MoE expert offload 注入（同进程内 H2D 流）
  int moe_g_ = -1;
  double moe_mb_ = 0.0, moe_period_ms_ = 0.0, moe_jitter_ms_ = 0.0;
  void* moe_dev_ = nullptr;
  void* moe_host_ = nullptr;
  cudaStream_t moe_cs_ = nullptr;
  std::thread moe_th_;
  std::atomic<bool> moe_stop_{true};
  std::atomic<uint64_t> moe_iter_{0};
  std::atomic<double> moe_gbs_{0.0};
  bool lru_lock_ = false;  // narrow/mvcc 下 LRU 需逐 (卡,组,层) 加锁
  int mig_scope_ = 0;
  std::string skew_ = "balanced", arrival_ = "steady";
  double gap_ms_ = 20.0;
  size_t c4_ = 0, seg_ = 0, idx_cap_ = 0, cap_off_ = 0;
  uint64_t max_blocks_ = 0;
  bool pull_steal_ = false, stateful_ = false;
  bool want_steal() const { return pull_steal_ && drain_arm_ == 0; }
  double miss_b_per_step_ = 0.0;  // E 的 oracle 每步 miss 字节
  double pred_tax_ = 0.0;  // §68.7 先验回填税（引擎成本模型；喂控制器首次判据）
  double pred_tax_coef_ = 0.0;  // §68.8 先验税系数（tax = coef × miss_rate）
  // §68.8 先验税的可运行期重算量（构造时算定；miss 率运行期刷新）
  double pred_remain_avg_ = 0.0, pred_miss_b_coef_ = 0.0, pred_home_b_ = 0.0,
         pred_cap1_ = 0.0, pred_tax_coef_hot_ = 0.0;
  std::vector<Req> reqs_;
  std::vector<double> arrive_ms_;
  std::vector<std::deque<int>> local_q_;
  std::vector<int> next_step_, home_node_;
  std::vector<double> done_ms_;
  std::vector<double> first_ms_;  // 首步完成时刻（TPOT 起点，§68）
  // 派发路由（§68）：route_ 0=home 1=rr 2=wrr 3=wll；route_w_ 为静态权重。
  int route_ = 0;
  std::vector<double> route_w_;
  std::vector<double> wrr_acc_;  // 平滑加权轮转的累计量
  double slo_x_ = 2.0;           // 相对 SLO 倍数：TPOT ≤ slo_x × 本批 p50
  double slo_ms_ = 0.0;          // 绝对 SLO 阈值（>0 时优先于相对倍数）
  // §68 策略开关
  bool s0_wll_ = true;       // 控制器隔离态（S0）派发用 wll（否则 RR，复现 §57）
  bool pick_remain_ = false; // 迁移候选按"剩余步数最大"（默认 false = 队尾，历史口径）
                             // §68：remain 只在"无条件大量迁移"档 5/5 更优，
                             // 推荐架构（route wll + ctrl）下中性 ⇒ 不作默认。
  bool refill_direct_ = false;  // §67：回填走"真实引擎式"单次异步 H2D（env 开关）
  // 被动清场。arm=0 时 note_drain 立刻返回，历史路径不变。
  int drain_arm_ = 0, drain_gpu_ = 0, drain_at_steps_ = 1;
  int drain_cross_ = 1, drain_cross_hit_ = 0, drain_dest_ = -1;
  double drain_bw_gbs_ = 0, drain_deadline_ms_ = 0;
  double drain_trigger_ms_ = -1, drain_vacant_ms_ = -1;
  std::atomic<int> drain_steps_{0};
  std::atomic<bool> drain_fired_{false};
  std::atomic<int> drain_pause_{-1};  // 正在往这张卡落 KV，它不能开 tick
  std::atomic<uint64_t> drain_paced_{0};
  uint64_t drain_bytes_ = 0, drain_nmoved_ = 0;
  uint64_t drain_ship_reqs_ = 0, drain_drop_reqs_ = 0;
  uint64_t drain_excl_ = 0, drain_shared_ = 0, drain_dead_ = 0;
  std::vector<int> drain_moved_ids_, drain_dest_ids_;
  std::vector<size_t> per_gpu_done_;
  std::vector<int> grp_members_;
  std::vector<MnLru> lru_;
  std::vector<MnGpuLocal> gp_;
  std::vector<std::vector<std::unique_ptr<HostStagedChannel>>> mig_;
  char* slab_ = nullptr;
  size_t slab_bytes_ = 0;
  size_t cost_bytes_ = 0;
  float* cost_sink_ = nullptr;
  // §70：真 GEMM 口径（每卡一个；默认 off ⇒ 历史行为逐位不变）
  bool gemm_on_ = false;
  int gemm_k_ = 4096;
  std::vector<GemmStep> gemm_;
  std::vector<bool> in_tick_, done_ready_;
  std::vector<RemoteDone> pending_done_;
  std::vector<std::vector<int>> tick_resident_, inflight_todo_;
  std::unique_ptr<std::atomic<uint32_t>[]> step_busy_;
  std::unique_ptr<std::mutex[]> kv_mtx_, xfer_lock_;
  std::unique_ptr<std::atomic<double>[]> step_ema_g_;
  std::atomic<double> step_ms_ema_{2.0};
  static constexpr uint64_t kObsWarmup = 100000;
  std::atomic<uint64_t> obs_sel_{0}, obs_mis_{0};
  mutable std::mutex done_mu_;
  std::vector<int> done_lens_;
  std::vector<std::vector<double>> step_durs_;
  std::atomic<size_t> next_arrive_{0}, completed_{0};
  std::atomic<uint64_t> steals_{0}, migrated_reqs_{0};
  std::atomic<size_t> migrated_bytes_{0};
  std::atomic<uint64_t> refill_events_{0};
  std::atomic<size_t> refill_bytes_{0};
  std::atomic<uint64_t> steal_refused_{0};
  std::atomic<uint64_t> mvcc_inflight_{0}, mvcc_steps_ahead_{0};
  std::atomic<uint64_t> home_bytes_{0}, home_reqs_{0};
  std::atomic<uint64_t> ctrl_tx_{0}, mig_net_bytes_{0}, refill_net_bytes_{0};
  std::atomic<uint64_t> mig_msgs_{0}, refill_reqs_{0};
  std::atomic<uint64_t> mig_xfer_n_{0}, mig_pipe_xfer_n_{0};  // §54 流水诊断
  std::atomic<uint64_t> mig_defer_n_{0};  // §54 走"发出即返回"的迁移次数
  std::vector<PendMig> pend_;             // §54 每消费卡一条在途迁移
  // 迁移吞吐分段累加（诊断用；见 MnStats.migseg_*）
  std::atomic<uint64_t> migseg_n_{0}, migseg_bytes_{0};
  // 时间用微秒整数累加（避免 atomic<double> 的 compare_exchange 抖动）
  std::atomic<uint64_t> migseg_gather_us_{0}, migseg_build_us_{0};
  std::atomic<uint64_t> migseg_send_us_{0}, migseg_wait_us_{0};
  // rx 线程占用诊断（§50 续）：判断 wait 是否被 rx 线程排队主导
  std::atomic<uint64_t> rx_frames_{0}, rx_bytes_{0}, rx_ack_frames_{0};
  std::atomic<uint64_t> rx_busy_us_{0}, rf_bytes_in_{0};
  size_t rr_counter_ = 0;
  std::mutex mtx_, steal_lock_, op_mtx_, rf_mtx_;
  std::condition_variable cv_, op_cv_, rf_cv_;
  std::atomic<int> steal_pending_{0};
  std::unique_ptr<NodeLink> ctrl_;
  std::unique_ptr<NodeLink> mig_link_;  // §52：迁移数据面独立 socket
  std::chrono::steady_clock::time_point t0_;
  std::map<uint64_t, OpBlob> op_blobs_;
  std::set<uint64_t> op_done_set_;
  // ⚠️ op_id_ / rf_id_ 必须原子：narrow 模式下多个卡线程会并发取号，
  // 非原子 ++ 会让两条 chunk 撞同一个 id ⇒ 其中一个永远等不到回执（挂死）。
  std::atomic<uint64_t> op_id_{0};
  std::map<uint64_t, std::vector<char>> rf_map_;
  bool rf_ready_ = false;
  std::atomic<uint64_t> rf_id_{0};

 public:
  void set_slo_x(double x) {
    if (x > 0.0) slo_x_ = x;
  }
  void set_slo_ms(double x) {
    if (x > 0.0) slo_ms_ = x;
  }
  void set_s0_wll(bool v) { s0_wll_ = v; }
  void set_pick_remain(bool v) { pick_remain_ = v; }
  void set_run_params(const std::string& skew, const std::string& arrival,
                      double gap) {
    skew_ = skew;
    arrival_ = arrival;
    gap_ms_ = gap;
    build_schedule();
  }
  // arm: 0 关，1 recompute，2 blind，3 hybrid，4 select。
  // bw_gbs<=0 表示不限速（走真实 socket）。cross=1 时目的卡必须在另一台机器上。
  void set_drain(int arm, int gpu, int at_steps, double bw_gbs, double deadline_ms,
                 int cross) {
    drain_arm_ = arm;
    drain_gpu_ = gpu;
    drain_at_steps_ = std::max(1, at_steps);
    drain_bw_gbs_ = bw_gbs;
    drain_deadline_ms_ = deadline_ms;
    drain_cross_ = cross ? 1 : 0;
    if (arm && pull_steal_)
      std::fprintf(stderr,
                   "[mn-drain] 已关闭均衡窃取。清场是这次运行里唯一的迁移。\n");
  }
};

}  // namespace mn
}  // namespace ferry
