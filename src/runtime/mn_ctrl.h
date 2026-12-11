#pragma once
// ─────────────────────────────────────────────────────────────────────────────
// MnCtrl：迁移的运行时自适应控制器（双环）
//
// 外环（period_ms，默认 75ms）：迟滞状态机，按**可兑现的迁移吞吐 B_xfer**（真实
// 迁移 chunk 端到端；尚无样本时回退到启动标定容量 B_cap 做一次试探）与负载倾斜度
// skew 切换决策档，并在**运行期有效带宽塌陷**时逐档回退：
//   S0_ISOLATE       吞吐 < B_low（或运行期塌陷） 禁窃取 + mvcc=off
//                    （低带宽下迁移净亏；只做独立小块探针持续观测链路）
//   S1_CONSERVATIVE  B_low ≤ 吞吐 < B_high(skew)  开窃取 + mvcc=off，受内环限流
//   S2_OPTIMISTIC    吞吐 ≥ B_high(skew) 且倾斜显著  mvcc=on（消同步等待）+ 全速
//
// 为什么决策用 B_xfer（可兑现吞吐）而不是 B_cap（标定容量）：B_cap 是大块单向
// 传输测得的**链路容量**，真实迁移却是"每请求、串行往返"的端到端吞吐，二者可差
// 数倍（§49 实测 1.7 vs 0.45 GB/s）。用 B_cap 当判据会让控制器在真实吞吐远低于
// 拐点时误升 S2 积极迁移而大亏（§49.4 的 B_cap/B_eff 裂缝）。故判据改用 B_xfer；
// 仅当尚无任何真实迁移样本时用 B_cap 做一次试探，否则 S0 永远出不来（鸡生蛋）。
//
// 阈值参数化（§43）：B* ∝ s/(s−1)，s ≈ 慢卡倍数（用步耗时倾斜 skew_t 估计）。
// 以 skew_ref（默认 ×2）为归一化基准 ⇒ B_high(skew) 随失衡加深而**左移**（更爱迁）。
// B_low 保持常数：§43 实测 B=1 下五种失衡全部显著有害。
//
// 运行期闭环（§45）：物理 NIC 不变，但共享通道会被别的实例/checkpoint 挤占。
// b_eff 相对本次运行高水位下滑到 bw_drop_frac 以下并持续 bw_drop_periods 个
// 周期 ⇒ 判定"链路被挤占" ⇒ 逐档回退保护前台回填；挤占退去后自动再升档。
// 这才是"同一带宽上策略仍会变"的运行时依据，而不是开机查表。
//
// 内环（仅 S1/S2 生效）：链路准入限流
//   · 队列 AIMD：延迟膨胀 cong > cong_hi ⇒ R_target *= beta；
//     cong < cong_lo ⇒ R_target *= alpha。目标是"不把前台回填挤掉"。
//   · 兑现率补偿：eta = 实际落地字节 / 名义满格字节（<1 表示前缀共享等让
//     迁移比满格便宜），桶填充率 R_bucket = R_target / eta。
//
// 关键口径（写清楚，避免误用）：
//  1. B_eff 是**端到端**跨节点 chunk 吞吐（发出 → 对端落地回执），含对端
//     memcpy 与排队。这就是"我发这么多字节能多快兑现"的真口径，但它会随
//     并发迁移数下降（自己挤自己）⇒ 必须观测，不能假设成常量。
//  2. 无跨节点样本时 B_eff **保持**而不衰减。否则 S0 一进去就再也出不来。
//     S0 靠独立小块探针（每 probe_periods 周期一次）重新取样。
//  3. 令牌桶是**准入**不是阻塞：reserve() 非阻塞，失败则该次迁移整体放弃。
//     迁移必须整批原子完成（偏移表与 LRU 已交接），不能搬一半。
//  4. 只对**真过网**的迁移限流。同节点（A→A 走 PCIe/NVLink）与 B→B
//     （worker 内部搬，只有控制消息过网）不消耗链路额度。
//  5. S0 的探针**不复用迁移路径**：旧实现让"隔离态"仍迁移整批，实测
//     refill +38%~+76%（零散小批迁移比整批更伤）⇒ 改为专用小块探测传输。
//
// 迟滞：所有阈值切换都带 ±hyst 的带宽带 / skew 上下门限，防止在阈值附近
// 来回抖动（抖动一次就要重新收敛 AIMD）。
// ─────────────────────────────────────────────────────────────────────────────

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace mnc {
static constexpr double kMB = 1048576.0;
static constexpr double kGB = 1e9;
inline double clampd(double v, double lo, double hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
}  // namespace mnc

enum MnPhase : int {
  kPhaseIsolate = 0,
  kPhaseConservative = 1,
  kPhaseOptimistic = 2,
};

inline const char* mn_phase_name(int p) {
  switch (p) {
    case kPhaseIsolate: return "S0_ISOLATE";
    case kPhaseConservative: return "S1_CONSERVATIVE";
    case kPhaseOptimistic: return "S2_OPTIMISTIC";
    default: return "?";
  }
}

struct MnCtrlCfg {
  bool enable = false;
  double period_ms = 75.0;
  int warmup_periods = 4;  // 前若干周期只观测不决策（step EMA 需要样本）
  // 外环阈值（GB/s）
  double b_low_gbs = 1.0;
  double b_high_gbs = 2.5;
  double hyst = 0.15;   // 迟滞带比例
  double b_ewma = 0.35; // B_eff 的 EWMA 系数
  // 倾斜度
  double skew_enter = 1.35;  // 进入 S2 的门限
  double skew_exit = 1.20;   // 退出 S2 的门限（<enter ⇒ 迟滞）
  double skew_min_q = 2.0;   // 每卡平均队列低于此值时不认倾斜（样本太少）
  // 内环（MB/s）
  double q_high_mb = 64.0;
  double q_low_mb = 16.0;
  // 拥塞门限：端到端"每 MB 耗时"相对本次运行基线的膨胀倍数
  double cong_hi = 1.5;  // 超过 ⇒ 乘性降速
  double cong_lo = 1.15; // 低于 ⇒ 加性提速
  double r_init_mbps = 512.0;
  // ⚠️ r_min 不能设太低。实测（loopback 两进程，slow-gpu 0:3.0，32req×96step）：
  //   r_min=32MB/s  ⇒ AIMD 把迁移限到近零，makespan 1514.7ms（比静态 C 差 6%）
  //   r_min=512MB/s ⇒ 1281.0ms（比静态 C 好 7.3%）
  // 原因是耦合：迁移被限死后请求留在慢卡，miss 回填反而上升 —— "给回填让路"
  // 在这里不成立，限制过度会火上浇油。
  double r_min_mbps = 256.0;
  double r_max_mbps = 4096.0;
  double alpha = 1.15;
  double beta = 0.8;
  double eta_min = 0.5;
  // S0 探针：每 probe_periods 个外环周期请求一次**独立小块探测传输**
  // （不是放行一次真实迁移——后者会留下远端回填税，实测 refill +38%~+76%）。
  // 默认 10 周期 × 75ms = 0.75s 一次 4MB ≈ 5MB/s，对前台回填几乎无干扰。
  int probe_periods = 10;
  bool probe_enable = true;
  double probe_mb = 4.0;         // 单次探测块大小
  double r_probe_mbps = 16.0;    // 保留：S0 名义限速（诊断用，S0 已不放行迁移）
  double b_sample_min_mb = 1.0;  // 小于此值的 chunk 不作为带宽样本（RTT 主导）

  // ── 拐点参数化到失衡强度（§43：B* ∝ s/(s−1)）──
  // 交叉点随失衡强度单调右移：s 越弱 ⇒ b_high 越大（越保守）。
  // 以 skew_ref 为归一化基准：skew_t = skew_ref 时 b_high 恰为 b_high_gbs。
  // 注意 b_low **不**参数化：§43 实测 B=1 下五种失衡全部显著有害 ⇒ 低带宽
  // 禁迁是绝对结论，与失衡强度无关。
  bool skew_param = true;
  double skew_ref = 2.0;          // 归一化基准（≈ ×2 失衡）
  double skew_scale_min = 0.5;    // s→1 时 s/(s−1) 爆炸，必须封顶
  double skew_scale_max = 2.0;    // s→1 时 b_high 最多放大到 2×（≈5 GB/s）
  double skew_scale_ewma = 0.25;  // 缩放系数平滑（skew_t 有噪声）

  // ── 运行期有效带宽塌陷 ⇒ 逐档回退（真运行时闭环）──
  // 物理 NIC 不变，但同集群别的实例/checkpoint 会挤占共享通道，使可用带宽
  // 在数秒内掉到阈值以下。用 b_eff 相对本次运行高水位的下滑识别这种"外部
  // 挤占"，逐档回退以保护前台回填；挤占退去后 b_eff 回升，自动再升档。
  double bw_drop_frac = 0.55;      // b_eff < 高水位×此值 ⇒ 视为塌陷
  int bw_drop_periods = 3;         // 连续 N 周期才动作（防抖）
  double bw_water_forget = 0.999;  // 高水位每周期遗忘（~35s 半衰 @50ms）
  // ── 回填税感知（§68.7）──
  // 迁移的代价不止"搬多少字节"，还包括**目的端后续每步要回原节点取 KV**（§55：
  // hot 迁移制造的跨网回填 ≈ 迁移字节的 10×）。B_xfer 只测前者 ⇒ 在 loopback
  // （TCP 快、B_xfer 可达 8.5 GB/s）会误判"带宽充裕"而进 S1，实测比纯路由慢 48%。
  // 这里把决策带宽改为 **净吞吐 B_net = B_xfer / (1 + tax)**，tax 在线可测
  // （见 MnCoordinator 的 mig_tax_bytes / migrated_bytes）。
  bool tax_aware = true;
  double tax_max = 32.0;  // tax 上限（防除零/爆掉；真机须重标）
  bool verbose = false;            // 状态切换打一行
};

struct MnCtrlStats {
  int phase = 0;
  double b_cap_gbs = 0.0;  // 启动标定的链路容量（诊断；决策用 b_xfer）
  double b_eff_gbs = 0.0, b_eff_raw_gbs = 0.0;  // 运行期端到端吞吐（含探针，诊断）
  double b_xfer_gbs = 0.0;  // 可兑现迁移吞吐（只由真过网 chunk 驱动）
  // 回填税感知（§68.7）：tax = 迁移诱发跨网回填字节 / 迁移字节；B_net = B_xfer/(1+tax)
  double tax_ratio = 0.0;
  double b_net_gbs = 0.0;   // 净吞吐（状态机的实际决策输入）
  double skew = 1.0, skew_q = 1.0, skew_t = 1.0;
  double q_link_mb = 0.0;
  double cong = 1.0;                     // 延迟膨胀倍数
  double ms_per_mb = 0.0, ms_per_mb_base = 0.0;
  double r_target_mbps = 0.0, r_bucket_mbps = 0.0, eta = 1.0;
  // 拐点参数化 / 运行期塌陷（§43/§45）
  double b_high_eff_gbs = 0.0;  // 当前生效的 b_high（已按 skew 缩放）
  double hi_scale = 1.0;        // 缩放系数（1.0 = 基准失衡 skew_ref）
  double bw_drop = 1.0;         // b_eff / 本次运行高水位
  int drop_streak = 0;          // 连续塌陷周期数
  uint64_t periods = 0, switches = 0, probes_armed = 0;
  uint64_t probes_issued = 0;   // 实际执行的独立探测传输次数
  uint64_t reserve_ok = 0, reserve_fail = 0;
  uint64_t phase_hist[3] = {0, 0, 0};
  uint64_t xfer_samples = 0;
};

class MnCtrl {
 public:
  void init(const MnCtrlCfg& c, int ncards, double full_req_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = c;
    n_ = ncards;
    full_req_bytes_ = full_req_bytes > 0.0 ? full_req_bytes : 1.0;
    phase_ = kPhaseIsolate;  // 冷启动先保守（未知链路）；warmup 后按实测升档
    warmup_left_ = cfg_.warmup_periods;
    r_target_ = cfg_.r_init_mbps;
    tokens_ = 0.0;  // S0 不放行真实迁移 ⇒ 冷启动不预置额度
    probe_countdown_ = 0;
    probe_pending_.store(false);
    hi_scale_ = 1.0;
    b_eff_water_ = 0.0;
    drop_streak_ = 0;
  }

  // 一次跨节点迁移 chunk 的端到端样本（发出 → 对端落地回执）
  void on_xfer(uint64_t bytes, double ms, bool cross) {
    if (!cfg_.enable || !cross || ms <= 0.0) return;
    std::lock_guard<std::mutex> lk(mu_);
    xfer_sum_bytes_ += (double)bytes;
    xfer_sum_ms_ += ms;
    ++xfer_n_;
    ++st_.xfer_samples;
    // 小包端到端时间由 RTT 主导，算出的带宽没有意义 ⇒ 只进样本池不下结论
    if ((double)bytes >= cfg_.b_sample_min_mb * mnc::kMB) {
      bwin_bytes_ += (double)bytes;
      bwin_ms_ += ms;
      ++bwin_n_;
      // 决策带宽样本：只统计**真过网迁移 chunk**的端到端吞吐（不含 S0 探针）。
      // 探针是大块单向、量级≈链路容量，会高估可兑现吞吐，故不喂这里。
      xwin_bytes_ += (double)bytes;
      xwin_ms_ += ms;
      ++xwin_n_;
    }
  }

  // 启动标定：用一次大块单向传输得到**链路容量**（不是单 chunk 端到端吞吐）。
  // 为什么必须单独标定：单 chunk 的端到端时间含 RTT 与对端 memcpy，4MB chunk
  // 时固定开销占主导 ⇒ 实测只有 0.47GB/s，而链路其实有 2.5GB/s。用它做
  // "带宽够不够"的判断会让控制器永久锁死在 S0。
  // 允许多次标定：取**最小值**（保守）。单次测量在 loopback 上噪声很大
  // （实测同一配置 1.10~1.52 GB/s），低估会误判"带宽不足"而锁死 S0。
  void seed_capacity(uint64_t bytes, double ms) {
    if (!cfg_.enable || ms <= 0.0 || bytes == 0) return;
    const double b = ((double)bytes / mnc::kGB) / (ms / 1e3);
    seed_capacity_gbs(b);
    if (cfg_.verbose)
      std::fprintf(stderr, "[ctrl] 标定链路容量 B_cap=%.2f GB/s (%.1f MB / %.1f ms)\n",
                   b, (double)bytes / mnc::kMB, ms);
  }
  void seed_capacity_gbs(double b_gbs) {
    if (!cfg_.enable || b_gbs <= 0.0) return;
    std::lock_guard<std::mutex> lk(mu_);
    b_cap_ = (b_cap_ <= 0.0) ? b_gbs : std::min(b_cap_, b_gbs);  // 保守
    st_.b_cap_gbs = b_cap_;
    // 标定拿到的是可靠容量，不必再等 warmup 猜
    warmup_left_ = std::min(warmup_left_, 1);
  }

  // 非阻塞准入预约（整批）。成功返回 true 并扣额度。
  bool reserve(size_t bytes) {
    if (!cfg_.enable) return true;
    std::lock_guard<std::mutex> lk(mu_);
    // S0 = 真隔离：**不放行任何真实迁移**。链路样本由独立小块探针提供，
    // 不再复用迁移路径（旧实现让"隔离态"仍迁移整批，实测 refill +38%~+76%，
    // 且零散小批迁移比整批更伤——被迁走的队首长请求此后每步都要回原节点取）。
    if (phase_ == kPhaseIsolate) {
      ++st_.reserve_fail;
      return false;
    }
    if (tokens_ < (double)bytes) {
      ++st_.reserve_fail;
      return false;
    }
    tokens_ -= (double)bytes;
    cum_issued_ += (double)bytes;
    win_issued_ += (double)bytes;
    ++win_reqs_;
    ++st_.reserve_ok;
    return true;
  }

  // 落地回执（用于 eta 与 Q_link）
  void on_landed(size_t bytes) {
    if (!cfg_.enable) return;
    std::lock_guard<std::mutex> lk(mu_);
    cum_landed_ += (double)bytes;
    win_landed_ += (double)bytes;
  }

  // S0 探针：取走一次"该做独立探测传输"的请求（外环线程调用）。
  // 探测走专用小块传输（如 kHomeCopy），**不碰任何真实请求** ⇒ 不留回填税。
  bool take_probe() {
    if (!cfg_.enable) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!probe_pending_.load()) return false;
    probe_pending_.store(false);
    ++st_.probes_issued;
    return true;
  }

  // 探测传输的带宽样本（发出→对端回执）。只进带宽窗口，不改启动标定的容量。
  void on_probe(uint64_t bytes, double ms) {
    if (!cfg_.enable || ms <= 0.0 || bytes == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    if ((double)bytes >= cfg_.b_sample_min_mb * mnc::kMB) {
      bwin_bytes_ += (double)bytes;
      bwin_ms_ += ms;
      ++bwin_n_;
    }
  }

  // 回填税快照（§68.7）：tax_bytes = 因迁移而多出来的跨网回填字节（累计），
  // mig_bytes = 累计迁移字节。调用方（MnCoordinator）在每次外环 tick 前喂一次。
  // 一旦有了真实迁移样本就取 **max(实测, 先验)**：先验（seed_tax）来自引擎自己的
  // 成本模型，比首个样本稳；取大更保守（更不愿迁）。
  void on_tax(uint64_t tax_bytes, uint64_t mig_bytes) {
    if (!cfg_.enable) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (mig_bytes > 0) {
      const double r = (double)tax_bytes / (double)mig_bytes;
      tax_ratio_ = mnc::clampd(std::max(r, pred_tax_), 0.0, cfg_.tax_max);
    }
    st_.tax_ratio = tax_ratio_;
  }

  // 先验税（§68.7）：由引擎按成本模型算出，用于**第一次迁移之前**的判据。
  void seed_tax(double t) {
    if (!cfg_.enable) return;
    std::lock_guard<std::mutex> lk(mu_);
    pred_tax_ = mnc::clampd(t, 0.0, cfg_.tax_max);
    tax_ratio_ = pred_tax_;
    st_.tax_ratio = tax_ratio_;
  }

  // 外环推进。qlen/step_ms 由调用方填（step_ms: 每卡每请求步耗时，0=未知）
  void tick(double now_ms, const std::vector<int>& qlen,
            const std::vector<double>& step_ms) {
    if (!cfg_.enable) return;
    std::lock_guard<std::mutex> lk(mu_);
    const double dt = (last_tick_ms_ < 0.0) ? cfg_.period_ms
                                            : std::max(1.0, now_ms - last_tick_ms_);
    last_tick_ms_ = now_ms;
    ++st_.periods;

    // ── 1. B_eff：窗口内 Σbytes/Σms，抗噪靠 EWMA
    double b_raw = st_.b_eff_gbs;
    bool have = false;
    double cong = cong_, mpb = ms_per_mb_;
    if (bwin_n_ > 0 && bwin_ms_ > 0.0) {
      b_raw = (bwin_bytes_ / mnc::kGB) / (bwin_ms_ / 1e3);
      have = true;
      // 拥塞信号：同一运行内的"每 MB 耗时"相对基线的最小值膨胀了几倍。
      // 为什么不用 Q_link：本实现迁移是**串行阻塞**的（发出即等回执），
      // "已发出未落地"的字节恒为 0 ⇒ Q_link 永远 0，AIMD 永远不触发
      // （实测已确认：Q_link=0.0MB 而 reserve 一直被拒）。
      // 用相对膨胀可以在同一运行内排除固定开销（RTT / 对端 memcpy 固定段）。
      mpb = bwin_ms_ / (bwin_bytes_ / mnc::kMB);
      if (ms_per_mb_min_ <= 0.0 || mpb < ms_per_mb_min_)
        ms_per_mb_min_ = mpb;
      else
        ms_per_mb_min_ *= 1.02;  // 基线缓慢回升，避免被历史最小值永久锚定
      cong = mpb / std::max(ms_per_mb_min_, 1e-9);
      cong_ = cong;
      ms_per_mb_ = mpb;
    }
    bwin_bytes_ = bwin_ms_ = 0.0;
    bwin_n_ = 0;
    xfer_sum_bytes_ = xfer_sum_ms_ = 0.0;
    xfer_n_ = 0;
    if (have) {
      b_eff_ = (b_eff_ <= 0.0) ? b_raw
                               : (1.0 - cfg_.b_ewma) * b_eff_ + cfg_.b_ewma * b_raw;
    }
    st_.b_eff_gbs = b_eff_;
    st_.b_eff_raw_gbs = have ? b_raw : b_eff_;

    // ── 1b. 可兑现迁移吞吐 B_xfer：只由 on_xfer（真过网 chunk 端到端）驱动。
    // 这是"我真的搬起来能有多快"的口径，也是状态机的决策输入（见 §3 步）。
    if (xwin_n_ > 0 && xwin_ms_ > 0.0) {
      const double xr = (xwin_bytes_ / mnc::kGB) / (xwin_ms_ / 1e3);
      b_xfer_ = (b_xfer_ <= 0.0)
                    ? xr
                    : (1.0 - cfg_.b_ewma) * b_xfer_ + cfg_.b_ewma * xr;
    }
    xwin_bytes_ = xwin_ms_ = 0.0;
    xwin_n_ = 0;
    st_.b_xfer_gbs = b_xfer_;

    // ── 2. 倾斜度：队列倾斜与每卡步耗时倾斜取大者
    double skew = 1.0, skew_q = 1.0, skew_t = 1.0;
    {
      double qsum = 0.0, qmax = 0.0;
      for (int g = 0; g < n_ && g < (int)qlen.size(); ++g) {
        qsum += (double)qlen[g];
        qmax = std::max(qmax, (double)qlen[g]);
      }
      const double qmean = (n_ > 0) ? qsum / (double)n_ : 0.0;
      if (qmean >= cfg_.skew_min_q) skew_q = qmax / qmean;
      double tmin = 0.0, tmax = 0.0;
      for (int g = 0; g < n_ && g < (int)step_ms.size(); ++g) {
        const double t = step_ms[g];
        if (t <= 0.0) continue;
        if (tmin <= 0.0 || t < tmin) tmin = t;
        tmax = std::max(tmax, t);
      }
      if (tmin > 0.0 && tmax > 0.0) skew_t = tmax / tmin;
      skew = std::max(skew_q, skew_t);
    }
    skew_ = skew;
    st_.skew = skew;
    st_.skew_q = skew_q;
    st_.skew_t = skew_t;

    // ── 2b. 拐点参数化：b_high 随失衡强度缩放（§43：B* ∝ s/(s−1)）
    // s 用步耗时倾斜 skew_t（≈ 慢卡倍数），比队列倾斜更接近物理定义。
    double hi_scale = hi_scale_;
    if (cfg_.skew_param) {
      const double s = std::max(skew_t, 1.15);        // 防 s→1 除零
      const double sref = std::max(cfg_.skew_ref, 1.15);
      double sc = (s / (s - 1.0)) / (sref / (sref - 1.0));
      sc = mnc::clampd(sc, cfg_.skew_scale_min, cfg_.skew_scale_max);
      hi_scale = (hi_scale_ <= 0.0)
                     ? sc
                     : (1.0 - cfg_.skew_scale_ewma) * hi_scale_ +
                           cfg_.skew_scale_ewma * sc;
    }
    hi_scale_ = hi_scale;
    st_.hi_scale = hi_scale;
    const double b_high = cfg_.b_high_gbs * hi_scale;
    st_.b_high_eff_gbs = b_high;

    // ── 2c. 运行期有效带宽高水位与塌陷识别
    // 物理 NIC 不变，但共享通道会被别的实例/checkpoint 挤占 ⇒ b_eff 相对本次
    // 运行的高水位明显下滑。这是"同一带宽下策略仍要变"的运行时依据之一。
    if (b_eff_ > 0.0) {
      if (b_eff_ > b_eff_water_) {
        b_eff_water_ = b_eff_;              // 快速跟上新的更高吞吐
      } else {
        b_eff_water_ *= cfg_.bw_water_forget;  // 极慢遗忘（~35s 半衰）
      }
    }
    const double bw_drop =
        (b_eff_water_ > 1e-9) ? (b_eff_ / b_eff_water_) : 1.0;
    st_.bw_drop = bw_drop;
    if (bw_drop < cfg_.bw_drop_frac) {
      ++drop_streak_;
    } else {
      drop_streak_ = 0;
    }
    st_.drop_streak = drop_streak_;

    // ── 3. 迟滞状态机
    const int prev = phase_;
    int next = prev;
    // 升/降档判据分两个源（§45）：
    //  · 容量 b_cap —— 物理链路能跑多快（大块单向标定）；
    //  · 运行吞吐 b_eff —— 当前实际跑多快，被外部挤占时下滑，决定"此刻要不要退"。
    // 决策判据：**净吞吐 B_net = B_xfer/(1+tax)**（§68.7），而不是裸的 B_xfer。
    // 为什么必须扣税：B_xfer 只测"搬过去有多快"，而 hot 迁移的真代价是**目的端
    // 之后每步都要回原节点取 KV**（§55：≈10× 迁移字节）。loopback TCP 快
    // （B_xfer 可达 8.5 GB/s）会把控制器骗进 S1/S2，实测比纯路由慢 48%。
    // tax = 0 时退化为旧口径（scope=home 等"搬走即本地"的情形自然为 0）。
    // ⚠️ 回落项 b_cap 也必须扣同一个税：它只是 b_xfer 的代理（都是"搬数据多快"），
    // 不扣税就会在**第一次迁移之前**误进 S1——而一次试探就值 ~50%（§68.6）。
    const double tax = cfg_.tax_aware ? tax_ratio_ : 0.0;
    const double denom = 1.0 + tax;
    const double b_net =
        (b_xfer_ > 0.0) ? b_xfer_ / denom
        : (b_cap_ > 0.0) ? b_cap_ / denom
                         : b_eff_ / denom;
    st_.b_net_gbs = b_net;
    const double cap = b_net;
    const double lo = cfg_.b_low_gbs;
    const double hi = b_high;  // 已按失衡强度缩放
    const bool collapsed = (drop_streak_ >= cfg_.bw_drop_periods);
    if (prev == kPhaseIsolate) {
      if (cap >= lo * (1.0 + cfg_.hyst)) {
        next = (cap >= hi * (1.0 + cfg_.hyst) && skew >= cfg_.skew_enter)
                   ? kPhaseOptimistic
                   : kPhaseConservative;
      }
    } else if (prev == kPhaseConservative) {
      if (cap < lo) {
        next = kPhaseIsolate;
      } else if (cap >= hi * (1.0 + cfg_.hyst) && skew >= cfg_.skew_enter) {
        next = kPhaseOptimistic;
      }
    } else {  // S2
      if (cap < lo) {
        next = kPhaseIsolate;
      } else if (cap < hi * (1.0 - cfg_.hyst) || skew < cfg_.skew_exit) {
        next = kPhaseConservative;
      }
    }
    // 运行期有效带宽塌陷（外部挤占共享通道）：逐档回退，保护前台回填。
    // 挤占退去后 b_eff 回升 ⇒ bw_drop 恢复 ⇒ 按上面的规则自动再升档。
    if (collapsed) {
      if (next == kPhaseOptimistic) {
        next = kPhaseConservative;
      } else if (next == kPhaseConservative) {
        next = kPhaseIsolate;
      }
    }
    if (warmup_left_ > 0) {
      --warmup_left_;
      if (warmup_left_ > 0) {  // 预热期内不切档，只留在 S0 观测
        next = kPhaseIsolate;
      }
    }
    phase_ = next;
    if (next != prev) {
      ++st_.switches;
      if (cfg_.verbose) {
        std::fprintf(stderr,
                     "[ctrl %.0fms] phase %s -> %s (cap=%.2f B_net=%.2f "
                     "B_xfer=%.2f tax=%.2f B_eff=%.2f GB/s b_high=%.2f scale=%.2f "
                     "skew=%.2f t_skew=%.2f bw_drop=%.2f)\n",
                     now_ms, mn_phase_name(prev), mn_phase_name(next), cap,
                     b_net, b_xfer_, tax, b_eff_, b_high, hi_scale, skew, skew_t,
                     bw_drop);
      }
    }
    ++st_.phase_hist[phase_];
    if (phase_ == kPhaseIsolate) ++iso_periods_;
    st_.phase = phase_;

    // ── 4. 内环
    // 在途积压 = 累计已签发 − 累计已落地（只算跨节点）
    const double q_link = std::max(0.0, cum_issued_ - cum_landed_);
    q_link_ewma_ = (q_link_ewma_ < 0.0)
                       ? q_link
                       : 0.7 * q_link_ewma_ + 0.3 * q_link;
    st_.q_link_mb = q_link_ewma_ / mnc::kMB;
    st_.cong = cong;
    st_.ms_per_mb = mpb;
    st_.ms_per_mb_base = ms_per_mb_min_;

    // 兑现率：本窗口实占 / 名义满格（前缀共享会让它明显 < 1）
    double eta = 1.0;
    if (win_reqs_ > 0) {
      const double nominal = (double)win_reqs_ * full_req_bytes_;
      const double real = win_landed_ > 0.0 ? win_landed_ : win_issued_;
      if (nominal > 0.0) eta = mnc::clampd(real / nominal, cfg_.eta_min, 1.0);
    }
    eta_ = eta;
    st_.eta = eta;
    win_issued_ = 0.0;
    win_landed_ = 0.0;
    win_reqs_ = 0;

    if (phase_ == kPhaseIsolate) {
      r_target_ = 0.0;  // 真隔离：不放行任何真实迁移
      if (cfg_.probe_enable) {
        // 每隔 probe_periods 个周期请求一次**独立小块探测传输**，
        // 让 S0 能持续取得链路样本而不留下回填税。
        if (--probe_countdown_ <= 0) {
          probe_pending_.store(true);
          probe_countdown_ = std::max(1, cfg_.probe_periods);
          ++st_.probes_armed;
        }
      }
    } else if (phase_ == kPhaseOptimistic) {
      r_target_ = cfg_.r_max_mbps;  // 全速救援
      probe_pending_.store(false);
    } else {
      // 拥塞驱动的 AIMD：延迟膨胀超 cong_hi ⇒ 乘性降速（把链路让给前台
      // 回填）；低于 cong_lo ⇒ 加性提速（试探更高速率）。
      // 这里不用 Q_link：本实现迁移串行阻塞，"在途字节"恒 0（见上文注释）。
      // 本窗口没有迁移样本时**不动**：否则每 tick 都因"看不到拥塞"而提速，
      // 一路顶到 r_max，等于取消限流（实测踩到）。
      const bool congested =
          (have && cong > cfg_.cong_hi) ||
          q_link_ewma_ > cfg_.q_high_mb * mnc::kMB;
      const bool idle = have && cong < cfg_.cong_lo;
      if (congested) {
        r_target_ *= cfg_.beta;
      } else if (idle) {
        r_target_ *= cfg_.alpha;
      }
      r_target_ = mnc::clampd(r_target_, cfg_.r_min_mbps, cfg_.r_max_mbps);
      probe_pending_.store(false);
    }
    // 桶填充率（兑现率补偿）
    r_bucket_ = std::min(r_target_ / std::max(eta, cfg_.eta_min), cfg_.r_max_mbps);
    st_.r_target_mbps = r_target_;
    st_.r_bucket_mbps = r_bucket_;
    // 补额度（上限 = 0.2s 的桶容量，防一次性洪峰）
    tokens_ = std::min(tokens_ + r_bucket_ * mnc::kMB * (dt / 1e3),
                       burst_bytes(r_bucket_));
  }

  // ── 决策查询 ──
  bool allow_steal() const {
    if (!cfg_.enable) return true;
    std::lock_guard<std::mutex> lk(mu_);
    // S0 = 真隔离（探针走独立小块传输，不经这条路）
    return phase_ != kPhaseIsolate;
  }
  bool want_mvcc() const {
    if (!cfg_.enable) return true;
    std::lock_guard<std::mutex> lk(mu_);
    return phase_ == kPhaseOptimistic;
  }
  // 当前处于 S0（此时 allow_steal 只在探针窗口为真）
  bool in_isolate() const {
    if (!cfg_.enable) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return phase_ == kPhaseIsolate;
  }
  MnCtrlStats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    MnCtrlStats s = st_;
    s.phase = phase_;
    return s;
  }
  void note_defer() {
    std::lock_guard<std::mutex> lk(mu_);
    ++st_.reserve_fail;
  }

 private:
  double burst_bytes(double r_mbps) const {
    return r_mbps * mnc::kMB * 0.2;  // 0.2s 的额度
  }

  mutable std::mutex mu_;
  MnCtrlCfg cfg_;
  int n_ = 0;
  double full_req_bytes_ = 1.0;
  int phase_ = kPhaseIsolate;
  int warmup_left_ = 0;
  double b_eff_ = 0.0, skew_ = 1.0;
  double b_xfer_ = 0.0;  // 可兑现迁移吞吐（见 tick §1b）
  double tax_ratio_ = 0.0;  // §68.7 回填税比；决策用 B_net=B_xfer/(1+tax)
  double pred_tax_ = 0.0;   // §68.7 先验税（引擎成本模型，seed_tax 填）
  double b_cap_ = 0.0;  // 启动标定的链路容量（GB/s）
  double last_tick_ms_ = -1.0;
  // 带宽窗口
  double bwin_bytes_ = 0.0, bwin_ms_ = 0.0;
  int bwin_n_ = 0;
  // 决策带宽窗口（只收 on_xfer 的真过网 chunk，不含探针）
  double xwin_bytes_ = 0.0, xwin_ms_ = 0.0;
  int xwin_n_ = 0;
  double xfer_sum_bytes_ = 0.0, xfer_sum_ms_ = 0.0;
  int xfer_n_ = 0;
  // 内环
  double r_target_ = 512.0, r_bucket_ = 512.0, tokens_ = 0.0;
  double cum_issued_ = 0.0, cum_landed_ = 0.0;  // 在途积压用
  double win_issued_ = 0.0, win_landed_ = 0.0;  // 本窗口（eta 用）
  int64_t win_reqs_ = 0;
  double q_link_ewma_ = -1.0;
  double ms_per_mb_min_ = 0.0;
  double cong_ = 1.0, ms_per_mb_ = 0.0;  // 跨窗口保持（无样本时沿用）
  double eta_ = 1.0;
  std::atomic<bool> probe_pending_{false};  // 请求外部做一次独立小块探测
  int probe_countdown_ = 0;
  double hi_scale_ = 1.0;          // b_high 的失衡缩放（EWMA）
  double b_eff_water_ = 0.0;       // b_eff 高水位（识别运行期塌陷）
  int drop_streak_ = 0;
  uint64_t iso_periods_ = 0;
  MnCtrlStats st_{};
};
