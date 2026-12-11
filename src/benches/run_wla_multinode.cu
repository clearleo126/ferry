// run_wla_multinode: Workload A 真多节点执行器（两进程 + 真 socket 数据面）
//
// 用法（两个进程，coordinator 先起）：
//   # node A（协调者，拥有下标 0,1 的卡）
//   ./run_wla_multinode --role coord --gpus 0,1,2,3 --local 0,1
//       --listen 9900 --mode 2 --requests 48 --steps 96 ...
//   # node B（worker，拥有全局下标 2,3 的卡；它本机只有两张卡 ⇒ --devs 0,1）
//   ./run_wla_multinode --role worker --gpus 0,1,2,3 --local 2,3 --devs 0,1
//       --peer 10.0.0.2 --port 9900 --mode 2 --requests 48 --steps 96 ...
//
//   --gpus 是**全局**卡号（两端必须一致，决定迁移/回填的来源与归属）；
//   --devs 是本进程内本地卡的物理 CUDA 设备号（顺序对应 --local）。两机各 2 卡
//   时必须给，否则 worker 会对全局卡号 2,3 调 cudaSetDevice(2/3) 而失败。
//
//   # 单机自检（一个进程、全卡本地、不建链路）：应与 run_wla_multigpu 的
//   # A/C/RR 数字在同一量级（不是逐位——实现不同，但机制应一致）
//   ./run_wla_multinode --role coord --gpus 0,1,2,3 --local 0,1,2,3 --mode 2 ...
//
// ⚠️ 两端的 spec/flag 必须逐项一致（trace、seed、prefix-group…），否则
//    确定性重建产物不同 —— 这是本设计的前提，不一致会静默出错。
//    自动校验：本工具把关键参数打一行 [mn-cfg]，两端对不上时人工核对。
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "runtime/wla_multinode.cuh"

using namespace ferry;

namespace {
// 重试连接：引擎构造（22GB pinned slab / trace 读取）可能比对端 listen 慢 ⇒
// 直接 connect 会 Connection refused。重试到 ~180s（跨机房租卡也够）。
template <typename H>
std::unique_ptr<NodeLink> connect_retry(const std::string& host, int port, H h,
                                        int tries = 180) {
  std::string last;
  for (int i = 0; i < tries; ++i) {
    try {
      return NodeLink::connect(host, port, h, 5000);
    } catch (const std::exception& e) {
      last = e.what();
      if (i % 5 == 0)
        std::fprintf(stderr, "[mn] 连接 %s:%d 第 %d 次失败（%s），重试…\n",
                     host.c_str(), port, i + 1, e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
  throw std::runtime_error("connect_retry 放弃: " + last);
}

struct Args {
  std::string role = "coord";
  std::vector<int> gpus{0, 1, 2, 3};
  std::vector<int> local{0, 1, 2, 3};
  // 本地卡的物理 CUDA 设备号（顺序对应 --local 列表；空 = 与 --gpus 相同）。
  std::vector<int> devs;
  std::string peer, host;
  int port = 9900;
  int port2 = -1;  // §52 迁移数据面独立 socket 的端口（默认 port+1）
  bool mig_link = true;  // §52：是否启用独立迁移 socket（0 = 回退基线单链路）
  bool listen = false;
  int mode = 2;
  int reqs = 48, steps = 96, layers = 28, sel = 64, hot = 128, attn = 8;
  int kv_heads = 4, head_dim = 128, steal_batch = 4;
  int prefix_group = 4, prefix_steps = 8;
  double gap = 20.0, layer_cost_mb = 271.0, slow_at = 0.0;
  std::string skew = "balanced", arrival = "steady";
  std::string kv_mode = "delta", cap_mode = "perreq";
  std::string slow_s, miss_trace;
  // 容量异构（§65）："g:x,g:x"（全局卡号:倍数），如 "0:0.5" 或节点级 "0:0.5,2:0.5"
  std::string hot_scale_s;
  // 派发路由基线（§68）：home（历史）/ rr / wrr（静态加权）/ wll（加权最小负载）。
  // --route-weight 缺省时按 1/slow-gpu 自动给权重（= 给了基线"oracle 权重"）。
  std::string route = "home";
  std::string route_w_s;
  double slo_x = 2.0;  // 相对 SLO：TPOT ≤ slo_x × 本批 p50 视为达标
  double slo_ms = 0.0; // 绝对 SLO 阈值（ms；>0 时优先，跨臂可比）
  // §68：控制器隔离态（S0）的派发路由（rr=复现 §57 / wll=默认）
  std::string ctrl_s0_route = "wll";
  // §68：迁移候选挑选口径（remain=剩余步数最大 / tail=队尾，历史口径）。
  // 实测 remain 只在"无条件大量迁移"档 5/5 更优，在推荐架构（route wll + ctrl）
  // 下中性（1.063，2/5）⇒ **不作默认**，保留为消融开关。
  std::string steal_pick = "tail";
  // §68.7：控制器是否按"回填税"折算决策带宽（B_net = B_xfer/(1+tax)）
  int ctrl_tax = 1;
  std::string len_dist = "equal";
  int len_median = 32;
  double len_sigma = 0.6;
  unsigned long long seed = 42, len_seed = 0;
  bool speed_aware = true;
  // E / mvcc / 拓扑
  double mig_bw = 16.6, cost_scale = 3.0, mig_margin = 2.0, local_bw = 0.0;
  std::string mig_scope = "hot", tax_account = "full";
  std::string len_est = "oracle", miss_est = "oracle";
  int len_prior = 0;
  double miss_prior = 0.0;
  bool remote_tax = false, mvcc = false, lock_wide = false, hier_steal = true;
  bool mig_pipe = true;  // §54：整批多 chunk 先发齐再等待（迁移流水）
  // §70：真 GEMM 口径（用 cuBLAS GEMM 取代 "FMA 假算 + 独立权重读 kernel"）
  bool gemm = false;
  int gemm_k = 4096;
  // 运行时自适应控制器（--ctrl 1）
  int ctrl = 0;
  double ctrl_period_ms = 75.0;
  double ctrl_b_low = 1.0, ctrl_b_high = 2.5, ctrl_hyst = 0.15,
         ctrl_b_ewma = 0.35;
  double ctrl_skew_enter = 1.35, ctrl_skew_exit = 1.20;
  double ctrl_q_high = 64.0, ctrl_q_low = 16.0;
  double ctrl_r_init = 512.0, ctrl_r_min = 256.0, ctrl_r_max = 4096.0;
  double ctrl_alpha = 1.15, ctrl_beta = 0.8, ctrl_r_probe = 16.0;
  int ctrl_warmup = 4, ctrl_probe = 10;
  // §43：拐点参数化到失衡强度；§45：运行期带宽塌陷回退；S0 独立小块探针
  int ctrl_skew_param = 1;
  double ctrl_skew_ref = 2.0;
  double ctrl_bw_drop = 0.55;
  int ctrl_bw_drop_n = 3;
  double ctrl_probe_mb = 4.0;
  // 被动清场：off|recompute|blind|hybrid|select。0 带宽 = 不限速。
  std::string drain = "off";
  int drain_gpu = 0, drain_at = 32, drain_cross = 1;
  double drain_bw = 0, drain_deadline_ms = 0;
  // MoE expert offload 注入（同进程内持续专家权重 H2D；0 = 关）
  double moe_mb = 0.0;
  int moe_dev = -1;            // 全局卡号（默认 = 首个本地卡）
  double moe_period_ms = 0.0;  // 节流（0 = 打满）
  double moe_jitter_ms = 0.0;  // 抖动（打散与 tick 的相位共振；诊断用）
};
}  // namespace

int main(int argc, char** argv) {
  using namespace ferry;
  Args a;
  for (int i = 1; i < argc; ++i) {
    auto nx = [&]() -> const char* { return argv[++i]; };
    auto parse_ints = [&](const char* s, std::vector<int>& out) {
      out.clear();
      std::string t(s);
      size_t p = 0;
      while (p < t.size()) {
        size_t q = t.find(',', p);
        out.push_back(std::atoi(t.substr(p, q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    };
    if (!std::strcmp(argv[i], "--role")) a.role = nx();
    else if (!std::strcmp(argv[i], "--gpus")) parse_ints(nx(), a.gpus);
    else if (!std::strcmp(argv[i], "--local")) parse_ints(nx(), a.local);
    else if (!std::strcmp(argv[i], "--devs")) parse_ints(nx(), a.devs);
    else if (!std::strcmp(argv[i], "--peer")) { a.peer = nx(); }
    else if (!std::strcmp(argv[i], "--port")) a.port = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--port2")) a.port2 = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--mig-link")) a.mig_link = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--listen")) { a.listen = true; a.port = std::atoi(nx()); }
    else if (!std::strcmp(argv[i], "--mode")) a.mode = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--requests")) a.reqs = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--steps")) a.steps = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--layers")) a.layers = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--sel")) a.sel = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--hot")) a.hot = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--attn")) a.attn = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--kv-heads")) a.kv_heads = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--head-dim")) a.head_dim = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--steal-batch")) a.steal_batch = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--prefix-group")) a.prefix_group = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--prefix-steps")) a.prefix_steps = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--gap")) a.gap = std::atof(nx());
    else if (!std::strcmp(argv[i], "--layer-cost-mb")) a.layer_cost_mb = std::atof(nx());
    else if (!std::strcmp(argv[i], "--slow-gpu")) a.slow_s = nx();
    else if (!std::strcmp(argv[i], "--slow-at")) a.slow_at = std::atof(nx());
    else if (!std::strcmp(argv[i], "--hot-scale")) a.hot_scale_s = nx();
    else if (!std::strcmp(argv[i], "--route")) a.route = nx();
    else if (!std::strcmp(argv[i], "--route-weight")) a.route_w_s = nx();
    else if (!std::strcmp(argv[i], "--slo-x")) a.slo_x = std::atof(nx());
    else if (!std::strcmp(argv[i], "--slo-ms")) a.slo_ms = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-s0-route")) a.ctrl_s0_route = nx();
    else if (!std::strcmp(argv[i], "--steal-pick")) a.steal_pick = nx();
    else if (!std::strcmp(argv[i], "--ctrl-tax")) a.ctrl_tax = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--skew")) a.skew = nx();
    else if (!std::strcmp(argv[i], "--arrival")) a.arrival = nx();
    else if (!std::strcmp(argv[i], "--kv-mode")) a.kv_mode = nx();
    else if (!std::strcmp(argv[i], "--cap-mode")) a.cap_mode = nx();
    else if (!std::strcmp(argv[i], "--miss-trace")) a.miss_trace = nx();
    else if (!std::strcmp(argv[i], "--len-dist")) a.len_dist = nx();
    else if (!std::strcmp(argv[i], "--len-median")) a.len_median = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--len-sigma")) a.len_sigma = std::atof(nx());
    else if (!std::strcmp(argv[i], "--len-seed")) a.len_seed = std::strtoull(nx(), nullptr, 10);
    else if (!std::strcmp(argv[i], "--seed")) a.seed = std::strtoull(nx(), nullptr, 10);
    else if (!std::strcmp(argv[i], "--speed-aware")) a.speed_aware = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--mig-bw")) a.mig_bw = std::atof(nx());
    else if (!std::strcmp(argv[i], "--cost-scale")) a.cost_scale = std::atof(nx());
    else if (!std::strcmp(argv[i], "--mig-margin")) a.mig_margin = std::atof(nx());
    else if (!std::strcmp(argv[i], "--local-bw")) a.local_bw = std::atof(nx());
    else if (!std::strcmp(argv[i], "--mig-scope")) a.mig_scope = nx();
    else if (!std::strcmp(argv[i], "--tax-account")) a.tax_account = nx();
    else if (!std::strcmp(argv[i], "--len-est")) a.len_est = nx();
    else if (!std::strcmp(argv[i], "--miss-est")) a.miss_est = nx();
    else if (!std::strcmp(argv[i], "--len-prior")) a.len_prior = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--miss-prior")) a.miss_prior = std::atof(nx());
    else if (!std::strcmp(argv[i], "--remote-tax")) a.remote_tax = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--mvcc")) a.mvcc = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--steal-lock-wide")) a.lock_wide = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--hier-steal")) a.hier_steal = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--mig-pipe")) a.mig_pipe = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--gemm")) a.gemm = std::atoi(nx()) != 0;
    else if (!std::strcmp(argv[i], "--gemm-k")) a.gemm_k = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl")) a.ctrl = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl-period-ms")) a.ctrl_period_ms = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-b-low")) a.ctrl_b_low = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-b-high")) a.ctrl_b_high = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-hyst")) a.ctrl_hyst = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-b-ewma")) a.ctrl_b_ewma = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-skew-enter")) a.ctrl_skew_enter = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-skew-exit")) a.ctrl_skew_exit = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-q-high")) a.ctrl_q_high = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-q-low")) a.ctrl_q_low = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-r-init")) a.ctrl_r_init = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-r-min")) a.ctrl_r_min = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-r-max")) a.ctrl_r_max = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-alpha")) a.ctrl_alpha = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-beta")) a.ctrl_beta = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-r-probe")) a.ctrl_r_probe = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-warmup")) a.ctrl_warmup = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl-probe")) a.ctrl_probe = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl-skew-param")) a.ctrl_skew_param = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl-skew-ref")) a.ctrl_skew_ref = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-bw-drop")) a.ctrl_bw_drop = std::atof(nx());
    else if (!std::strcmp(argv[i], "--ctrl-bw-drop-n")) a.ctrl_bw_drop_n = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--ctrl-probe-mb")) a.ctrl_probe_mb = std::atof(nx());
    else if (!std::strcmp(argv[i], "--drain")) a.drain = nx();
    else if (!std::strcmp(argv[i], "--drain-gpu")) a.drain_gpu = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--drain-at")) a.drain_at = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--drain-bw")) a.drain_bw = std::atof(nx());
    else if (!std::strcmp(argv[i], "--drain-deadline-ms")) a.drain_deadline_ms = std::atof(nx());
    else if (!std::strcmp(argv[i], "--drain-cross")) a.drain_cross = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--moe-mb")) a.moe_mb = std::atof(nx());
    else if (!std::strcmp(argv[i], "--moe-dev")) a.moe_dev = std::atoi(nx());
    else if (!std::strcmp(argv[i], "--moe-period-ms")) a.moe_period_ms = std::atof(nx());
    else if (!std::strcmp(argv[i], "--moe-jitter-ms")) a.moe_jitter_ms = std::atof(nx());
    else {
      std::fprintf(stderr, "未知参数 %s\n", argv[i]);
      return 2;
    }
  }
  if (a.kv_mode != "delta") {
    std::fprintf(stderr, "多节点版当前只支持 --kv-mode delta\n");
    return 2;
  }
  if (a.mode != 0 && a.mode != 2 && a.mode != 3 && a.mode != 5) {
    std::fprintf(stderr, "多节点版当前只支持 --mode 0(A)/2(C)/3(E)/5(RR)\n");
    return 2;
  }
  if (a.ctrl && a.mode != 2 && a.mode != 3) {
    std::fprintf(stderr, "--ctrl 需要 --mode 2/3（要有窃取路径）\n");
    return 2;
  }
  // S2 需要 mvcc 能力：这里只打开"允许"，实际是否使用由控制器每 tick 决定
  if (a.ctrl && !a.mvcc) a.mvcc = true;
  if (!a.miss_trace.empty()) setenv("FERRY_MISS_TRACE", a.miss_trace.c_str(), 1);

  // ── MissSpec（两端必须一致）──
  MissSpec sp;
  sp.num_requests = a.reqs;
  sp.num_layers = a.layers;
  sp.steps = a.steps;
  sp.sel_blocks = a.sel;
  sp.hot_blocks = a.hot;
  sp.kv_heads = a.kv_heads;
  sp.head_dim = a.head_dim;
  sp.arrival = a.arrival;
  sp.seed = a.seed;
  sp.prefix_group = a.prefix_group;
  sp.prefix_steps = a.prefix_steps;
  sp.cap_mode = (a.cap_mode == "perreq") ? 1 : 0;
  sp.own_carry = 0;
  if (a.len_dist != "equal") {
    std::mt19937_64 rng(a.len_seed ? a.len_seed : a.seed);
    std::lognormal_distribution<double> d(std::log((double)a.len_median),
                                          a.len_sigma);
    sp.len.resize((size_t)a.reqs);
    for (int r = 0; r < a.reqs; ++r) {
      int v = (int)std::llround(d(rng));
      v = std::max(1, std::min(v, a.steps));
      sp.len[(size_t)r] = v;
    }
  }
  // trace（两端各自重建）
  bool real = false;
  MissTrace tr = mn::prepare_trace(sp, &real);

  // ── 拓扑 ──
  const int n = (int)a.gpus.size();
  std::vector<bool> local(n, false);
  for (int gi : a.local) {
    if (gi < 0 || gi >= n) {
      std::fprintf(stderr, "--local 下标越界\n");
      return 2;
    }
    local[gi] = true;
  }
  // 节点 id：本进程拥有的卡 = node 0，其余 = node 1（两端各自算 ⇒ 一致）
  std::vector<int> node_of(n, 0);
  for (int g = 0; g < n; ++g) node_of[g] = local[g] ? 0 : 1;
  // 全局卡号 → 本机物理设备号（--devs 按 --local 的顺序给；缺省与 --gpus 相同）
  std::vector<int> dev(n, 0);
  {
    int k = 0;
    for (int g = 0; g < n; ++g) {
      if (!local[g]) continue;
      dev[g] = a.devs.empty() ? a.gpus[g] : a.devs[k];
      ++k;
    }
    if (!a.devs.empty() && (int)a.devs.size() != k) {
      std::fprintf(stderr, "--devs 个数(%zu) 必须等于本地卡数(%d)\n",
                   a.devs.size(), k);
      return 2;
    }
  }

  std::vector<double> slow_mult(n, 1.0);
  if (!a.slow_s.empty()) {
    int g = -1;
    double m = 1.0;
    if (std::sscanf(a.slow_s.c_str(), "%d:%lf", &g, &m) != 2 || g < 0 ||
        g >= n || m <= 0.0) {
      std::fprintf(stderr, "--slow-gpu 需要 \"卡下标:倍数\"\n");
      return 2;
    }
    slow_mult[g] = m;
  }
  // --hot-scale 解析（§65）："g:x[,g:x]"，g 为全局卡号（与 --gpus 同序号）。
  // 两进程（coord/worker）传同一份，故对"哪张卡小"判断一致。
  std::vector<double> hot_scale((size_t)n, 1.0);
  if (!a.hot_scale_s.empty()) {
    std::string s = a.hot_scale_s;
    size_t pos = 0;
    while (pos <= s.size()) {
      const size_t comma = s.find(',', pos);
      const std::string tok =
          s.substr(pos, comma == std::string::npos ? std::string::npos
                                                   : comma - pos);
      if (!tok.empty()) {
        int g = -1;
        double x = 1.0;
        if (std::sscanf(tok.c_str(), "%d:%lf", &g, &x) != 2 || g < 0 || g >= n ||
            x <= 0.0) {
          std::fprintf(stderr,
                       "--hot-scale 需要 \"卡下标:倍数\"（可逗号分隔），"
                       "如 0:0.5 或 0:0.5,2:0.5（下标 0..%d）\n", n - 1);
          return 2;
        }
        hot_scale[(size_t)g] = x;
      }
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  // --route（§68）：派发基线的唯一开关。缺省 home = 历史行为（逐位不变）。
  int route_id = 0;
  if (a.route == "rr") route_id = 1;
  else if (a.route == "wrr") route_id = 2;
  else if (a.route == "wll") route_id = 3;
  else if (a.route != "home") {
    std::fprintf(stderr, "--route 需要 home|rr|wrr|wll\n");
    return 2;
  }
  if (route_id && a.skew == "imbalanced") {
    // 让路由决定落点 ⇒ 必须关掉排程里的预置归属，否则两组失衡叠加
    a.skew = "balanced";
    std::fprintf(stderr,
                 "[mn] --route≠home ⇒ --skew 强制 balanced（落点交给路由）\n");
  }
  std::vector<double> route_w((size_t)n, 1.0);
  if (!a.route_w_s.empty()) {
    std::string s = a.route_w_s;
    size_t pos = 0;
    while (pos <= s.size()) {
      const size_t comma = s.find(',', pos);
      const std::string tok =
          s.substr(pos, comma == std::string::npos ? std::string::npos
                                                   : comma - pos);
      if (!tok.empty()) {
        int g = -1;
        double x = 1.0;
        if (std::sscanf(tok.c_str(), "%d:%lf", &g, &x) != 2 || g < 0 || g >= n ||
            x <= 0.0) {
          std::fprintf(stderr, "--route-weight 需要 \"卡下标:权重\"（逗号分隔）\n");
          return 2;
        }
        route_w[(size_t)g] = x;
      }
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  } else if (route_id >= 2) {
    // 缺省权重 = 1/slow 因子（把"哪个卡慢"的 oracle 知识直接送给基线，
    // 对 Ferry 是不利假设 ⇒ 结论更保守）。
    for (int g = 0; g < n; ++g) route_w[(size_t)g] = 1.0 / slow_mult[g];
  }

  AdaptiveBatchPolicy bpol;
  mn::MnPolicy mp;
  mp.b_ref_gbs = a.mig_bw;
  mp.b_local_gbs = a.local_bw;
  mp.cost_scale = a.cost_scale;
  mp.margin = a.mig_margin;
  mp.remote_tax = a.remote_tax;
  mp.tax_legacy = (a.tax_account == "legacy");
  mp.mvcc = a.mvcc;
  mp.mig_pipe = a.mig_pipe;
  mp.lock_wide = a.lock_wide;
  mp.hier_steal = a.hier_steal;
  mp.trace_hit_rate = tr.hit_rate;
  mp.mig_scope = (a.mig_scope == "home") ? 1 : (a.mig_scope == "auto") ? 2 : 0;
  if (a.len_est == "budget") mp.len_est = 1;
  else if (a.len_est == "median") mp.len_est = 2;
  else if (a.len_est == "quantile") mp.len_est = 3;
  else mp.len_est = 0;
  mp.miss_est = (a.miss_est == "window") ? 1 : 0;
  mp.len_prior = a.len_prior ? a.len_prior : a.len_median;
  mp.miss_prior_hit = a.miss_prior;
  {
    MnCtrlCfg& cc = mp.ctrl;
    cc.enable = a.ctrl != 0;
    cc.period_ms = a.ctrl_period_ms;
    cc.b_low_gbs = a.ctrl_b_low;
    cc.b_high_gbs = a.ctrl_b_high;
    cc.hyst = a.ctrl_hyst;
    cc.b_ewma = a.ctrl_b_ewma;
    cc.skew_enter = a.ctrl_skew_enter;
    cc.skew_exit = a.ctrl_skew_exit;
    cc.q_high_mb = a.ctrl_q_high;
    cc.q_low_mb = a.ctrl_q_low;
    cc.r_init_mbps = a.ctrl_r_init;
    cc.r_min_mbps = a.ctrl_r_min;
    cc.r_max_mbps = a.ctrl_r_max;
    cc.alpha = a.ctrl_alpha;
    cc.beta = a.ctrl_beta;
    cc.r_probe_mbps = a.ctrl_r_probe;
    cc.warmup_periods = a.ctrl_warmup;
    cc.probe_periods = a.ctrl_probe;
    cc.skew_param = a.ctrl_skew_param != 0;
    cc.skew_ref = a.ctrl_skew_ref;
    cc.bw_drop_frac = a.ctrl_bw_drop;
    cc.bw_drop_periods = a.ctrl_bw_drop_n;
    cc.probe_mb = a.ctrl_probe_mb;
    cc.tax_aware = a.ctrl_tax != 0;  // §68.7 回填税折算
    cc.verbose = true;
  }

  const bool all_local = [&] {
    for (int g = 0; g < n; ++g)
      if (!local[g]) return false;
    return true;
  }();

  std::string ln, gn, dn;
  for (int i = 0; i < n; ++i) {
    if (i) { ln += ','; gn += ','; dn += ','; }
    ln += local[i] ? "1" : "0";
    gn += std::to_string(a.gpus[i]);
    dn += std::to_string(dev[i]);
  }
  std::printf(
      "[mn-cfg] role=%s gpus=%s devs=%s islocal=%s mode=%d kv=%s reqs=%d steps=%d "
      "layers=%d sel=%d hot=%d prefix=grp%d/stp%d cap=%s trace=%s len=%s "
      "steal-batch=%d lcost=%.0fMB slow=%s spd=%d mig-bw=%.1f cost-scale=%.2f "
      "margin=%.1f lbw=%.1f scope=%s tax=%s rtax=%d lense=%s missest=%s "
      "mprior=%.2f mvcc=%d lock=%s pipe=%d hier=%d ctrl=%d(blow=%.1f bhigh=%.1f "
      "per=%.0fms r=%.0f..%.0f probe=%.0f) miglink=%d(p2=%d)\n",
      a.role.c_str(), gn.c_str(), dn.c_str(), ln.c_str(), a.mode,
      a.kv_mode.c_str(),
      a.reqs, a.steps, a.layers, a.sel, a.hot, a.prefix_group,
      a.prefix_steps, a.cap_mode.c_str(), real ? "real" : "synthetic",
      a.len_dist.c_str(), a.steal_batch, a.layer_cost_mb,
      a.slow_s.empty() ? "none" : a.slow_s.c_str(), (int)a.speed_aware,
      a.mig_bw, a.cost_scale, a.mig_margin, a.local_bw, a.mig_scope.c_str(),
      a.tax_account.c_str(), (int)a.remote_tax, a.len_est.c_str(),
      a.miss_est.c_str(), a.miss_prior, (int)a.mvcc,
      a.lock_wide ? "wide" : "narrow", (int)a.mig_pipe, (int)a.hier_steal, a.ctrl,
      a.ctrl_b_low, a.ctrl_b_high, a.ctrl_period_ms, a.ctrl_r_min,
      a.ctrl_r_max, a.ctrl_r_probe, (int)a.mig_link,
      (a.port2 > 0) ? a.port2 : a.port + 1);
  {
    std::printf("[mn-route] route=%s", a.route.c_str());
    for (int g = 0; g < n; ++g) std::printf(" w%d=%.3f", g, route_w[(size_t)g]);
    std::printf(" slo_x=%.2f", a.slo_x);
    std::printf(" s0=%s pick=%s tax=%d refill=%s gemm=%d(K=%d)\n",
                a.ctrl_s0_route.c_str(), a.steal_pick.c_str(), a.ctrl_tax,
                std::getenv("FERRY_REFILL_DIRECT") ? "direct" : "channel",
                (int)a.gemm, a.gemm_k);
  }
  std::fflush(stdout);

  if (a.role == "worker") {
    mn::MnWorker wk(dev, local, sp, a.attn, a.layer_cost_mb, a.gemm, a.gemm_k);
    if (!all_local) {
      auto h = [&wk](uint32_t t, const char* d, size_t n) { wk.on_frame(t, d, n); };
      const int p2 = (a.port2 > 0) ? a.port2 : a.port + 1;
      if (a.listen) {
        wk.attach(NodeLink::accept_one(a.port, h));
        if (a.mig_link) wk.attach_mig(NodeLink::accept_one(p2, h));  // §52
      } else {
        if (a.peer.empty()) {
          std::fprintf(stderr, "worker 需要 --peer 或 --listen\n");
          return 2;
        }
        wk.attach(connect_retry(a.peer, a.port, h));
        if (a.mig_link) wk.attach_mig(connect_retry(a.peer, p2, h));  // §52
      }
    }
    wk.serve();
    wk.print_stats();
    std::fprintf(stderr, "[mn] worker 退出\n");
    return 0;
  }

  // ── coordinator ──
  mn::MnCoordinator co(dev, local, node_of, sp, tr, a.mode, WlaKvMode::Delta,
                       bpol, mp, a.steal_batch, a.attn, a.layer_cost_mb, slow_mult,
                       a.slow_at, a.speed_aware,
                       /*rr=*/a.mode == 5 && route_id == 0, hot_scale,
                       route_id, route_w, a.gemm, a.gemm_k);
  co.set_slo_x(a.slo_x);
  co.set_slo_ms(a.slo_ms);
  if (a.ctrl_s0_route != "rr" && a.ctrl_s0_route != "wll") {
    std::fprintf(stderr, "--ctrl-s0-route 需要 rr|wll\n");
    return 2;
  }
  co.set_s0_wll(a.ctrl_s0_route == "wll");
  if (a.steal_pick != "remain" && a.steal_pick != "tail") {
    std::fprintf(stderr, "--steal-pick 需要 remain|tail\n");
    return 2;
  }
  co.set_pick_remain(a.steal_pick == "remain");
  co.set_run_params(a.skew, a.arrival, a.gap);
  int drain_arm = 0;
  if (a.drain == "off") drain_arm = 0;
  else if (a.drain == "recompute") drain_arm = 1;
  else if (a.drain == "blind") drain_arm = 2;
  else if (a.drain == "hybrid") drain_arm = 3;
  else if (a.drain == "select") drain_arm = 4;
  else {
    std::fprintf(stderr, "--drain 需要 off|recompute|blind|hybrid|select\n");
    return 2;
  }
  if (drain_arm && a.mode != 2)
    std::fprintf(stderr,
                 "[mn-drain] 建议 --mode 2 --route home：要有 LRU 才能区分死块和共享块。"
                 "均衡窃取在清场运行里会关掉。\n");
  co.set_drain(drain_arm, a.drain_gpu, a.drain_at, a.drain_bw,
               a.drain_deadline_ms, a.drain_cross);
  std::printf(
      "[mn-drain-cfg] arm=%s gpu=%d at=%d bw=%.2f deadline=%.0f cross=%d\n",
      a.drain.c_str(), a.drain_gpu, a.drain_at, a.drain_bw, a.drain_deadline_ms,
      a.drain_cross);
  std::fflush(stdout);
  // MoE expert offload 注入：在**本进程内**持续拉专家权重（与 refill 共享 CE/PCIe）
  if (a.moe_mb > 0.0) {
    const int g = (a.moe_dev >= 0) ? a.moe_dev : (a.local.empty() ? -1 : a.local[0]);
    co.start_moe_offload(g, a.moe_mb, a.moe_period_ms, a.moe_jitter_ms);
    std::printf("[mn-moe-cfg] dev=%d mb=%.0f period=%.1fms\n", g, a.moe_mb,
                a.moe_period_ms);
    std::fflush(stdout);
  }
  if (!all_local) {
    auto h = [&co](uint32_t t, const char* d, size_t n) { co.on_frame(t, d, n); };
    const int p2 = (a.port2 > 0) ? a.port2 : a.port + 1;
    if (a.listen) {
      co.attach(NodeLink::accept_one(a.port, h));
      if (a.mig_link) co.attach_mig(NodeLink::accept_one(p2, h));  // §52
    } else {
      if (a.peer.empty()) {
        std::fprintf(stderr, "coord 需要 --peer 或 --listen\n");
        return 2;
      }
      co.attach(connect_retry(a.peer, a.port, h));
      if (a.mig_link) co.attach_mig(connect_retry(a.peer, p2, h));  // §52
    }
  }
  const mn::MnStats st = co.run();
  const char* nm = (a.mode == 0)   ? "static-A"
                   : (a.mode == 5) ? "roundrobin-RR"
                   : (a.mode == 3) ? "costaware-E"
                                   : "ferry-C";
  std::printf(
      "  %-13s makespan=%9.2fms steps/s=%7.1f p50=%7.3f p99=%8.3f "
      "steals=%5llu(ref=%4llu) migr=%8.1fMB(%3llu reqs) refill=%8llu seg "
      "%8.2fMB imb=%.3f\n",
      nm, st.makespan_ms, st.throughput_steps, st.p50_step_ms, st.p99_step_ms,
      (unsigned long long)st.steals, (unsigned long long)st.steal_refused,
      st.migrated_bytes / 1048576.0, (unsigned long long)st.migrated_reqs,
      (unsigned long long)st.refill_events, st.refill_bytes / 1048576.0,
      st.imbalance);
  std::printf(
      "  => [mn-tpot] p50=%.3fms p99=%.3fms max=%.3fms | SLO(≤%.3fms) "
      "达标=%.3f route=%s\n",
      st.tpot_p50_ms, st.tpot_p99_ms, st.tpot_max_ms,
      (a.slo_ms > 0.0) ? a.slo_ms : a.slo_x * st.tpot_p50_ms, st.slo_frac,
      a.route.c_str());
  std::printf(
      "  => [mn-net] ctrl=%.2fMB mig=%.2fMB refill=%.2fMB home=%.2fMB "
      "(mig_msgs=%llu refill_reqs=%llu) | mvcc: inflight=%llu stepsAhead=%llu "
      "| all_local=%d lock=%s mvcc=%d\n",
      st.ctrl_bytes / 1048576.0, st.mig_net_bytes / 1048576.0,
      st.refill_net_bytes / 1048576.0, st.home_bytes / 1048576.0,
      (unsigned long long)st.mig_msgs, (unsigned long long)st.refill_reqs,
      (unsigned long long)st.mvcc_inflight,
      (unsigned long long)st.mvcc_steps_ahead, (int)all_local,
      a.lock_wide ? "wide" : "narrow", (int)a.mvcc);
  std::printf(
      "  => [mn-link] ctrl_tx=%.1fMB ctrl_rx=%.1fMB | mig_tx=%.1fMB "
      "mig_rx=%.1fMB | xfers=%llu(pipe=%llu defer=%llu) 平均%.1f chunk/批\n",
      co.ctrl_tx_bytes() / 1048576.0, co.ctrl_rx_bytes() / 1048576.0,
      co.mig_tx_bytes() / 1048576.0, co.mig_rx_bytes() / 1048576.0,
      (unsigned long long)co.mig_xfer_n(),
      (unsigned long long)co.mig_pipe_xfer_n(),
      (unsigned long long)co.mig_defer_n(),
      (st.migseg_n > 0 && co.mig_xfer_n() > 0)
          ? (double)st.migseg_n / (double)co.mig_xfer_n()
          : 0.0);
  if (st.migseg_n > 0) {
    // 迁移吞吐分段（诊断 0.42GB/s 的构成）。各段合计 ≈ wait+send+build+gather。
    const double n = (double)st.migseg_n;
    const double tot = st.migseg_gather_ms + st.migseg_build_ms +
                       st.migseg_send_ms + st.migseg_wait_ms;
    const double mb = st.migseg_bytes / 1048576.0;
    std::printf(
        "  => [mn-migseg] n=%llu %.1fMB | gather=%.2fms(%.0f%%) "
        "build=%.2fms(%.0f%%) send=%.2fms(%.0f%%) wait=%.2fms(%.0f%%) | "
        "每chunk %.2fms(%.2fMB) 吞吐(除wait)=%.2f GB/s 吞吐(含wait)=%.2f GB/s\n",
        (unsigned long long)st.migseg_n, mb, st.migseg_gather_ms,
        100.0 * st.migseg_gather_ms / tot, st.migseg_build_ms,
        100.0 * st.migseg_build_ms / tot, st.migseg_send_ms,
        100.0 * st.migseg_send_ms / tot, st.migseg_wait_ms,
        100.0 * st.migseg_wait_ms / tot, tot / n, mb / n,
        (mb / 1024.0) / ((tot - st.migseg_wait_ms) / 1e3),
        (mb / 1024.0) / (tot / 1e3));
  }
  std::printf(
      "  => [mn-rx] frames=%llu(ack=%llu) busy=%.0fms/%.0fms(%.0f%%) | "
      "rx=%.0fMB 其中 refill=%.0fMB(%.0f%%)\n",
      (unsigned long long)st.rx_frames, (unsigned long long)st.rx_ack_frames,
      st.rx_busy_ms, st.makespan_ms,
      100.0 * st.rx_busy_ms / (st.makespan_ms > 0 ? st.makespan_ms : 1),
      st.rx_bytes / 1048576.0, st.rf_bytes_in / 1048576.0,
      100.0 * st.rf_bytes_in / (st.rx_bytes > 0 ? (double)st.rx_bytes : 1));
  if (st.drain_arm) {
    const char* anm = st.drain_arm == 1   ? "recompute"
                      : st.drain_arm == 2 ? "blind"
                      : st.drain_arm == 3 ? "hybrid"
                                          : "select";
    std::printf(
        "  => [mn-drain] arm=%s gpu=%d dest=%d cross=%d trigger=%.1fms "
        "vacant=%.1fms moved_tail=%.1fms dest_tail=%.1fms bytes=%.2fMB "
        "moved=%llu ship=%llu drop=%llu excl=%llu shared=%llu dead=%llu "
        "bw=%.2f deadline=%s\n",
        anm, st.drain_gpu, st.drain_dest, st.drain_cross, st.drain_trigger_ms,
        st.drain_ms, st.drain_moved_tail_ms, st.drain_dest_tail_ms,
        st.drain_bytes / 1048576.0, (unsigned long long)st.drain_moved,
        (unsigned long long)st.drain_ship_reqs,
        (unsigned long long)st.drain_drop_reqs,
        (unsigned long long)st.drain_excl, (unsigned long long)st.drain_shared,
        (unsigned long long)st.drain_dead, st.drain_bw_gbs,
        st.drain_deadline_met < 0 ? "unset"
        : st.drain_deadline_met   ? "met"
                                  : "miss");
  }
  if (a.ctrl) {
    const MnCtrlStats& c = st.ctrl;
    std::printf(
        "  => [mn-ctrl] phase=%s periods=%llu switches=%llu "
        "B_cap=%.2fGB/s B_net=%.2f B_xfer=%.2f tax=%.2f B_eff=%.2f(raw %.2f) B_high=%.2f(scale %.2f) "
        "skew=%.2f(q%.2f/t%.2f) bw_drop=%.2f(streak %d) "
        "cong=%.2f(%.2f/%.2f ms/MB) Q_link=%.1fMB R=%.0fMB/s(bucket %.0f) "
        "eta=%.2f | reserve ok=%llu fail=%llu probe=%llu/issued %llu | "
        "hist S0/S1/S2=%llu/%llu/%llu\n",
        mn_phase_name(c.phase), (unsigned long long)c.periods,
        (unsigned long long)c.switches, c.b_cap_gbs, c.b_net_gbs, c.b_xfer_gbs,
        c.tax_ratio, c.b_eff_gbs,
        c.b_eff_raw_gbs, c.b_high_eff_gbs, c.hi_scale,
        c.skew, c.skew_q, c.skew_t, c.bw_drop, c.drop_streak,
        c.cong, c.ms_per_mb,
        c.ms_per_mb_base, c.q_link_mb, c.r_target_mbps, c.r_bucket_mbps,
        c.eta, (unsigned long long)c.reserve_ok,
        (unsigned long long)c.reserve_fail, (unsigned long long)c.probes_armed,
        (unsigned long long)c.probes_issued,
        (unsigned long long)c.phase_hist[0],
        (unsigned long long)c.phase_hist[1],
        (unsigned long long)c.phase_hist[2]);
  }
  co.print_moe_stats();
  std::fflush(stdout);
  return 0;
}
