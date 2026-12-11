# `--slow-gpu` 降速机制消融：慢卡慢在 HBM 读，不在计算（2026-12-03）

**性质**：机制消融，n=5 筛选级。目的 = 回答"decode 是 memory-bound，用
计算手段能否做出 2×/3× 慢卡"，并钉死 `--slow-gpu` 的 M 作用在哪条路径上。

产物 `/data1/ferry_artifacts/slowgpu_ablation/`（`run_ablation_m.sh` / `parse_ablation.py`）。
平台：本机 4×3090，单进程 `run_wla_multigpu`，**只跑 RR 臂**（`--modes 5`，不迁移）
⇒ makespan 直接反映"慢卡让负载慢多少"，不受迁移策略干扰。
与 §43/§47 的 COMMON 逐字一致（`--layers 28 --sel 64 --hot 128 --attn 8`，
B=5，`--mig-bw/--vchan-bw 5`，`--mvcc 0`）。

## 0. 结论（先写死）

> **`--slow-gpu` 的降速几乎全部来自 HBM 读放大，与计算无关。**
>
> | M | lc271（含 HBM 读） | lc0（关 HBM 读，只剩 attn FMA） |
> |---|---|---|
> | 1 | 1.00× (2883ms) | 1.00× (1744ms) |
> | 2 | 1.22× (3507ms) | — |
> | 4 | 1.86× (5357ms) | **0.97×** (1685ms) |
> | 8 | **3.09×** (8908ms) | **0.90×** (1562ms) |
>
> ⇒ 关掉 HBM 读后 `--slow-gpu` **完全失效**（M=8 仍 0.90×，甚至略快）。
> ⇒ **慢卡的物理来源是"HBM 读量 ×M" ≈ "HBM 带宽降到 1/M"**，不是算力。

## 1. 机制（代码事实）

`--slow-gpu M` 的 `tick_slow = M` 同时作用于两处：

1. **attn 的 FMA 循环**（`wla_attn_kernel` 的 `iters`）——纯寄存器计算，
   [wla_multigpu.cuh](../src/runtime/wla_multigpu.cuh#L96-L103)：
   ```
   float v = __half2float(in[i]);                    // 访存 1 次
   for (int k = 0; k < iters; ++k) v = fmaf(...);    // 纯寄存器 FMA，不重新访存
   ```
2. **每 tick 的权重 HBM 读量**（`wla_tick_cost_kernel` 的 `loops = L × M`），
   [wla_multigpu.cuh](../src/runtime/wla_multigpu.cuh#L3044-L3050)：
   ```
   const int loops = max(1, llround(L * tick_slow));   // ← 也乘了 M
   wla_tick_cost_kernel<<<...>>>(cost_buf(g), n4, loops, sink);
   ```
   该 kernel 每遍真读 `layer_cost_bytes_` 字节（`uint4 v = p[j]`，防优化删读）⇒
   总 HBM 读 = `layer_cost_mb × L × M`。

**消融设计**：用 `--layer-cost-mb 0` 关掉第 2 条（`layer_cost_on()==false`），
只留第 1 条。若降速消失 ⇒ 慢因在 HBM 侧。

## 2. 读数

**① 降速 100% 来自 HBM 读侧**：lc0 下（M=4/8）降速比 0.97×/0.90×，即
**计算放大对 makespan 无正效果**（甚至略快，见边界）。

**② HBM 读是 step 的主要成分**：lc0_m1 / lc271_m1 = 1744 / 2883 = **0.60×**
⇒ 权重读占 step 约 **40%**。这印证了引擎注释里的标定（真实 decode 每层
成本 ~98% 是权重读取，与 KV 长度几乎无关）。

**③ M 与整体降速近似线性（略超）**：1.00 → 1.22 → 1.86 → 3.09
（M=1/2/4/8）⇒ **要整体 2× 用 M≈5，要 3× 用 M≈8**。

## 3. 对主线的直接含义（回答"memory-bound 能否做慢卡"）

- **纯计算降速（锁 SM 频率 `-lgc`、加 FMA）在 memory-bound 下无效** —— 已由
  lc0 的 0.97×/0.90× 直接证实。此前"用 `-lgc` 造慢卡"的建议**作废**。
- **但 `--slow-gpu` 不是计算降速**：它放大每 tick 的权重 HBM 读量，等效于
  **"该卡 HBM 带宽降到 1/M"** ⇒ 与 memory-bound 的 decode **完全对齐**。
- ⇒ **要造 memory-bound 慢卡，本机可行**，`--slow-gpu`（配 `--layer-cost-mb>0`）
  即可；无需 `-lmc`（消费卡多半不支持锁 memory clock）。
- ⇒ **慢卡的物理叙事应挂"HBM 带宽/争用异构"，而非"算力异构"**：作出 decode
  是带宽瓶颈的判定后，算力弱（异构 SKU / 低 SM 频率）**不会**让 step 变慢；
  真正让它慢的是内存侧差异。`--slow-gpu` 与 GEMM 干扰（§47，抢 HBM）
  模拟的都是内存侧，工具与叙事自洽。

## 4. 边界（不得越过）

- n=5 筛选级；单 trace / 单 seed；带宽轴为 `--vchan` 模型注入（非真网络）。
- lc0 下 M=8 反而略快（1562 < 1744，−10%）：**未定位**，可能是 attn kernel
  变重后 launch/同步占比变化，或批次噪声。**不影响主结论**（计算侧无正效果）。
- 只测 RR 臂（不迁移），故本节只谈"慢卡"本身，不涉及迁移收益。
- §47 的 GEMM 干扰是另一条独立路径（真共租户抢 HBM），与本节互补：
  本节证明 `--slow-gpu` 的机制正当性，§47 证明真干扰可得同样的慢卡。

## 5. 复现

```bash
cd /data1/ferry_artifacts/slowgpu_ablation
N=5 BS=5 bash run_ablation_m.sh      # lc271 × {1,2,4,8} + lc0 × {1,4,8}
python3 parse_ablation.py
```
