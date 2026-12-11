# 慢链口径的 ×2 失衡能不能造出来？（§61，2026-12-05）

**性质**：机制标定（非性能调优）。目的 = 回答两个问题：
① 引擎里怎么造"**PCIe 代际差**"（慢链）；② **PCIe3/4 异构下"×2 失衡"成立吗** ⇒ 拐点讨论是否
有定义。

新增开关（单进程 vchan 引擎，off 默认）：**`--slow-link "g:gbs"`** —— 把第 g 张卡的
host-staged 回填按 `gbs` 限速（同步回填后补 sleep，按本机实测 H2D 上限 23.4 GB/s 折算）。
物理含义 = PCIe 3.0 x16 ≈ 4.0 的一半。改动 [wla_multigpu.cuh](file:///home/zhangzhixuan/ferry/src/runtime/wla_multigpu.cuh)
（`throttle_refill`）、[run_wla_multigpu.cu](file:///home/zhangzhixuan/ferry/src/benches/run_wla_multigpu.cu)。

配置 = **v37 相图的真 COMMON**（`--layers 28 --layer-cost-mb 271 --gap 20 --kv-mode delta
--prefix-group 4 --miss-trace qwen7b_g4_s96_quest.bin --mig-scope auto --skew balanced
--len-dist lognormal`），只跑 RR（`--modes 5`），n=3。

---

## 0. 结论（先写死）

> **① `--slow-link` 已可造"慢链"，但它对 makespan 几乎没有影响。**
> 同配置下把卡1 回填限到 **PCIe3（11.7 GB/s，半速）⇒ ×0.97**（**无效应**，落进 ±9% 噪声）；
> 即使限到 **2 GB/s（比 PCIe3 再慢 6×）也只 ×1.11**。
>
> **② 同一配置下"慢计算"照常有效**：`--slow-gpu 1:2.0 → ×1.22`、`1:3.0 → ×1.58`、
> `1:5.0 → ×2.17`（**复现 §48 的"M≈5 ⇒ 2×"**）⇒ 配置本身是敏感的，**慢链的"无效应"是真结论**。
>
> **③ 机制**：decode 的 step 成本**不由 host-staged 回填主导**（本 simulator 里 attn 是 CPU
> 循环、GPU 利用率 0%，step 由计算/固定项主导）。`--slow-gpu` 放大的是**主导项**，
> `--slow-link` 放大的是**次要项**（回填 ~2.6%–16%）⇒ 二者**不可能**造出同一个 ×2。
>
> **④ ⇒ ⚠️ 画饼 §3.1 的前提不成立**："一个 PCIe3 节点 + 一个 PCIe4 节点 ⇒ 真×2 失衡"
> **在 simulator 里造不出来**（真机大概率也弱）。⇒ **PCIe3/4 口径下"拐点会怎么移"没有定义**；
> 要谈拐点，失衡就必须由**能真正拉慢 decode 的机制**承担 = **计算/显存侧**（异构 SKU、
> 显存/频率降级、HBM 降级），**不是链路带宽**。

---

## 1. 标定（v37 COMMON，RR，n=3）

| 失衡机制 | makespan | ratio vs base |
|---|---|---|
| base（无注入） | 2924 ms | — |
| `--slow-gpu 1:2.0`（慢计算 ×2） | 3572 | **1.22×** |
| `--slow-gpu 1:3.0` | 4619 | **1.58×** |
| `--slow-gpu 1:5.0` | 6347 | **2.17×**（≈§48 的 2×） |
| `--slow-link 1:23.4`（**no-op 对照**） | 2653 | 0.91×（**⇒ 噪声 ≈ ±9%**） |
| **`--slow-link 1:11.7`（PCIe3 / 半速）** | 2839 | **0.97×（无效应）** |
| `--slow-link 1:5.8` | 2970 | 1.02× |
| `--slow-link 1:2.0`（PCIe3 的 1/6） | 3235 | 1.11× |

**n=5 配对复核**（简化配置，`--modes 5`）：`--slow-link 1:11.7` ⇒ **×1.047（5/5）**。

**跨配置扫描**（改变谁承担固定成本，看回填占比上限）：default ×1.026 / lcost0 ×1.160 /
lcost0+hot16 ×1.126 / lcost0+kvh16 ×1.089 / lcost0+sel512 ×1.040
⇒ **回填占比最大只有 ~16%**，无论怎么调都与"×2"差一个量级。

---

## 2. 机制

- 单进程 vchan 引擎**是 CPU-bound 的**（运行中 `nvidia-smi` 四卡 util **0%**，进程 99% CPU）。
  step 成本 = attn 循环（CPU）+ 固定项 + 回填（GPU H2D）。
- `--slow-gpu M` 乘的是 **attn iters**（`attn_layer` 里 `iters = attn_iters * tick_slow`）⇒ 放大**主导项** ⇒ 有效。
- `--slow-link` 只给 **回填** 加延迟 ⇒ 放大**次要项** ⇒ 无效。
- 因此"慢计算 ×2"与"慢链 ×2"在这套引擎里**结构上不可等效**——这不是标定没调好，是**口径本身**。

---

## 3. 对主线的含义（必写）

1. **§3.1 的"PCIe3 + PCIe4 ⇒ 真×2"需要撤回或重写**：本 simulator 造不出来；
   真机能否成立取决于**真实 decode 的 step 构成**（若 refill 不是瓶颈，同样不成立）。
2. **§43 的 ×2 拐点（3–4 GB/s）是慢计算口径**，**不能**用 PCIe 代际差复现。
   真机若要复现 ×2，必须让失衡挂在**计算/显存**侧（异构 SKU / 显存或频率降级 / HBM 降级）
   —— 这些恰好都是 **MPS 无关**的（硬件级），与 §60 的"MPS 正交"结论一致。
3. **若真机也只能得到弱失衡（s≈1.1）**：按 §43 的"拐点随失衡变轻而右移"，s≈1.1 的拐点
   会远在 5–8 GB/s 之外 ⇒ **可迁档可能落在任何可租网络之上** ⇒ 只能证"否决方向"。
4. **可操作的下一步**（决定真机方案）：
   - 先用 `--slow-link` **不再**当 ×2 发生器；把它当"**链路劣化的对照**"（证明它**不是**主导项）。
   - 真机标定顺序：① `bench_node_link` 测两端 PCIe/NIC 实际带宽；② 在同构双机上**实测
     decode step 里 refill 的占比**（决定 PCIe3 能不能算"慢"）；③ 若不能，改用异构 SKU /
     降显存频率来造失衡。

---

## 4. 边界

- 本结论绑定**本 simulator 的 step 构成**（CPU-bound、计算主导）。真 GPU decode 的构成不同
  ⇒ **真机必须实测 step 的 refill 占比**，不能照搬。
- `--slow-link` 的限速是"同步回填后补 sleep"，与真实 PCIe 拥塞的排队行为不完全等价；
  但 n=5 配对 + no-op 对照已把噪声压到 ±9%，效果（~3%）稳稳落在噪声内。
- 只改了单进程 vchan 引擎；multinode 引擎未加该开关（其 `--local-bw/--mig-bw` 仍只进成本模型）。

---

## 5. 复现

```bash
cd /home/zhangzhixuan/ferry && unset LD_LIBRARY_PATH && make -C build run_wla_multigpu -j8
# 用 v37 COMMON，只跑 RR；对比 --slow-gpu 1:5.0（×2.17）与 --slow-link 1:11.7（×0.97）
# 关键：--slow-link 1:23.4 作 no-op 对照量噪声（±9%）
```

代码：`wla_multigpu.cuh`（`throttle_refill` / `refill_bw_`）、`run_wla_multigpu.cu`（`--slow-link`）。
