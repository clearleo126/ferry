# 回填实现敏感性：容量轴的 ×2 是模拟器伪象（§67，2026-12-06）

**性质**：代理对照（非性能实验）。动机 = §66 发现"回填成本 ∝ 提交笔数"，本节回答
**"若回填按真实引擎的方式做（批量 + 异步），容量轴的 s 还剩多少"**。

平台：本机 4×3090。配置 = v37 真 COMMON + `--modes 5`(RR) + B=25，n=3（关键格）。
新增代理开关（env，off 默认）：**`FERRY_REFILL_DIRECT=1`** —— C 引擎回填改走"真实引擎式"：
**单次异步 H2D（`slab` 已是 pinned host ⇒ 直接 `cudaMemcpyAsync(H2D)`）+ 每步只等一次**
（靠同流保序；不再逐批 `wait_last_arrival`）。改动 [wla_multigpu.cuh](file:///home/zhangzhixuan/ferry/src/runtime/wla_multigpu.cuh) C 引擎。

---

## 0. 结论（先写死）

> **① 容量轴的 s 从 2.52×（默认 channel）塌到 1.10×（direct）**——**同一 miss 集合、同一字节**
> （refill 均为 141920 seg / 4873.66MB → 326975 / 12331.91MB），只有"怎么搬"不同。
>
> **② 笔数敏感性也随之消失**：字节完全相同的两臂（笔数 ×4.17）
> · channel：2551 → 5632ms（**×2.21**）
> · direct：2198 → 2372ms（**×1.08**）
> ⇒ **§66 的"成本 ∝ 提交笔数"是 channel 实现的产物，不是物理机制。**
>
> **③ 机制定位（代码事实）**：`HostStagedChannel::submit` 每笔做
> `cudaEventSynchronize`(ring 反压) + 2×`cudaMemcpyAsync` + 2×`cudaEventRecord`，且数据路径是
> **H2H 拷到 pinned + H2D**（`slab()` 已是 `cudaMallocHost` ⇒ D2H 腿**冗余**）
> ⇒ 每笔 ~16µs，而 32KB 纯传输只 1.4µs。
>
> **④ ⇒ §63/§65 的容量轴 s（1.28 / 1.95 / 2.02）主要是伪象，不可作真机主张。**
> 换成异步批量回填后 **s≈1.10**（容量 1/4 只让整机慢 ~10%）。
>
> **⑤ ⇒ 租卡口径翻转**：s≈1.1 时按 §43"拐点随 s 右移"⇒ **B\* ≈ 5–8 GB/s 或更右**
> ⇒ **25GbE 不够、50GbE 勉强、100GbE 才稳**；而"容量惩罚"本身只有 ~10%，**可救空间很小**。

---

## 1. 主表

**A. 容量轴 × 回填实现（RR，n=3 关键格）**

| 回填实现 | 容量 1:1.0（中位） | 容量 1:0.25（中位） | **s** |
|---|---|---|---|
| channel（默认） | 2695 ms（2695/2511/2767） | 6793 ms（6793/6754/6932） | **2.52×** |
| **direct** | 2092 ms（2092/2195/2049） | **2294 ms**（2290/2341/2293） | **1.10×** |

（单次读数对照：channel 2642/3691/**7167** ⇒ s=2.71；direct 2176/2055/**2655** ⇒ s=1.22。）

**B. 笔数敏感性（字节完全相同）**

| 臂 | rfsub | makespan | vs 合并 |
|---|---|---|---|
| channel 合并 | 149463 | 2551 ms | — |
| channel 不合并 | 623828（×4.17） | **5632 ms** | **×2.21** |
| direct 合并 | 149463 | 2198 ms | — |
| direct 不合并 | 623828（×4.17） | **2372 ms** | **×1.08** |

**C. 回填段墙钟（4 线程和）**

| 臂 | rfwait（容量 128） |
|---|---|
| channel | 2503–2870 ms |
| direct | **457–587 ms** |

---

## 2. 机制

- **channel 的每笔固定开销**（`host_staged_channel.cpp` `submit`）：① `cudaEventSynchronize(s.h2d_done)`
  做 ring 反压（**宿主侧阻塞**）；② `cudaMemcpyAsync(host ← src, D2H)`；③ `cudaEventRecord`；
  ④ `cudaStreamWaitEvent`；⑤ `cudaMemcpyAsync(dst ← host, H2D)`；⑥ `cudaEventRecord`。
  ⇒ 6 个 API + 1 次宿主阻塞 / 笔。
- **冗余腿**：引擎传的 `slab()` = `h_slab_` = **pinned host**，却被当作"设备源"走 D2H 腿
  ⇒ 实际是 **H2H 复制到 ring pinned + H2D**，白做一次拷贝。
- **direct 代理**：直接 `cudaMemcpyAsync(cache, slab, n, H2D, cs)`（单次、异步、同流保序），
  每步只在末尾由 tick 的 `cudaStreamSynchronize(cs)` 收口 ⇒ 无宿主阻塞、无冗余腿、可流水。
- **于是**：容量↓ 只多产生「miss 段」，在 channel 下每段付 16µs 宿主侧代价 ⇒ 该卡被拖住；
  在 direct 下这些段只是排队拷贝，代价回到 ~字节/带宽 ⇒ 惩罚塌到 ~10%。

---

## 3. 对主线的含义（必写）

1. **§63 / §65 的容量轴 s 不可作真机主张**（并须在正文标注"受回填实现影响"）。
   §65 的 `home −45.3%` 建立在 s=2.02 上；若真机 s≈1.1（§65 自己的 `0:0.5` 档），
   同口径下 home 只到 **−12.5%**。
2. **慢卡来源排序（再次）**：
   - **① `--slow-gpu`（显存/HBM 带宽降级，§48）**——机制直接、系数可信（HBM 读 ×M，**与回填
     实现无关**）⇒ **唯一可写进主线的慢卡模型**；
   - **② 容量异构**——**降级**：s 高度依赖回填实现（1.10–2.52），真机须先实测；
   - ③ per-instance CPU 配额（§64）——真机制但对称。
3. **真机仍必须先测**：真实引擎的「回填每笔 vs 每字节」+ refill 占比。**在测之前，任何容量轴的
   s 都可能差 2×。**
4. **纪律新增**：**本模拟器的容量轴结论必须声明回填实现口径**（channel / direct / 真机），
   否则 s 不可比（与"报拐点须带 scope 前缀"同级）。

---

## 4. 边界（不得越过）

- `direct` 是**代理**，不是真引擎：它仍是"同流、无计算重叠"的保守模型；真实引擎若把回填与计算
  重叠，s 会更小；若页更小（16KB）+ 页数更多，s 会略大。⇒ **真值大概率落在 1.1–1.3**。
- n=3（关键格），单次读数另列；字节/miss 集合两臂**完全相同**（设计不变量）。
- 只改**单进程** vchan 引擎的 C 引擎回填路径；**multinode 引擎（§65）未改**——但它用的是同一
  `HostStagedChannel`，**同一伪象大概率存在**（未实测，列为待办）。
- 未验证 KV 内容正确性（模拟器内容模型本就不自洽，见 `--kv-audit` 注释）。

---

## 5. 复现

```bash
cd /home/zhangzhixuan/ferry && unset LD_LIBRARY_PATH && make -C build run_wla_multigpu -j8
B="<v37 COMMON> --modes 5 --mig-bw 25 --vchan-bw 25"
# 容量轴 × 回填实现
for HS in 1:1.0 1:0.25; do ./build/run_wla_multigpu $B --hot-scale $HS; done            # channel ⇒ s≈2.5
for HS in 1:1.0 1:0.25; do FERRY_REFILL_DIRECT=1 ./build/run_wla_multigpu $B --hot-scale $HS; done  # direct ⇒ s≈1.1
# 笔数敏感性
FERRY_REFILL_DIRECT=1 FERRY_REFILL_NOMERGE=1 ./build/run_wla_multigpu $B   # direct 下几乎无影响
```
