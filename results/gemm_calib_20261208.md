# §70 真 GEMM 口径：把"FMA 假算 + 独立权重读"换成真 cuBLAS GEMM（2026-12-08）

**性质**：口径修正（非性能结论）。回答的问题是——**现有拐点是在什么时序模型下测出来的，
这个模型假在哪、换成真 GEMM 后结论会不会翻**。

---

## 0. 结论（先写死）

1. **旧口径在 memory-bound 区间是准确的，不是错的。** 旧路径（FMA 假算 + 独立权重读）与
   真 GEMM 反推出的有效 HBM 带宽分别是 **828 GB/s** 与 **832 GB/s**（3090 标称 936 GB/s，
   89% 效率）⇒ **§69 的 "HBM 占 step 38.3%" 标定没有系统性偏差**。
2. **拐点数值不需要推翻。** batch 1→8、lcost 8KB→436MB 的全范围内两口径相差 **2–7%**。
3. **但"结构假"确实存在且已被消除**：旧实现是 `t = t_compute + t_bw`（两个串行 kernel），
   真实 GEMM 是 `t = max(t_compute, t_bw)`（roofline）。差别只在**算力不再被忽略**时显现：
   多节点 + 大 batch 下真 GEMM 慢 **6.6%**。
4. **`--slow-gpu` 的 s 映射不受影响**：旧 1.69/2.43 × vs 真 GEMM 1.70/2.39 ×（M=2/3）
   ⇒ §43/§48/§69 的所有 s 结论继续有效。
5. **数据面逐字节不变**：多节点 `--route home` 下 refill 两臂完全相同
   （160114 seg / 1250.89MB）；单进程复测与改动前存档逐字节相同（1156981 seg / 19101.20MB）。

**⇒ 一句话**：这次改动**不让任何已有数字翻案**，它做的是**把"你的计算是假的"这个
审稿人攻击点从根上堵掉**——现在 step 时间由一个真张量核 GEMM 产生。

---

## 1. 假在哪（两个层次要分开）

| 层次 | 具体 | 是不是问题 |
| :-- | :-- | :-- |
| **内容假** | 权重 buffer 是 `0x5a` 填充的 dummy，不是真参数 | **不是**。HBM 顺序读的代价只取决于"字节数 + 访问模式"，与内容无关 ⇒ 读 436MB 垃圾 = 读 436MB 真权重 |
| **结构假** | 权重读在**独立 kernel** `wla_tick_cost_kernel` 里，计算在另一个 kernel `wla_attn_kernel`（纯 FMA）里 ⇒ 两者**串行相加** | **是**。真实 decode 的权重读发生在 GEMM 内部、与 MAC 重叠 ⇒ 应取 `max` 而非 `sum` |

结构假还会带来第二个后果：**算力完全不随 batch 增长**，所以旧口径永远停在 memory-bound，
无法表现"batch 大到一定程度翻成 compute-bound"这个真实性质。

---

## 2. 实现

新增 [gemm_step.cuh](file:///home/zhangzhixuan/ferry/src/runtime/gemm_step.cuh)，一个约 120 行的
自包含组件，被三个引擎共用：

```
Y[N×batch] = W[N×K] × X[K×batch]        （列主序，fp16 输入 / fp32 累加，cuBLAS GemmEx）
```

* **N 由一层的权重字节数反推**：`N = layer_cost_bytes / (K × 2B)`，K 默认 4096
  （Llama-3.1-8B hidden）。`--layer-cost-mb 436` ⇒ 每层 N=55808×4096×2B = **436MB**，
  与 Llama-3.1-8B 每层参数量（218M × 2B）一致。
* **W 复用引擎已有的 layer-cost buffer**（`d_cost_[g]` / `u.cost`），不额外占显存。
* **权重读与 batch 无关、算力 ∝ batch** ⇒ memory-bound decode 的关键性质自然涌现。
* 每 tick 每卡跑 **L 次**（= 层数），batch = 本 tick 真正执行的请求数。
* **预热一次 batch=1 的 GEMM**：cuBLAS 首次调用会分配 workspace 并做 kernel 选择，
  实测可让 p99 从 20ms 飙到 258ms，短跑 makespan 直接失真。
* `--slow-gpu M` 在本口径下 = **每层多发 M 次**（量化到整数）⇒ 语义从"只多读权重"
  变成"**整卡都慢 M 倍**"（更接近混 SKU / MIG 分数卡）。
  同时 attn 的 `tick_slow` 被强制为 1，避免同一份降速被计两次。

**开关**：`--gemm 1`（默认 0）+ `--gemm-k`。默认 0 时**整条旧路径原样保留**，
历史结果逐位可复现。单进程（`run_wla_multigpu`）与多节点（`run_wla_multinode`，
coordinator 与 worker 两侧）均已接入。

---

## 3. 标定 A：lcost 扫描 ⇒ 反推有效 HBM 带宽（单进程，batch=1，L=32，gap=20，RR）

| `--layer-cost-mb` | 旧口径 p50 | 真 GEMM p50 |
| :-- | :-- | :-- |
| 0.008（≈0） | 1.461 ms | 2.114 ms |
| 100 | 5.762 ms | 6.207 ms |
| 218 | 9.818 ms | 10.433 ms |
| 436（Llama-3.1-8B） | 18.301 ms | 18.882 ms |

两点斜率（去掉截距）：

| 口径 | 斜率 ms/MB | ÷L=32 | 有效带宽 |
| :-- | :-- | :-- | :-- |
| 旧 | 0.038624 | 1.2070e-3 ms/MB/层 | **828 GB/s** |
| 真 GEMM | 0.038459 | 1.2018e-3 ms/MB/层 | **832 GB/s** |

⇒ **两口径反推同一条物理带宽**（3090 标称 936 GB/s 的 89%）。
这条是本节最重要的正面结果：**旧口径的权重读时序本来就是对物理的忠实近似**，
它错的只是"与计算串行"这个结构。

> 重构后复测（组件化之后的二进制）：18.362 / 18.919 ⇒ 与重构前一致，重构未改变行为。

## 4. 标定 B：batch 扫描（lcost=436，L=32）

| 总请求 | 每卡 batch | 旧 p50 | 真 GEMM p50 |
| :-- | :-- | :-- | :-- |
| 4 | 1 | 18.495 ms | 18.921 ms |
| 8 | 2 | 19.285 ms | 19.732 ms |
| 16 | 4 | 21.506 ms | 21.708 ms |
| 32 | 8 | 25.735 ms | 27.032 ms |

两条都随 batch 上升，但**上升来自 KV 回填（两臂都有），不是权重**——权重读固定 14GB/tick。
真 GEMM 在 batch=8 略高 5%，即"真算力不再被忽略"的量。

> 注：本跑批的 batch 到 8 还没到 compute-bound 交叉点（按 3090 的 ~35 TFLOPS/900 GB/s
> 估算需要 **batch ≈ 40**）。也就是说**在我们关心的所有 batch 上，decode 是
> memory-bound**——这与真实推理文献一致，也说明旧口径的近似在这个区间内是合法的。

## 5. 标定 C：`--slow-gpu` 的 s 映射（lcost=436，L=32，R=8）

| M | 旧 makespan | 真 GEMM makespan | 旧 s | 真 GEMM s |
| :-- | :-- | :-- | :-- | :-- |
| 1.0 | 1127.67 ms | 1167.45 ms | 1.00 | 1.00 |
| 2.0 | 1907.04 ms | 1982.82 ms | **1.69** | **1.70** |
| 3.0 | 2736.86 ms | 2794.83 ms | **2.43** | **2.39** |

⇒ **s 的映射不受口径影响**（差 ≤2%）。之前所有基于 `--slow-gpu` 的失衡结论继续成立。

## 6. 多节点引擎接入验证（§68 配置：lcost=100，L=8，loopback）

| 路由 | 口径 | makespan | refill |
| :-- | :-- | :-- | :-- |
| `home`（决定论） | 旧 | 498.19 ms | 160114 seg / 1250.89 MB |
| `home`（决定论） | 真 GEMM | 530.88 ms（+6.6%） | **160114 seg / 1250.89 MB（逐字节相同）** |
| `wll` | 旧 | 428.11 ms | 155143 seg |
| `wll` | 真 GEMM | 442.71 ms（+3.4%） | 156298 seg（§68.6：wll 派发本身非确定） |

⇒ **数据面逐字节不变**（`home` 路由），时间差全部来自"真算力"。多节点上的 +6.6%
比单进程更明显，因为 lcost=100 时权重只占 800MB/tick，算力的相对份额更高。

---

## 7. 对已有结论的影响（逐条）

| 结论 | 是否受影响 |
| :-- | :-- |
| §43 拐点随失衡强度右移 | 否（s 映射不变，见 §5） |
| §48 `--slow-gpu` 慢在 HBM 读 | 否（且现在由真 GEMM 复核） |
| §55 hot 的回填税 ≈10× | 否（数据面逐字节不变） |
| §67/§68.9 channel vs direct | 否（这条走的是回填路径，与 step 计算无关） |
| §68 路由 vs 迁移的符号 | 否（refill 逐字节相同；makespan 差 3–7% 不改变 12–34% 的差距） |
| §69 的 HBM 占比 38.3% | **得到独立复核**（两口径反推同一带宽） |
| 论文表述"端到端 decode" | **仍不可写**（见 §8） |

## 8. 局限（必写）

1. **仍是单矩阵近似**：真实的一层有 7 个投影（q/k/v/o/gate/up/down，形状各异），这里用
   一个 `[N×K]` 矩阵等价替换。**总字节数与 batch=1 的 FLOPs 与真模型相同**，但不同投影的
   aspect ratio 不同 ⇒ 大 batch 下的 compute-bound 转折点会有偏差。
2. **K 固定**：`--gemm-k 4096` 只对 4096-hidden 的模型（7B/8B 类）成立；换模型要改。
3. **未接真模型**：没有 tokenizer、没有注意力打分、miss 流仍是合成或离线 trace。
   本组件的定位是"把 step 的**时间模型**换成真的"，不是"跑真推理"。
4. **`--slow-gpu` 是整卡降速，不是 HBM-only 降速**。真正的 MIG/SKU 异构要在真机上做
   （§69：锁频只能 1.46×，要 2× 必须 MIG 或混 SKU）。
5. 全部为单机 4×3090；链路仍是 loopback 或 vchan 注入，不是真跨节点网络。

## 9. 复现

```bash
cd /home/zhangzhixuan/ferry && env -u LD_LIBRARY_PATH make -C build run_wla_multigpu run_wla_multinode -j8
export FERRY_REFILL_DIRECT=1

# 标定 A：lcost 扫描（旧 vs 真 GEMM）
B="--gpus 0,1,2,3 --requests 4 --steps 48 --layers 32 --gap 20 --prefix-group 1 --modes 5"
for LC in 0.008 100 218 436; do
  ./build/run_wla_multigpu $B --layer-cost-mb $LC                       # 旧口径
  ./build/run_wla_multigpu $B --layer-cost-mb $LC --gemm 1              # 真 GEMM
done

# 标定 C：s 映射
for M in 1.0 2.0 3.0; do
  ./build/run_wla_multigpu $B --layer-cost-mb 436 --slow-gpu 1:$M --gemm 1
done

# 多节点（两进程）
./build/run_wla_multinode --role coord  --local 0,1 --listen 39900 <COMMON> --mode 5 --route home --gemm 1 &
./build/run_wla_multinode --role worker --local 2,3 --devs 2,3 --peer 127.0.0.1 --port 39900 <COMMON> --mode 5 --route home --gemm 1
```

代码：[gemm_step.cuh](file:///home/zhangzhixuan/ferry/src/runtime/gemm_step.cuh)（组件）、
[wla_multigpu.cuh](file:///home/zhangzhixuan/ferry/src/runtime/wla_multigpu.cuh)（单进程接入）、
[wla_multinode.cuh](file:///home/zhangzhixuan/ferry/src/runtime/wla_multinode.cuh)（coord + worker 两侧）、
[run_wla_multigpu.cu](file:///home/zhangzhixuan/ferry/src/benches/run_wla_multigpu.cu) /
[run_wla_multinode.cu](file:///home/zhangzhixuan/ferry/src/benches/run_wla_multinode.cu)（`--gemm` / `--gemm-k`）。
