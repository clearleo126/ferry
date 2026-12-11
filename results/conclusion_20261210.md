# 无 P2P host-staged 集群中 KV 迁移的三条死路与一条边界

**日期**：2026-12-10
**性质**：Results 节骨架。把 A / B / drain 三条已判死（或近乎判死）的线收束成一条统一叙事，
供 B 类会议（ICDCS / CLUSTER / Euro-Par）的"边界 + 判据"论文使用。
**口径**：除特别标注外，全部为本机 4×RTX 3090、双进程真 socket loopback、
`FERRY_REFILL_DIRECT=1`（direct）。**绝对耗时不得与 channel 口径的数字混引**（§68.9：差 1.70×）。

---

## 0. 一句话

> 在无 P2P、回填与搬迁共享同一条 host↔device 路径的集群里，**KV 迁移在三种决策形态下都不回本**：
> 准入路由已吃掉可路由的失衡；运行中迁移被回填税挡住；被动清场时搬 KV 不如丢掉重填，
> 因为成本由**固定散射开销**支配而非字节或带宽。
> 这不是三次失败，是**同一个物理约束在三个切面上的投影**。

---

## 1. 三个决策形态（论文的骨架分类）

| 形态 | 信息集 | 触发 | 能否避开"迁移是否必要"的辩论 |
| :-- | :-- | :-- | :-- |
| **准入路由**（前瞻） | 仅准入时刻可见：队列长度、请求数 | 新请求到达 | 能——它不搬 KV |
| **运行中迁移**（回溯） | 运行中兑现：真实进度、KV 驻留 | 控制器判定倾斜 | 不能——必须先证明迁移净收益 |
| **被动清场**（外部） | 清场指令 + 当前驻留 | 运维/抢占/缩容 | **能——任务必须搬走或重算，迁移的必要性由外部给定** |

三者的关键差别：**清场是唯一一个"迁移必要性不需要论证"的场景**，因此它是对
"迁移到底值不值"最干净的检验。drain 的实验就是为此设计的（[prereg_drain_20261210.md](file:///home/zhangzhixuan/ferry/results/prereg_drain_20261210.md)）。

---

## 2. 证据

### 2.1 准入路由：已吃掉可路由的全部失衡（n=6）

来源 [route_vs_mig_20261208.md](file:///home/zhangzhixuan/ferry/results/route_vs_mig_20261208.md) §4。

| 工况 | `wll` 不迁 | 最佳迁移臂 | 迁移相对代价 |
| :-- | --: | --: | --: |
| L（长尾） | 720.6 | 896.0 | **+24%** |
| S（静态异构 ×2） | 657.8 | 884.6 | **+34%** |
| D（中途降速） | 769.6 | 861.0 | **+12%** |
| E（准入饥饿） | 1227.3 | 1302.6 | +6%（路由本身无杠杆） |

- `wll` 用的是**已兑现的队列长度**，不是静态权重 ⇒ 长尾与中途降速它都能吸收。
- 在 wll 之上再叠迁移是 1.58–1.99×（0/6）——迁移会按 LRU scope 抽走请求，
  直接破坏路由刚建立的均衡，再把代价付一遍。
- **E 是路由的盲区**（降速时请求已全部进场），所以 E 是唯一留给迁移的窗口。

### 2.2 运行中迁移：盲区里也零收益（n=6，direct）

来源 [routeB_gate_20261210.md](file:///home/zhangzhixuan/ferry/results/routeB_gate_20261210.md)。

| 工况 | A 纯路由 | B 净收益控制器 | Bh 强制 home | C 贪心迁移 |
| :-- | --: | --: | --: | --: |
| R（同构卡 + 长尾） | 390.9 | 407.0（1.029，3/6） | 386.9（0.998，3/6） | 611.1（**1.563，0/6**） |
| E（准入饥饿 + 降速） | 422.7 | 458.6（1.123，2/6） | — | 757.7（**1.848，0/6**） |

两个决定性事实：
1. **净收益控制器全程弃权**（0 次迁移，`hist` 只有 S0）——它自评 `B_net≈0.24–0.30 < B_low`。
   弃权是对的，但也说明它的信息集里**从未出现值得迁的情形**。
2. **不能用"带宽不足"开脱**：Bh r1 实测 `B_xfer=4.21 GB/s`、`tax=0.04`、
   `B_net≈4.05 > B_high=2.66`、`hist` 进 S2，**仍在控制器自认为带宽充裕的档位打平（1.018）**。

### 2.3 被动清场：搬 KV 不如丢掉重填（n=1，基线 n=3）

来源：本次实测，日志 `/data1/ferry_artifacts/drain/`。
工作点：`--mode 2 --route home --ctrl 0 --hot 1024 --prefix-group 4`，双进程，
`--drain-gpu 0 --drain-cross 1`。victim 卡上 8 个请求，其中清场时仍在跑的 4–8 个。

**（a）先钉工作点。** 默认 `--hot 128 --drain-at 32` 会让背景回填达到 5.3GB
（每步几乎全 miss），迁移 30MB 的信号被完全淹没，makespan 4–7s、噪声 ±70%。
`--hot 512/1024` 把背景回填压到 0.66GB/0.41GB，makespan 1.23s/0.98s，才可判读。

**（b）干净基线**（关窃取 + 永不触发）：`472 / 526 / 498 ms`（n=3，中位 498，sd 5.5%）。

**（c）四臂**（`--len-dist equal --len-median 64 --drain-at 192 --hot 1024`，n=1）：

| 臂 | makespan | 搬了 | vacant | moved_tail | dest_tail |
| :-- | --: | --: | --: | --: | --: |
| recompute（丢 KV，对端回填） | **961.0** | 0 | 15.0 | 848.0 | 877.2 |
| hybrid（按字节比较，判成不搬） | 1004.8 | 0 | 22.5 | 897.7 | 918.4 |
| blind（全搬） | 1084.6 | 29.5MB | 94.8 | 969.9 | 1001.2 |
| select（丢死块 + 去重 + 排序） | 1269.9 | 29.5MB | 159.2 | 1181.3 | 1181.3 |

**（d）加长度方差后**（`--len-dist lognormal --len-sigma 1.2 --len-median 64
--steps 128 --drain-at 320`，n=1，此时 `excl=3042 / shared=3329 / dead=330`）：

| 臂 | makespan | 搬了 | vacant | moved_tail |
| :-- | --: | --: | --: | --: |
| recompute | **823.6** | 0 | 10.6 | 620.0 |
| hybrid | 853.3 | 0 | 11.9 | 647.0 |
| blind | 939.0 | 52.4MB | 155.3 | 722.3 |
| select | 1120.6 | 49.8MB | 222.9 | 898.1 |

**（e）三条可写进论文的结论：**

1. **清场本身的代价是既定的**：相对不清场基线，recompute 已 +93%（498→961）。
   这 93% 不是迁移造成的，是"任务从本地执行变成对端执行"的固有代价。
2. **搬 KV 只会更差**：两组参数下 blind 都比 recompute 慢 13–14%，select 慢 32–36%。
3. **省字节救不回来**：select 靠丢死块省下 4.9% 的字节（52.4→49.8MB），
   但 `vacant` 从 155ms 涨到 223ms，净亏 19%。原因是**传输时间不是主项**：
   52.4MB 在 16.6GB/s 上名义 3.1ms，实测 155ms，**放大 50×**——
   成本是 gather 3774 个块的偏移 + 暂停目的卡到出 tick + scatter 的固定开销。

> ⚠️ `select` 的"跨组去重"在本 trace 下是空操作：组粒度 LRU 让盲搬天然只搬一份共享块
> （blind 与 select 的字节差仅来自 dead 块）。因此本实验**没有公平检验**"跨组共享前缀"的价值，
> 只检验了"死块丢弃 + 排序"——而后者是净亏的。

### 2.4 测量资产（不属于三条线，但构成论文的方法论一节）

来源 [route_vs_mig_20261208.md](file:///home/zhangzhixuan/ferry/results/route_vs_mig_20261208.md) §11、
[calib_20261208.md](file:///home/zhangzhixuan/ferry/results/calib_20261208.md)。

| 资产 | 数值 | 意义 |
| :-- | :-- | :-- |
| channel vs direct 口径 | 766 vs 450 ms（**1.70×，4/4**） | 逐笔同步开销会整体放大 makespan，已发表的 host-staged 迁移结果可能被此污染 |
| 回填税 tax | 实测 4.64（标定 4.70） | `B_net = B_xfer/(1+tax)` 可把小带宽压到 0.37 |
| 拓扑反转 | hot/home 排名随 host 内存是否共享而**反转** | 单机 vchan：hot 最优；跨节点真 socket：home 税=0 最优 |
| direct 口径噪声 | m5 sd ≈ 8ms / 446ms ≈ **1.8%** | 真机一律用 direct |

---

## 3. 统一机制（论文的 Theory 一节）

**净吞吐判据**：

```
B_net = B_xfer / (1 + tax)
```

- `B_xfer`：迁移可兑现吞吐；`tax`：搬完之后共享路径还要多跑多少字节（回填税/迁移字节）。
- 迁移回本的必要条件：`B_net > B*(s, m)`，其中 `s` 是失衡强度、`m` 是失衡机制。
  本机 loopback 的 `B_xfer` 只有 0.3–4.2 GB/s，拐点约 5–8 GB/s ⇒ 结构性落在边界外。

**drain 补充的第二判据**（本次新增，三条线的统一）：

> 在 host-staged 无 P2P 下，**迁移成本由固定散射开销支配，而非字节数或带宽**。
> 因此 `B_net` 判据在清场场景下必须再减一项 `T_fixed`（gather/scatter + 暂停目的卡），
> 当 `bytes/B_xfer << T_fixed` 时，**任何"少搬字节"的优化都不可能回本**。

这两条合起来解释了为何三条线殊途同归：**它们都在优化一个不是瓶颈的量（字节/带宽），
而真正的瓶颈（回填税、固定散射开销、路由信息集）没有被触及。**

---

## 4. 与已有工作的裁决（论文的 Related Work 定位）

| 工作 | 立场 | Ferry 的差异 |
| :-- | :-- | :-- |
| **Llumnix**（OSDI'24） | 为负载均衡迁移在途 KV，pre-copy 近零停机 | 假设迁移便宜（NVLink/RDMA）；Ferry 证明在无 P2P 下前提不成立 |
| **SpotServe**（ASPLOS'24） | 抢占实例上必须迁移 context | 单实例整体迁移，未处理"搬 vs 重算"的字节级判据 |
| **Preble**（arXiv 2407.00023） | **不迁**，重算 + prefix-aware 调度 | 与 Ferry 同向；Ferry 给它的立场补上"在无 P2P 下成立的边界" |
| **vLLM / SGLang router** | 失衡时把**新请求**溢到空闲 worker | 只影响新请求；突发批次全进场后（E 工况）无杠杆 |

定位句（可直接用于 Introduction 结尾）：

> Existing systems either migrate KV while assuming a cheap interconnect
> (Llumnix, SpotServe) or avoid migration entirely (Preble). Neither answers
> whether migration pays off when the only path to the destination is the same
> host-staged link that already carries refill traffic. We answer that question
> with a net-throughput bound and show that, in P2P-free clusters, the answer is
> negative along all three decision surfaces — admission routing, runtime
> rebalancing, and forced drain.

---

## 5. 论文骨架（图表清单）

| 编号 | 内容 | 数据来源 | 状态 |
| :-- | :-- | :-- | :-- |
| Fig.1 | 三个决策形态与信息集 | 本文 §1 | 可画 |
| Fig.2 | 路由 vs 迁移（L/S/D/E，wll 基线） | §2.1 | 已有 n=6 |
| Fig.3 | 盲区里控制器弃权 + 进 S2 仍打平 | §2.2 | 已有 n=6 |
| Fig.4 | 清场四臂 + 不清场基线 | §2.3 | n=1，**需补 n=6** |
| Fig.5 | 字节 vs vacant（放大 50× 的固定开销） | §2.3(e) | 可画 |
| Fig.6 | `B_net` 相图与拐点 | §3 + §68.9 | 部分 |
| Tab.1 | channel vs direct 口径差（方法论） | §2.4 | 已有 |
| Tab.2 | 拓扑反转（hot/home 排名） | §2.4 | 已有 |
| Fig.7 | 真机 E 工况：R1/R2/R3 三结局 | prereg_E | **未做（唯一缺口）** |

---

## 6. 证据等级与未验证项（禁止越界）

| 主张 | 证据 | 等级 |
| :-- | :-- | :-- |
| 路由吃掉可路由失衡 | n=6，4 工况，逐 rep 交错 | 强 |
| 盲区里迁移零收益 | n=6，含"进 S2 仍打平"反证 | 强 |
| 清场搬 KV 不如重算 | **n=1**（基线 n=3） | **中，需 n=6** |
| 成本由固定开销支配 | 两组参数一致（155/223ms vs 名义 3.1ms） | 中强 |
| 真机 ≥50GbE 下边界 | — | **未测** |

**适用域**：本机 loopback `B_xfer` 0.3–4.2 GB/s，低于拐点 5–8 GB/s ⇒ 严格说三条线都属
"边界未达"。真机（≥50GbE）**未被证伪**，这是唯一还开着的门（[prereg_E_20261208.md](file:///home/zhangzhixuan/ferry/results/prereg_E_20261208.md)）。

但 §2.2 的"进 S2 仍打平"是绕不开的反证：它在控制器自评带宽充足时依然零收益。

---

## 7. 复现索引

| 线 | 脚本 | 日志 | 参数要点 |
| :-- | :-- | :-- | :-- |
| 路由 | `/data1/ferry_artifacts/routecmp/run_routecmp.sh` | `routecmp/` | `--route wll`，n=6 |
| 运行中迁移 | `/data1/ferry_artifacts/routeB/run_routeB.sh`、`run_routeB_E.sh` | `routeB/` | direct，n=6 |
| 清场工作点 | `/data1/ferry_artifacts/drain/wp_scan.sh` | `drain/wp_*` | 扫 `--drain-at` |
| 清场背景回填 | `/data1/ferry_artifacts/drain/hot_scan.sh` | `drain/hot_*` | 扫 `--hot` |
| 清场四臂 | `/data1/ferry_artifacts/drain/quad_scan.sh` | `drain/quad_*` | `--hot 1024 --drain-at 192` |
| 清场长度方差 | `/data1/ferry_artifacts/drain/var_scan.sh` | `drain/var_*` | `lognormal σ=1.2 --drain-at 320` |
| 干净基线 | `/data1/ferry_artifacts/drain/nobase_scan.sh` | `drain/nb_base_*` | `--drain recompute --drain-at 999999`（关窃取、不触发） |
| 路线 A | `exp/sparse_recall_poc/poc_budget_quality.py` | `results/poc_gate_8b.json` | Llama-3.1-8B，90 样本 |

---

## 8. 下一步（按优先级）

1. **清场四臂补 n=6**（当前 n=1）。判读沿用 [prereg_drain_20261210.md](file:///home/zhangzhixuan/ferry/results/prereg_drain_20261210.md) §4：
   recompute 的两个 tail 都低于 blind 与 select ⇒ 整条线判死，写进 §2.3。
2. **真机 E 工况**（唯一未验证项）：同 SKU A100/H100 PCIe、同 VPC、`iperf3` ≥50GbE。
   按 prereg 判 R1/R2/R3，**R2 也是合格结论**（报"$B^*$ 高于可租带宽"+ 弃权正确性）。
3. 不要再开第四条"寻找能赢场景"的线。三条已经指向同一物理约束，第四条只会重复。
