# 被动清场预注册（2026-12-10，跑之前写死）

**问题**：一台机器必须在截止时间前清场，卡与卡之间没有 P2P。要决定哪些 KV 搬走、哪些在对端按 miss 回填、哪些共享块只搬一次，才能在腾空的同时少拖住对端已经在跑的批次。

降速、准入饥饿、负载均衡不在这条探针里。触发是给定的，不是控制器选出来的。

本文件在真机矩阵开跑后不得改判据。实现偏差单列，不回头改门槛。

---

## 0. 口径（不满足则这次作废）

1. `FERRY_REFILL_DIRECT=1`，日志里 `refill=direct`。
2. `--mode 2 --route home --ctrl 0`，skew 保持 balanced。mode 2 才维护 LRU；清场一把均衡窃取关掉，所以清场是唯一的迁移。一整组落在同一张卡上。不许开 `--slow-gpu`。不许用 `--mode 5` 或 `--mode 0`：轮转把同组拆开，mode 0 不记 LRU，两种都会让 select 失去共享块。
3. 两进程真 socket，`--local 0,1` + `--local 2,3`。`--drain-cross 1`：目的卡必须在另一台机器上。日志 `cross=0` 的运行作废。
4. `--prefix-group 4`。组是共享的单位。`prefix-group=1` 时没有共享块，select 退化成「丢掉死块」，不能拿来证明共享项。
5. 逐 rep 交错四个臂。禁止一个臂跑完再跑下一个。

## 1. 四个臂

| 臂 | 开关 | 清场时做什么 |
| :-- | :-- | :-- |
| 重算 | `--drain recompute` | 请求改挂到对端，源卡 LRU 丢掉，对端按 miss 回填 |
| 盲迁 | `--drain blind` | 源卡上全部 live 块都搬 |
| 字节混合 | `--drain hybrid` | 按前缀组比较 live 字节和剩余步的 miss 字节，只搬更小的那一侧 |
| 选择 | `--drain select` | 死块丢；目的卡已经有的块不搬；其余共享块只搬一次；组按「剩余工作 − 回填税」从高到低送 |

引擎里的「重算」是 host slab 上的 miss 回填，不是单独的 prefill GEMM。四个臂都用这条路径，所以臂间可比，不能写成「对端重做了前向」。

hybrid 的比较里带宽约掉了，只比较字节。select 的税用 `--drain-bw`（未设置时用 `--mig-bw`）把剩余 miss 字节换成时间，只影响发送顺序，不决定搬不搬。

## 2. 指标

触发时刻 = victim 累计执行步数达到 `--drain-at`。

| 指标 | 定义 |
| :-- | :-- |
| `vacant` | 触发到源卡队列空、源卡 LRU 清掉、该搬的字节已经 gather 完 |
| `moved_tail` | 被清走的请求里，最晚完成时刻 − 触发 |
| `dest_tail` | 触发时已经在目的卡上的请求里，最晚完成时刻 − 触发。目的卡当时没有请求则为 -1 |
| 块计数 | `excl` / `shared` / `dead`。shared 含「目的卡已经有」的块 |

主比较是 `moved_tail` 和 `dest_tail`。`vacant` 用来确认卡确实腾出来了，以及 select 没有比 blind 更慢地占住源卡。

## 3. 带宽

`--drain-bw` 把清场搬运和清场开始之后的跨节点回填，一起限到不超过这个速率（实际更快才 sleep，实际更慢则不动）。loopback 上它造不出比本机 socket 更高的带宽。5 GB/s 和 10 GB/s 只有在日志里的搬运吞吐真的达到该档时才算「快带宽」；否则该格记为不可达，不参与判读。

本机先跑两档：`--drain-bw 1`（慢）和 `--drain-bw 0`（不限速，本机 socket）。快档留到能测出 ≥5 GB/s 的链路上。

## 4. 停的条件（先写死）

每个带宽档内，四个臂同一批种子、n≥6、逐 rep 交错。配对差看 `moved_tail` 与 `dest_tail`。

- **停，整条线不做了**：在每一个真正跑到的带宽档上，recompute 的 `moved_tail` 和 `dest_tail` 都不高于 blind 和 select（中位差 ≥5%，且配对差 95% CI 站在 recompute 一侧）。说明无 P2P 下把 KV 搬走不如丢掉重填。
- **停，select 没有决策价值**：select 与 blind 在两个 tail 上的中位差都 <5%，或 CI 跨 0。死块和共享块没有改变清场。
- **继续**：至少一个慢档和一个真达到的快档上，select 的 `vacant` 不大于 blind，并且 `dest_tail` 或 `moved_tail` 比 hybrid 低、配对差 CI 不跨 0。只赢过 recompute、赢不过 hybrid，不算。
- 目的卡在触发时没有请求（`dest_tail=-1`）的 rep，附带伤害不参与 dest 的配对，只参与 `moved_tail`。这种 rep 超过一半，则这批作废，加大 `--requests` 或推迟 `--drain-at` 重跑。

n 从 6 起。差在 5% 以内或 CI 跨 0，补到 n=12 再停或继续。不许事后丢 rep。

## 5. 不主张的事

- 不主张 select 是一个上线调度器。
- 不主张腾空时间短就是赢。recompute 的 `vacant` 会很短，代价在两个 tail 里。
- 不把 `--drain-bw` 高于本机实测吞吐的格子写成「高带宽下迁移回本」。
