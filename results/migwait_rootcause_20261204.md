# 迁移等待的根因：不是 tick 队列，是共享 socket 队头阻塞 + scatter 本身

日期：2026-12-04　性质：仪表化诊断（续 `migseg_20261204.md`）

## 0. 做了什么

方案 1「对端异步落地」：给迁移**独立线程 + 独立 CUDA stream + 独立 staging**
（`mig_loop` / `cs_mig` / `stage_mig`），使 `kScatter`/`kGather` 不再排在 `kTickExec`
之后。**结果：无效果**（wait 仍 74–80%，每 chunk 12.4ms，吞吐 0.36 GB/s，与改动前
逐项一致）。⇒ 已**回退**（无收益且引入 `u.cache` 数据竞争）。

## 1. 加测的读数（回退前，n=1；回退后同量级）

```
[coord] [mn-rx] frames=745(ack=18) busy=234ms/2587ms(9%) | rx=520MB 其中 refill=467MB(90%)
[worker] rx frames=746 bytes=1170MB busy=176ms | tick=1110MB scatter=59MB | mig deq=22 proc=101ms(4.59ms/次)
```

## 2. 三条硬结论

1. **不是 tick 队列**：异步化后 wait 不变 ⇒ §50 的"等一个 tick"模型**不成立**。

2. **两边 rx 线程都没饱和**（coord 9%、worker 7%）⇒ 也不是 rx 处理排队。

3. **真正的两块开销**：
   - **worker 的 scatter 本身 = 4.59ms/次**（~5MB ⇒ 仅 ~1.1 GB/s）——远慢于 H2D 应有
     速度（~25GB/s），疑似与同卡 tick 核**争用 GPU**。
   - **迁移帧与 tick 帧共享同一条 socket**：worker 入站 **95% 是 tick 帧（1110MB）**，
     迁移只有 59MB。tick 帧每帧 ~10MB ⇒ 迁移帧在 TCP 流里**排在 ~10MB 之后**
     （队头阻塞），再叠加 ~5MB 迁移帧自身的传输（~2.9ms @1.74GB/s）。
   - 合起来 ≈ 4.59(scatter) + 2.9(传输) + ~2(队头阻塞/jitter) ≈ 9.7ms/chunk，与实测一致。

## 3. 下一步候选（按预期收益）

1. **迁移独立通道**：`node_link.h` 已有 `kNodeBulkBegin/Data/End` 帧型预留 ⇒
   把迁移 payload 移到**第二条 socket**，消除与 tick 帧的队头阻塞。
2. **缩小 tick 帧**：tick 帧 ~10MB（含远端 refill 的 blob）；若把 refill 移出 tick
   帧或分帧，队头阻塞随之下降。
3. **查 scatter 为何 4.6ms**：确认是与 tick 核争用 GPU，还是 `cudaStreamSynchronize`
   的固定开销。

## 4. 边界

- n=1 单次 + 回退后复核；读数跨运行一致（wait 74–80%）。
- 只测 2+2 loopback、`--layers 8` 轻负载；tick 帧更重的配置下队头阻塞会更严重。
- 未测：第二条 socket 的实际收益（未实现）。
