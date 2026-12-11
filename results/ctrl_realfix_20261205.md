# 真干扰下的控制器（§57）：修 B_cap/B_eff 裂缝 + S0 回落 RR，CTRL 由 +46.8% 收到 ≈RR（2026-12-05）

**性质**：控制器修复 + 受控三臂重验（非性能调优）。目的 = 在**真共租户干扰**（慢卡）下，
验证 §46 控制器"该不迁时不迁"（否决方向），并修掉 §49 暴露的两处结构裂缝。

平台：本机 4×3090，两进程真 socket（loopback），**2+2 拓扑**，失衡源 = 同卡真 GEMM 噪声
进程（`/tmp/noise_mps.py`，1 进程，`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=70`）+ **NVIDIA MPS**，
`--requests 32 --steps 96 --layers 8 --layer-cost-mb 100`，`scope=hot`。
产物 `/data1/ferry_artifacts/ctrl_mps/`（`run_ctrl_mps.sh`；RR=`--mode 5`，STAT/CTRL=`--mode 2`）。

三臂逐 rep 交错：**RR**(不迁移) / **STAT**(mode2 静态迁移) / **CTRL**(mode2 + `--ctrl 1`)。

## 0. 结论（先写死）

> **控制器"否决方向"成立**：真干扰下控制器稳定停在 **S0 隔离态**（`hist S2/S1/S0 ≈ 0/2/~70`，
> 全程不发疯迁移），`B_xfer≈0.6–1.0 GB/s` 明显低于 `B_high`，是正确的"不该迁"判断。
>
> 两处修复后，**CTRL 相对 RR 的净亏由 §49 的 +46.8% 一路收到 +4.2%（CI 跨 0、3/12 负）**，
> 即**在不该迁的 loopback（带宽低于拐点）上正确地"什么都不做"≈RR**；对照的盲目迁移
> **STAT 仍是 +34~39%（0/12）**。

| 阶段 | 修复 | CTRL vs RR | n |
|---|---|---|---|
| §49 原始 | 无（判据用标定容量 `B_cap`） | **+46.8%** | 8 |
| A | 判据改 `B_xfer`（可兑现迁移吞吐） | +28.8% | 3 |
| B | A + **S0 回落 RR 派发** | +17.2%（CI[+201,+1072]） | 12 |
| B' | B + **关 S0 探针** | **+4.2%（CI[−33,+742] 跨 0，3/12 负）** | 12 |

## 1. 两处代码修复（机制）

### 1.1 决策判据 B_cap → B_xfer（修 §49.4 的 B_cap/B_eff 裂缝）
- 现象（§49）：控制器按**启动标定容量 `B_cap≈1.9 GB/s`**（大块单向传输测得）升档，判定
  `B_cap ≥ B_high` ⇒ 进 **S2 乐观态全速迁移**；但**真实迁移吞吐只有 ~0.45 GB/s**（每请求、
  串行往返的端到端），远低于 ×2 拐点 ⇒ 积极迁移 = 大亏。裂缝 4×。
- 修复（`mn_ctrl.h`）：状态机的决策带宽改用 **`b_xfer`**——**只由 `on_xfer`（真过网迁移 chunk
  端到端）驱动**，并**把 S0 探针排除出该窗口**（探针是大块单向、量级≈链路容量，会高估可兑现
  吞吐）。`b_cap` 仅在**尚无任何真实迁移样本时**用于一次试探（否则 S0 出不来，鸡生蛋）。
- 效果：控制器不再进 S2（`hist S2=0`），全程 S0。顺带证明排除探针是必要的——探针喂的
  `b_eff≈0.95–1.09` 几乎等于 `b_low=1.0`，若用它判据会误进 S1；`b_xfer≈0.6–1.0` 才稳。

### 1.2 S0 回落到 RR 派发（修 §46.4 的"同策略禁迁"搁浅）
- 现象（§46.4 首记、本节量化）：控制器退到 S0 = **mode2 禁迁**，但 **mode2 的 cost-aware 放置
  假设了"之后可以窃取迁移"**；一旦禁迁，请求被**搁浅在错卡**上，每步 miss 都要远端取 ⇒
  **refill 从 349k 暴涨到 595k（+70%）**，makespan 反而比 RR 更差（+28.8%）。
- 修复（`wla_multinode.cuh` `dispatch_cb`）：控制器处于 **S0 时，派发按 RR 轮转**
  （`if (rr_ || (ctrl_on_ && mctrl_.in_isolate())) dest = rr_counter_++ % n_;`），
  升到 S1/S2（允许迁移）再用 mode2 放置 ⇒ **控制器下限 = RR**。
- 效果：**refill 归位**（354k ≈ RR 349k），S0 不再是"比 RR 更贵"的保守态。

## 2. 主表（n=12，逐 rep 配对）

| 臂 | makespan 中位 | vs RR | neg | 95%CI(配对差) 均值 |
|---|---|---|---|---|
| RR | 1598 / 1652 ms | — | — | — |
| STAT（盲目迁移） | 2158 / 2271 ms | **+34.5% / +39.1%** | 0/12 | [+466,+684] / [+508,+936] |
| **CTRL（探针开）** | 1871 ms | **+17.2%** | 1/12 | [+201,+1072] |
| **CTRL（探针关）** | 1690 ms | **+4.2%** | 3/12 | **[−33,+742] 跨 0** |

（"RR" 列两个数是两次独立 n=12 批次，用于说明批间漂移；CTRL 的两行各自与自己批次的 RR 配对。
CTRL 探针开/关中位 1871→1690ms，探针代价 ≈180ms。）

## 3. 探针归因（残余 +17% ≈ 探针流量）

- 关掉探针（`--ctrl-probe 9999999`）后 CTRL 中位 **1871→1690ms**，vs RR 由 **+17.2%→+4.2%（CI 跨 0）**
  ⇒ 残余净亏**主要是 S0 探针**：每 `probe_periods×period = 10×25ms = 250ms` 一次 **16MB 单向 bulk**
  （`--ctrl-probe-mb`），与前台回填抢同一条链路。8 次 ≈128MB。
- **修复后探针已只服务诊断**（决策用 `b_xfer`，不依赖探针）⇒ 可大幅缩小探针（更小/更稀），
  这是引擎侧的设计项，非实验开关。

## 4. 边界（不得越过）

- **loopback，2+2 拓扑，n=12 筛选级**；单 trace / 单 seed。
- **本环境 B_eff≈0.4–1.0 GB/s ≪ ×2 拐点（§56：auto 3–4 / hot 1–2.5 GB/s）** ⇒ **"CTRL≈RR"是
  "不该迁"的预期行为**，**不构成收益主张**；收益方向仍需真机（§42.6② / §56：hot 25GbE 起、
  auto/home 50GbE 起）。
- CTLR 探针关的 **+4.2% CI 跨 0**，只作"与 RR 无显著差异"、**不主张 CTRL 优于 RR**。
- MPS 只控 SM 配额（NPT），不控 L2/HBM；真干扰含访存争用。**凡真共租户进程当慢卡，必须开 MPS**
  （否则短 kernel 被长 GEMM 饿死，RR 被拖慢 28×，§48.5/§49.2）。
- 仅测 2+2；1+3 拓扑的正收益（§44，−18.4%）**未在真干扰下复测**（§44 已注明 1+3 属 testbed 伪象）。

## 5. 复现

```bash
cd /home/zhangzhixuan/ferry
unset LD_LIBRARY_PATH && make -C build run_wla_multinode -j8   # 含本节两处修复
# 起 MPS（非 root 可起）
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_zzx CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_zzx
nvidia-cuda-mps-control -d
# n=12 三臂（探针开）
N=12 NZ=1 NPT=70 TAG=fixrr12 bash /data1/ferry_artifacts/ctrl_mps/run_ctrl_mps.sh
# 关探针对照
N=12 NZ=1 NPT=70 TAG=noprobe12 \
  CTRLX="--ctrl 1 --ctrl-period-ms 25 --ctrl-warmup 1 --ctrl-probe 9999999" \
  bash /data1/ferry_artifacts/ctrl_mps/run_ctrl_mps.sh
```

改动文件：`src/runtime/mn_ctrl.h`（b_xfer 判据）、`src/runtime/wla_multinode.cuh`（`dispatch_cb` S0→RR）。
