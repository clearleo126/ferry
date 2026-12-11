"""闸门分析：oracle 上界 vs 固定预算 vs 生成前特征预测器（LOO 交叉验证）。

回答两个问题：
  Q1 固定预算下质量差异是否稳定（≥2 任务）？
  Q2 用"生成前可得"的特征预测所需预算，能否在未见样本上稳定优于固定预算？

用法：
  python analyze_gate.py --in results/poc_gate_8b.json --tau 0.9
"""
import argparse
import json
from collections import defaultdict

import numpy as np

FEATS = ["top6", "top25", "ent", "sink4", "rec64", "maxp", "gini"]


def load(path):
    d = json.load(open(path))
    budgets = sorted(set(r["budget"] for r in d["rows"]), reverse=True)
    by = defaultdict(dict)
    feat = {}
    task_of = {}
    for r in d["rows"]:
        key = (r["task"], r["idx"])
        by[key][r["budget"]] = dict(f1=r["f1"], keep=r["keep"], seq=r["seq"])
        feat[key] = {f: r.get(f) for f in FEATS}
        task_of[key] = r["task"]
    return budgets, by, feat, task_of


def safe_budget(curve, budgets_asc, tau, base):
    """最小的、使 retention>=tau 的预算（keep 比例用实际 keep/seq）。"""
    for b in budgets_asc:
        if curve.get(b) is None:
            continue
        if curve[b]["f1"] >= tau * base:
            return b
    return budgets_asc[-1]


def keepfrac(curve, b):
    c = curve[b]
    return c["keep"] / c["seq"]


def ridge_loo(X, y, lam=1.0):
    """留一交叉验证的岭回归预测。X: n×d（原始），y: n。"""
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        Xtr, ytr = X[m], y[m]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Ztr = (Xtr - mu) / sd
        Zte = (X[i] - mu) / sd
        A = Ztr.T @ Ztr + lam * np.eye(X.shape[1])
        w = np.linalg.solve(A, Ztr.T @ ytr)
        pred[i] = Zte @ w
    return pred


def snap(v, budgets_asc):
    return min(budgets_asc, key=lambda b: abs(b - v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/poc_gate_8b.json")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.85, 0.9, 0.95])
    args = ap.parse_args()

    budgets, by, feat, task_of = load(args.inp)
    b_asc = sorted(budgets)
    keys = sorted(by)

    # 只保留 base 可测的样本（base>=0.1），否则 retention 无意义
    valid = [k for k in keys if by[k].get(1.0, {}).get("f1", 0) >= 0.1]
    print(f"总样本 {len(keys)}，可评测样本(base>=0.1) {len(valid)}；"
          f"任务分布 {dict((t, sum(1 for k in valid if task_of[k]==t)) for t in sorted(set(task_of.values())))}")

    # 逐样本 retention 曲线（每个任务的均值，检查稳定性）
    print("\n=== Q1 固定预算下的质量保持率（每任务，均值±std） ===")
    for t in sorted(set(task_of.values())):
        ks = [k for k in valid if task_of[k] == t]
        if not ks:
            continue
        line = f"{t:<18}"
        for b in budgets:
            rs = [by[k][b]["f1"] / by[k][1.0]["f1"] for k in ks if b in by[k]]
            line += f"  b={b}:{np.mean(rs):.3f}±{np.std(rs):.3f}"
        print(line)

    print("\n=== Q1b 全样本跨预算平均（固定策略） ===")
    print(f"{'策略':<16}{'KV保留率':>10}{'质量保持':>10}{'平均F1':>10}{'召回MB':>10}")
    for b in budgets:
        keep = np.mean([keepfrac(by[k], b) for k in valid])
        ret = np.mean([by[k][b]["f1"] / by[k][1.0]["f1"] for k in valid])
        f1 = np.mean([by[k][b]["f1"] for k in valid])
        rec = np.mean([(1 - keepfrac(by[k], b)) * by[k][b]["seq"] *
                       (2 * 8 * 64 * 2) * 32 / 1e6 for k in valid])
        print(f"{'fixed '+str(b):<16}{keep:>10.3f}{ret:>10.3f}{f1:>10.3f}{rec:>10.0f}")

    # 特征相关性
    print("\n=== 特征 vs 所需预算 b*（Pearson r；b* 越小=越可压） ===")
    for tau in args.taus:
        ys = np.array([safe_budget(by[k], b_asc, tau, by[k][1.0]["f1"]) for k in valid])
        print(f"-- tau={tau}: b* 分布 {dict((b, int((ys==b).sum())) for b in b_asc)}")
        for f in FEATS:
            xs = np.array([feat[k][f] for k in valid], dtype=float)
            r = np.corrcoef(xs, ys)[0, 1] if xs.std() > 0 else float("nan")
            print(f"     {f:<7} r={r:+.3f}")

    # 策略对比（oracle / 固定 / 预测器）
    print("\n=== Q2 策略对比（LOO 交叉验证） ===")
    print(f"{'tau':<6}{'策略':<16}{'KV保留率':>10}{'质量保持':>10}{'违规率':>8}")
    for tau in args.taus:
        ys = np.array([safe_budget(by[k], b_asc, tau, by[k][1.0]["f1"]) for k in valid])
        X = np.array([[feat[k][f] for f in FEATS] for k in valid], dtype=float)
        pred = ridge_loo(X, ys)
        chosen = np.array([snap(v, b_asc) for v in pred])

        def stats(ch):
            keep = np.mean([keepfrac(by[k], ch[i]) for i, k in enumerate(valid)])
            ret = np.mean([by[k][ch[i]]["f1"] / by[k][1.0]["f1"] for i, k in enumerate(valid)])
            viol = np.mean([by[k][ch[i]]["f1"] < tau * by[k][1.0]["f1"] for i, k in enumerate(valid)])
            return keep, ret, viol

        # oracle
        keep, ret, viol = stats(ys)
        print(f"{tau:<6}{'oracle':<16}{keep:>10.3f}{ret:>10.3f}{viol:>8.2f}")
        # 固定
        for b in budgets:
            ch = np.array([b] * len(valid))
            keep, ret, viol = stats(ch)
            print(f"{'':<6}{'fixed '+str(b):<16}{keep:>10.3f}{ret:>10.3f}{viol:>8.2f}")
        # 预测器
        keep, ret, viol = stats(chosen)
        print(f"{'':<6}{'PRED(feats)':<16}{keep:>10.3f}{ret:>10.3f}{viol:>8.2f}")
        # 与 oracle 的差
        ob = ys
        gap = np.mean([keepfrac(by[k], chosen[i]) - keepfrac(by[k], ob[i])
                       for i, k in enumerate(valid)])
        print(f"{'':<6}{'  (pred-oracle 保留率差)':<16}{gap:>+10.3f}")

    # 逐样本明细
    print("\n=== 逐样本明细（tau=0.9） ===")
    tau = 0.9
    X = np.array([[feat[k][f] for f in FEATS] for k in valid], dtype=float)
    ys = np.array([safe_budget(by[k], b_asc, tau, by[k][1.0]["f1"]) for k in valid])
    pred = ridge_loo(X, ys)
    chosen = [snap(v, b_asc) for v in pred]
    print(f"{'task':<16}{'idx':>4}{'base':>7}{'b*':>6}{'pred':>7}{'top6':>7}{'rec64':>7}{'gini':>7}")
    for i, k in enumerate(valid):
        print(f"{task_of[k]:<16}{k[1]:>4}{by[k][1.0]['f1']:>7.3f}{ys[i]:>6.3f}"
              f"{chosen[i]:>7.3f}{feat[k]['top6']:>7.3f}{feat[k]['rec64']:>7.3f}{feat[k]['gini']:>7.3f}")


if __name__ == "__main__":
    main()
