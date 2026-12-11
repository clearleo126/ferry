"""
路线 A 闸门 PoC：稀疏 KV 召回预算 -> 质量/回填代价曲线

目的（只回答一个问题）：
  在**相同 KV 预算**下，不同样本/任务的质量损失是否显著不同？
  ——若"崩溃点"在各样本间差异很大，则"按需分配召回预算"有可利用的异质性；
  ——若所有样本在同一预算处一起崩，则路线 A 的收益空间极小，应停手。

实现要点：
  * 打分用 Quest 式 query·key（prefill 末 token 的 query 与各 key 点积，按 head 取 max），
    只在 prefill 跑一次，显存友好，不产出完整 attention 矩阵。
  * 裁剪 = H2O/SnapKV 式静态预算：始终保留 sink(前 4) + recent(最近 64)，
    其余按分数取 top-(budget*seq)。
  * 质量 = LongBench 官方 token-F1（QA 类任务）。
  * 代价 = 该预算下需从 host 召回的 KV 字节（(keep-保留)/seq * 每 token 字节），
    可用实测 H2D 带宽折算延迟，得到"质量 vs 召回字节"的 Pareto。

用法：
  python poc_budget_quality.py --model /data1/llm/Llama-3.2-1B \
      --tasks hotpotqa multifieldqa_en --n 6 --max-len 3000 \
      --budgets 1.0 0.5 0.25 0.125
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import rotate_half

# LongBench 官方英文 QA 模板（dataset2prompt）
PROMPT_QA = (
    "Answer the question based on the given passages. Only give me the answer "
    "and do not output any other words.\n\nThe following are given passages.\n"
    "{context}\n\nAnswer the question based on the given passages. Only give me "
    "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
)
DATA_ROOT = "/data1/datasets/LongBench/data"


def build_prompt(task, rec):
    return PROMPT_QA.format(context=rec["context"], input=rec["input"])


def token_f1(pred, golds):
    best = 0.0
    for g in golds:
        p = pred.lower().split()
        q = str(g).lower().split()
        if not p or not q:
            continue
        common = Counter(p) & Counter(q)
        n = sum(common.values())
        if n == 0:
            continue
        prec, rec = n / len(p), n / len(q)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


@torch.no_grad()
def prefill_and_score(model, input_ids):
    """Quest 式打分（已补 RoPE）：每层 prefill 末 token 的 query 与各 key 点积，按 head 取 max。
    不产生完整 attention 矩阵，故支持长上下文（eager+output_attentions 在长序列会爆显存）。"""
    scores = {}
    handles = []

    def make_hook(idx):
        def hook(module, args, kwargs, output):
            hs = args[0] if args else kwargs["hidden_states"]
            nq, nkv, d = module.num_heads, module.num_key_value_heads, module.head_dim
            seq = hs.shape[1]
            q = module.q_proj(hs[:, -1:, :]).view(1, 1, nq, d).transpose(1, 2)   # [1,nq,1,d]
            k = module.k_proj(hs).view(1, seq, nkv, d).transpose(1, 2)           # [1,nkv,seq,d]
            pos = torch.arange(seq, device=hs.device).unsqueeze(0)
            cos, sin = module.rotary_emb(k, pos)                                 # [1,seq,d]
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)                        # [1,1,seq,d]
            k_rot = k * cos + rotate_half(k) * sin
            q_rot = q * cos[:, :, -1:, :] + rotate_half(q) * sin[:, :, -1:, :]
            if nkv != nq:
                k_rot = k_rot.repeat_interleave(nq // nkv, dim=1)
            s = torch.einsum("bhqd,bhkd->bhqk", q_rot, k_rot)[:, :, 0, :]        # [1,nq,seq]
            scores[idx] = s.amax(dim=1)[0].float().cpu()                         # [seq]
        return hook

    for i, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.register_forward_hook(make_hook(i), with_kwargs=True))
    out = model(input_ids, use_cache=True)
    for h in handles:
        h.remove()
    return scores, out.past_key_values, out.logits[:, -1:, :]


def build_mask(scores, seq, budget, sink=4, recent=64, device="cuda:0"):
    """构造可见性 mask（1=可见）。保留 sink + recent + 跨层合并分数的 top-(budget*seq)。
    用 mask 而非裁剪 cache：位置/RoPE 保持正确，且语义正是"预算内只能看到这些 KV"。"""
    mask = torch.ones(1, seq, device=device)
    if budget >= 1.0:
        return mask, seq
    keep_n = max(sink + recent + 1, int(round(seq * budget)))
    keep_n = min(keep_n, seq)
    # 跨层合并（HF 的 attention_mask 全层共享，无法 per-layer）
    s_all = torch.stack([scores[l] for l in sorted(scores)]).sum(dim=0)  # [seq]
    idx = torch.topk(s_all, keep_n).indices
    base = torch.cat([torch.arange(sink), torch.arange(seq - recent, seq)])
    idx = torch.unique(torch.cat([idx, base.cpu()]))
    mask[0, :] = 0
    mask[0, idx.to(device)] = 1
    return mask, int(mask[0].sum().item())


def score_features(scores, seq):
    """生成前可获得的重要性分布特征（仅用 prefill 打分，不依赖生成结果）。"""
    s = torch.stack([scores[l] for l in sorted(scores)]).sum(0).clamp(min=0)
    tot = float(s.sum()) + 1e-9
    p = s / tot
    k6 = max(1, min(int(round(seq * 0.06)), seq))
    k25 = max(1, min(int(round(seq * 0.25)), seq))
    top6 = float(torch.topk(p, k6).values.sum())
    top25 = float(torch.topk(p, k25).values.sum())
    ent = float(-(p * p.clamp(min=1e-12).log()).sum()) / math.log(max(seq, 2))
    ps = torch.sort(p).values
    n = ps.numel()
    cum = torch.cumsum(ps, 0)
    gini = float((n + 1 - 2 * float((cum / cum[-1]).sum())) / n)
    return dict(top6=round(top6, 4), top25=round(top25, 4), ent=round(ent, 4),
                sink4=round(float(p[:4].sum()), 4), rec64=round(float(p[-64:].sum()), 4),
                maxp=round(float(p.max()), 4), gini=round(gini, 4))


@torch.no_grad()
def greedy_decode(model, past, first_logits, mask, max_new, eos_id):
    """从 prefill cache + 可见性 mask 续写。第一步用 prefill logits（近似），后续按 mask 增量。"""
    logits = first_logits
    gen = []
    for _ in range(max_new):
        nxt = logits.argmax(-1)  # logits:[1,1,V] -> [1,1]
        tok = int(nxt.item())
        gen.append(tok)
        if tok == eos_id:
            break
        mask = torch.cat([mask, mask.new_ones(1, 1)], dim=1)  # 新 token 恒可见
        o = model(nxt, past_key_values=past, attention_mask=mask, use_cache=True)
        past = o.past_key_values
        logits = o.logits  # [1,1,V]
    return gen


def load_task(task, n):
    path = os.path.join(DATA_ROOT, f"{task}.jsonl")
    recs = []
    with open(path) as f:
        for line in f:
            recs.append(json.loads(line))
            if len(recs) >= n:
                break
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["hotpotqa", "multifieldqa_en"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=3000)
    ap.add_argument("--budgets", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.125])
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="poc_result.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=args.device,
        attn_implementation="sdpa",
    )
    model.eval()
    eos = tok.eos_token_id
    # Llama-3.2 系列的 pad 可能与 eos 相同，greedy 不受影响

    rows = []
    for task in args.tasks:
        recs = load_task(task, args.n)
        for ri, rec in enumerate(recs):
            prompt = build_prompt(task, rec)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
            orig_len = ids.shape[1]
            if orig_len > args.max_len:
                tail = 256
                ids = torch.cat([ids[:, : args.max_len - tail], ids[:, -tail:]], dim=1)
            seq = ids.shape[1]

            # prefill 到 seq-1，使"第一步"也能基于裁剪后的可见性（避免用完整 KV 的首 token 泄漏）
            t0 = time.time()
            scores, past, _ = prefill_and_score(model, ids[:, :-1])
            t_prefill = time.time() - t0
            seq_h = seq - 1
            last_tok = ids[:, -1:]
            feats = score_features(scores, seq_h)

            for b in args.budgets:
                mask, keep = build_mask(scores, seq_h, b, device=args.device)
                t1 = time.time()
                # 用裁剪可见性重算最后一位 logits（第一步不再泄漏完整 KV）
                mask_full = torch.cat([mask, mask.new_ones(1, 1)], dim=1)
                o0 = model(last_tok, past_key_values=past, attention_mask=mask_full, use_cache=True)
                gen = greedy_decode(model, o0.past_key_values, o0.logits,
                                    mask_full, args.max_new, eos)
                t_dec = time.time() - t1
                pred = tok.decode(gen, skip_special_tokens=True).strip()
                pred = pred.split("\n")[0].strip()  # LongBench 惯例：只取首行
                f1 = token_f1(pred, rec["answers"])
                # 估算召回字节：每 token 每层 2(K,V)*Hkv*D*2byte
                kv_bytes_per_tok = 2 * model.config.num_key_value_heads * \
                    (model.config.hidden_size // model.config.num_attention_heads) * 2
                recall_mb = (seq - keep) * kv_bytes_per_tok * \
                    model.config.num_hidden_layers / 1e6
                rows.append(dict(task=task, idx=ri, budget=b, seq=seq, orig_len=orig_len,
                                 keep=keep, f1=round(f1, 4), pred=pred[:80],
                                 recall_mb=round(recall_mb, 1),
                                 t_prefill=round(t_prefill, 2), t_dec=round(t_dec, 2),
                                 **feats))
                print(f"[{task}#{ri}] len={seq} budget={b} keep={keep} "
                      f"F1={f1:.3f} recall={recall_mb:.0f}MB pred={pred[:40]!r}", flush=True)

    # 汇总
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["task"]][r["budget"]].append(r["f1"])
    print("\n=== 平均 F1（每任务 × 预算）===")
    header = "task".ljust(18) + "".join(f"{b:>8}" for b in args.budgets)
    print(header)
    for task in args.tasks:
        line = task.ljust(18)
        for b in args.budgets:
            v = agg[task][b]
            line += f"{sum(v)/len(v):>8.3f}" if v else f"{'-':>8}"
        print(line)

    with open(args.out, "w") as f:
        json.dump(dict(args=vars(args), rows=rows,
                       agg={t: {str(b): v for b, v in d.items()} for t, d in agg.items()}),
                  f, indent=2)
    print(f"\n写出 {args.out}")


if __name__ == "__main__":
    main()
