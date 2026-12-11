#!/usr/bin/env bash
# 被动清场探针。判据在 results/prereg_drain_20261210.md，跑完不许改。
# 用法：
#   tools/run_drain_probe.sh smoke          # 四臂各 1 次，小配置，验证能跑完
#   tools/run_drain_probe.sh local          # 本机两档带宽 × 四臂 × n=6，逐 rep 交错
# 环境：FERRY_REFILL_DIRECT=1 由脚本设置。需要四张可见的 3090。
set -euo pipefail
cd "$(dirname "$0")/.."
export FERRY_REFILL_DIRECT=1
unset LD_LIBRARY_PATH || true

BIN=./build/run_wla_multinode
MODE="${1:-smoke}"
OUT=results/drain_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
PORT_BASE="${PORT_BASE:-39940}"

if [[ "$MODE" == "smoke" ]]; then
  N=1
  BWS=(1)
  COMMON=(--gpus 0,1,2,3 --mode 2 --route home --ctrl 0
          --requests 16 --steps 16 --layers 4 --sel 8 --hot 16
          --prefix-group 4 --prefix-steps 4 --kv-heads 4 --head-dim 128
          --gap 0.1 --layer-cost-mb 0 --drain-gpu 0 --drain-at 16
          --drain-cross 1 --speed-aware 0)
else
  N=6
  BWS=(1 0)
  COMMON=(--gpus 0,1,2,3 --mode 2 --route home --ctrl 0
          --requests 32 --steps 64 --layers 28 --sel 64 --hot 128
          --prefix-group 4 --prefix-steps 8 --kv-heads 4 --head-dim 128
          --gap 1 --layer-cost-mb 0 --drain-gpu 0 --drain-at 32
          --drain-cross 1 --speed-aware 0)
fi

ARMS=(recompute blind hybrid select)
run_one() {
  local arm="$1" bw="$2" seed="$3" port="$4" log="$5"
  "$BIN" --role worker --local 2,3 --devs 2,3 --peer 127.0.0.1 --port "$port" \
    "${COMMON[@]}" --drain "$arm" --drain-bw "$bw" --seed "$seed" \
    >"${log}.worker" 2>&1 &
  local wp=$!
  sleep 1
  "$BIN" --role coord --local 0,1 --listen "$port" \
    "${COMMON[@]}" --drain "$arm" --drain-bw "$bw" --seed "$seed" \
    >"${log}.coord" 2>&1 || true
  wait "$wp" || true
}

# 逐 rep 交错：同一 rep 内四臂连续跑，偶数 rep 逆序。
for bw in "${BWS[@]}"; do
  for ((rep = 0; rep < N; ++rep)); do
    seed=$((1000 + rep))
    order=("${ARMS[@]}")
    if ((rep % 2 == 1)); then
      order=(select hybrid blind recompute)
    fi
    ai=0
    for arm in "${order[@]}"; do
      port=$((PORT_BASE + rep * 8 + ai))
      ai=$((ai + 1))
      log="$OUT/bw${bw}_${arm}_r${rep}"
      echo "RUN bw=$bw arm=$arm rep=$rep seed=$seed port=$port"
      run_one "$arm" "$bw" "$seed" "$port" "$log"
    done
  done
done

python3 - "$OUT" <<'PY'
import glob, os, sys
out = sys.argv[1]
rows = []
for p in sorted(glob.glob(out + "/*.coord")):
    txt = open(p, errors="replace").read()
    if "refill=direct" not in txt and "refill=direct" not in open(p.replace(".coord",".worker"), errors="replace").read():
        # coord 的 [mn-route] 行带 refill=
        pass
    rec = {"file": os.path.basename(p)}
    ok = False
    for line in txt.splitlines():
        if line.startswith("[mn-drain-cfg]") or "[mn-drain]" in line or "refill=" in line:
            rec.setdefault("raw", "")
            rec["raw"] += line + "\n"
        if "=> [mn-drain]" in line:
            ok = True
            rec["line"] = line.strip()
        if "cross=0" in line and "=> [mn-drain]" in line:
            rec["bad"] = "cross=0"
    if not ok:
        rec["bad"] = rec.get("bad", "no [mn-drain]")
    rows.append(rec)
sum_path = os.path.join(out, "summary.md")
with open(sum_path, "w") as f:
    f.write("# drain probe\n\n")
    for r in rows:
        f.write("## %s\n\n" % r["file"])
        if r.get("bad"):
            f.write("INVALID: %s\n\n" % r["bad"])
        if r.get("line"):
            f.write("```\n%s\n```\n\n" % r["line"])
print("wrote", sum_path, "rows", len(rows))
PY
echo "logs in $OUT"
