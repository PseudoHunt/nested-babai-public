#!/usr/bin/env bash
# Step-width RCO, start to finish. usage: scripts/run_step_rco.sh [OUT_DIR]   (default results/step_rco)
# Stages are skipped when their output exists, so after an interruption just run it again.
# BLOCK_ROWS=0 allocates whole layers instead of 256-row blocks (use another OUT_DIR, and copy or link OUT_DIR/db to reuse it).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
OUT=$(realpath -m "${1:-$NB_ROOT/results/step_rco}"); OPT=$NB_ROOT/scripts/step_options.json; NS=${NSAMPLES:-128}
export NB_GPU_LOCK=${NB_GPU_LOCK:-/tmp/nb_gpu.lock}
mkdir -p "$OUT"; cd "$NB_ROOT/turboboa"
S=(--llm_path "$LLAMA_PATH" --w_bits 4 --group_size ${GROUP:-128} --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam --refine_qparam --qparam_comput Hessian --seed 0 --nsamples "$NS")
NAME=$(basename "$LLAMA_PATH"); CALIB=cache/calib_${NAME%%-*}_wikitext2_${NS}_2048_0.cache
if [ ! -f "$OUT/db/result.json" ]; then
  echo "[1/3] solving every layer at 5 step widths  $(date)"
  rm -rf "$OUT/db"; python -u main.py "${S[@]}" --dump_dir "$OUT/db" --rco_db_options "$OPT" > "$OUT/db.log" 2>&1
fi
if [ ! -f "$OUT/search/result.json" ]; then
  echo "[2/3] RCO search  $(date)"
  python -u ../scripts/rco_steps.py --db "$OUT/db" --options "$OPT" --base x1.4 --model "$LLAMA_PATH" --calib "$CALIB" \
    --block_rows "${BLOCK_ROWS:-256}" --steps "${STEPS:-150}" --out "$OUT/search" 2>&1 | tee "$OUT/search.log"
fi
if [ ! -f "$OUT/final/rate.json" ]; then
  echo "[3/3] final quantization  $(date)"
  python -u main.py "${S[@]}" --dump_dir "$OUT/final" --layer_options "$OUT/search/rco.json" > "$OUT/final.log" 2>&1
  python ../scripts/rate.py "$OUT/final" > /dev/null
fi
python - "$OUT" <<'PY'
import json, sys
o = sys.argv[1]
def show(n, d):
    r = json.load(open(f"{d}/result.json"))["results"]; q = json.load(open(f"{d}/rate.json")); p = q["per_layer"].values(); m = q["model"]
    h = sum(x["entropy_per_code"] * x["n"] for x in p) / sum(x["n"] for x in p)
    print(f"{n:22s} wiki2 {r['wikitext2']:.3f}  c4-new {r['c4-new']:.3f}  code entropy {h:.3f}  ideal {m['ideal_bpw']:.3f}  Huffman {m['huffman_bpw']:.3f}")
show("step-width RCO", f"{o}/final")
print("to beat (1.4x step)    wiki2 10.943  c4-new 17.361  code entropy 3.232  ideal 3.389  Huffman 3.427")
PY
