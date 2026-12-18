#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "$0")/../env.sh"
P=$(realpath "$1"); R=$P/rate; mkdir -p $R
cd "$NB_ROOT/turboboa"
K=${K:-9660411}; STEPS=${STEPS:-50}
calib=cache/calib_llama_wikitext2_128_2048_0.cache
common=(--llm_path "$LLAMA_PATH" --w_bits 3 --group_size 128 --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam --refine_qparam --qparam_comput Hessian --seed 0 --nsamples 128)
for mode in b1 huff; do
  f=$R/${mode}_frozen; r=$R/${mode}_replay
  if [[ ! -s $f/search.json ]]; then
    python -u ../scripts/weight_rco_rate.py --model "$LLAMA_PATH" --calib "$calib" --db "$P/base" --cap_dir "$P/C" --mode $mode --k $K --steps $STEPS --g 2 --out "$f" 2>&1 | tee "$f.log"
  fi
  [[ -s $f/search.json ]] || { echo "$mode search FAILED"; continue; }
  python ../scripts/rate.py "$f"
  [[ -s $r/result.json ]] || python -u main.py "${common[@]}" --capture_nested --skip_eval --dump_dir "$r" --nested_arm RCO --mask_dir "$f" 2>&1 | tee "$r.log"
  python ../scripts/rate.py "$r"
  [[ -s $r/validation/actual.json ]] || python -u ../scripts/weight_rco.py --model "$LLAMA_PATH" --calib "$calib" --seed 0 --score_actual --db "$r" --out "$r/validation"
  [[ -s $r/ppl/result.json ]] || python -u main.py --llm_path "$LLAMA_PATH" --w_bits 3 --group_size 128 --seed 0 --nsamples 128 --start_block 16 --resume_dump "$r" --dump_dir "$r/ppl" > $r.ppl.log 2>&1
  echo "$mode complete $(date -u)"
done
