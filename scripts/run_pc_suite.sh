#!/usr/bin/env bash
# Per-channel (--group_size -1) versions of the six best methods. Each stage is skipped if its output exists. Seed 0.
set -uo pipefail
source "$(dirname "$0")/../env.sh"
cd $NB_ROOT; export GROUP=-1
export QPARAM_FLAGS=--adaptive_qparam     # no --refine_qparam: per-channel it re-fits scales after the solve and breaks nested grids / step widths
export REFINE=''
R=$NB_ROOT/results/runs

stage() { echo "=== $1 $(date -u)"; }
# 0 native W3/W4 baselines with the same fixed-scale pipeline, and arm B 1% as a sanity check
stage nativeW3;   [[ -s $R/pc_w3_s0/result.json ]] || bash scripts/run.sh pc_w3_s0 0 3
stage B1;         [[ -s $R/pc_B1_s0/result.json ]] || bash scripts/run.sh pc_B1_s0 0 3 --nested_arm B --nested_p 0.01
stage nativeW4;   [[ -s $R/pc_w4_s0/result.json ]] || bash scripts/run.sh pc_w4_s0 0 4
# 1 uniform 4-bit, 1.4x step
stage uniform1.4; [[ -s $R/pc_w4_step1.4_s0/result.json ]] || bash scripts/run.sh pc_w4_step1.4_s0 0 4 --scale_mult 1.4
# 2 arm B 8% with per-element gains (for rate-only lambda calibration) and its PPL
stage B8gain;     [[ -s $R/pc_B8g_s0/result.json ]] || bash scripts/run.sh pc_B8g_s0 0 3 --nested_arm B --nested_p 0.08 --log_percol
# lambdas: refined fractions 1% / 8% / 15% (levels of the earlier per-layer nested RCO), rate only
lam() { python scripts/calibrate_lambda.py $R/pc_B8g_s0 --target_p $1 | tail -1 | python3 -c "import sys,json;print(json.loads(sys.stdin.read())['lam'])"; }
L1=$(lam 0.01); L8=$(lam 0.08); L15=$(lam 0.15); echo "lambda 1%=$L1 8%=$L8 15%=$L15"
# 3 arm C at lambda(1%)
stage armC;       [[ -s $R/pc_C_s0/result.json ]] || bash scripts/run.sh pc_C_s0 0 3 --nested_arm C --nested_lambda $L1
# 4 per-layer nested RCO
P=$NB_ROOT/results/pc_nested_rco; mkdir -p $P
cat > $P/options.json <<EOJ
[{"name":"n3_l1","w_bits":3,"lam":$L1},{"name":"n3_l8","w_bits":3,"lam":$L8},{"name":"n3_l15","w_bits":3,"lam":$L15},{"name":"w4","w_bits":4,"lam":null},{"name":"w3","w_bits":3,"lam":null}]
EOJ
cd $NB_ROOT/turboboa
S3=(--llm_path "$LLAMA_PATH" --w_bits 3 --group_size -1 --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam --qparam_comput Hessian --seed 0 --nsamples 128)
CAL=cache/calib_llama_wikitext2_128_2048_0.cache
stage nestedRCO-db;     [[ -s $P/db/w3/layers.jsonl || -s $P/db.done ]] || { python -u main.py "${S3[@]}" --dump_dir $P/db --rco_db_options $P/options.json > $P/db.log 2>&1 && touch $P/db.done; }
BUD=$(python3 -c "import json;print(json.load(open('$NB_ROOT/results/nested_perchannel_p8/rate.json'))['model']['ideal_bpw'])")
stage nestedRCO-search; [[ -s $P/search/result.json ]] || python -u ../scripts/rco.py --db $P/db --options $P/options.json --model "$LLAMA_PATH" --calib $CAL --budgets $BUD --out $P/search 2>&1 | tee $P/search.log
A=$(ls $P/search/B*_rco.json | head -1)
stage nestedRCO-final;  [[ -s $P/final/result.json ]] || { python -u main.py "${S3[@]}" --dump_dir $P/final --layer_options $A > $P/final.log 2>&1; python ../scripts/rate.py $P/final >/dev/null; }
# 5 RD-bank per-channel (its CONTROLS also run step-width RCO with 256-row blocks on the same 5-step bank, plus whole-tensor RCO)
stage rdbank
cd /home/nested-rd && GROUP=-1 SEED=0 STEPS=150 CONTROLS=1 EVAL=1 bash scripts/run_rd_bank.sh /home/nested-rd/results/rd_bank_pc_s0 > /home/nested-rd/rd_pc_driver.log 2>&1
echo "pc suite done $(date -u)"
