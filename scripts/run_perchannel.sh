#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "$0")/../env.sh"
cd $NB_ROOT
export GROUP=-1
[[ -s results/runs/pc_w3_s0/result.json ]] || bash scripts/run.sh pc_w3_s0 0 3
[[ -s results/runs/pc_w4_s0/result.json ]] || bash scripts/run.sh pc_w4_s0 0 4
[[ -s results/runs/pc_B1_s0/result.json ]] || bash scripts/run.sh pc_B1_s0 0 3 --nested_arm B --nested_p 0.01
D=$NB_ROOT/results/nested_perchannel_p8
cd turboboa
[[ -s $D/ppl/result.json ]] || python -u main.py --llm_path "$LLAMA_PATH" --w_bits 3 --group_size -1 --seed 0 --nsamples 128 --start_block 16 --resume_dump $D --dump_dir $D/ppl > $D.ppl.log 2>&1
echo "perchannel batch done $(date -u)"
