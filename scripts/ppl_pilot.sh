#!/usr/bin/env bash
set -uo pipefail
source "$(dirname "$0")/../env.sh"
R=$1; shift
cd "$NB_ROOT/turboboa"
for a in "$@"; do
  D=$R/$a
  [[ -s $D/ppl/result.json ]] && continue
  [[ -s $D/rate.json ]] || python ../scripts/rate.py "$D"
  python -u main.py --llm_path "$LLAMA_PATH" --w_bits 3 --group_size 128 --seed 0 --nsamples 128 --start_block 16 --resume_dump "$D" --dump_dir "$D/ppl" > "$D.ppl.log" 2>&1
  echo "$a done $(date -u)"
done
