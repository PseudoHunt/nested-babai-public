#!/usr/bin/env bash
# Use a fresh directory per method configuration. Keep SEED and steps fixed on resume.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
out=$(realpath -m "${1:?provide a run directory}")
mkdir -p "$out"
cd "$NB_ROOT/turboboa"
seed=${SEED:-0}
steps=${STEPS:-50}
rounds=${ROUNDS:-3}
lam=${LAM:-0.07593}
name=$(basename "$LLAMA_PATH")
calib=cache/calib_${name%%-*}_wikitext2_128_2048_${seed}.cache
common=(--llm_path "$LLAMA_PATH" --w_bits 3 --group_size 128 --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam --refine_qparam --qparam_comput Hessian --seed "$seed" --nsamples 128)
search=(--model "$LLAMA_PATH" --calib "$calib" --seed "$seed")
solve_nested() {
    local target=$1
    shift
    if [[ ! -s "$target/result.json" ]]; then
        python -u main.py "${common[@]}" --capture_nested --skip_eval --dump_dir "$target" "$@" 2>&1 | tee "$target.log"
    fi
    python ../scripts/rate.py "$target"
}
score_nested() {
    local target=$1
    if [[ ! -s "$target/validation/actual.json" ]]; then
        python -u ../scripts/weight_rco.py "${search[@]}" --score_actual --db "$target" --out "$target/validation"
    fi
}
solve_nested "$out/base" --nested_arm E3
solve_nested "$out/C" --nested_arm C --nested_lambda "$lam"
k=$(python - "$out/C" <<'PY'
import sys,numpy as np
from pathlib import Path
files=sorted(Path(sys.argv[1]).glob('layers.*.npz'))
assert len(files)==112
k=n=0
for p in files:
    with np.load(p) as d:
        c=d['codes']
        n+=c.size
        k+=int((c%2).sum())
assert n==973078528 and k>0
print(k)
PY
)
echo "K=$k"
score_nested "$out/base"
score_nested "$out/C"
for mode in random gain; do
    db="$out/base"
    prev=()
    for ((i=1;i<=rounds;i++)); do
        f="$out/${mode}_r${i}_frozen"
        r="$out/${mode}_r${i}_replay"
        if [[ ! -s "$f/search.json" ]]; then
            python -u ../scripts/weight_rco.py "${search[@]}" --db "$db" --k "$k" --init "$mode" --steps "$steps" --g 2 --out "$f" "${prev[@]}" 2>&1 | tee "$f.log"
        fi
        python ../scripts/rate.py "$f"
        solve_nested "$r" --nested_arm RCO --mask_dir "$f"
        score_nested "$r"
        python - "$f" "$r" "$k" <<'PY'
from pathlib import Path
import sys,numpy as np
f,r,k=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
requested=used=0
for p in f.glob('layers.*.npz'):
    with np.load(p) as a,np.load(r/p.name) as b:
        assert np.array_equal(a['refine'],b['refine'])
        requested+=int((a['codes']%2).sum())
        used+=int((b['codes']%2).sum())
assert requested==k and used<=k
print("requested",requested,"effective after replay",used,"retained",used/k)
PY
        db="$r"
        prev=(--prev "$f")
    done
done
if [[ ${CONTROLS:-1} == 1 ]]; then
    for mode in random gain; do
        f="$out/${mode}_control"
        if [[ ! -s "$f/search.json" ]]; then
            python -u ../scripts/weight_rco.py "${search[@]}" --db "$out/base" --k "$k" --init "$mode" --steps 0 --out "$f"
        fi
        python ../scripts/rate.py "$f"
        solve_nested "${f}_replay" --nested_arm RCO --mask_dir "$f"
        score_nested "${f}_replay"
    done
fi
