#!/usr/bin/env bash
# Run from the repo root. Configure env.sh first. One visible GPU.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
seed=${SEED:-0}
out=$(realpath -m "${1:-$NB_ROOT/results/rd_bank_s$seed}")
steps=${STEPS:-150}
export NB_GPU_LOCK=${NB_GPU_LOCK:-/tmp/nb_gpu.lock}
export OPENBLAS_NUM_THREADS=1
mkdir -p "$out"
cd "$NB_ROOT/turboboa"
opt=$NB_ROOT/scripts/step_options.json
name=$(basename "$LLAMA_PATH")
calib="cache/calib_${name%%-*}_wikitext2_128_2048_${seed}.cache"
s=(--llm_path "$LLAMA_PATH" --w_bits 4 --group_size ${GROUP:-128} --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam ${REFINE---refine_qparam} --qparam_comput Hessian --seed "$seed" --nsamples 128)
if [[ ! -f "$out/db/result.json" ]]; then
    python -u main.py "${s[@]}" --rd_loss --rco_db_options "$opt" --dump_dir "$out/db" 2>&1 | tee "$out/db.log"
fi
if [[ ! -f "$out/bank/rates.json" ]]; then
    temp=$(mktemp -d "$out/build.XXXXXXXX")
    python ../scripts/rd_bank.py build "$out/db" "$opt" "$temp/bank"
    mv -T "$temp/bank" "$out/bank"
    rmdir "$temp"
fi
# Preserve the original 112 optimization windows, replace the 16 diagnostic
# windows with disjoint WikiText validation text unused by the Hessian pass.
python - "$out" "$calib" "$LLAMA_PATH" <<'PY'
import json, sys, torch
from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path
out = Path(sys.argv[1])
seq = torch.load(sys.argv[2],map_location="cpu",weights_only=True)
assert len(seq)==128
tok = AutoTokenizer.from_pretrained(sys.argv[3])
v = load_dataset("wikitext","wikitext-2-raw-v1",split="validation")
ids = tok("\n\n".join(v["text"]), return_tensors="pt").input_ids
assert ids.shape[1]>=16*2048
torch.save(seq[:112]+[(x.clone(),) for x in ids[:,:16*2048].split(2048,dim=1)],out/"search.pt")
r=json.loads((out/'bank/records.json').read_text())
assert len(r)==112
for k,m in r.items():
    for key,o in m.items():
        if key.startswith("rd_"):
            assert o["loss"]<=o["anchor_loss"]+1e-6
    assert m["rd_x1.4"]["ideal_bpw"] <= m["x1.4"]["ideal_bpw"] + 1e-8
    if k.endswith(("q_proj","k_proj")):
        assert m["rd_x1.4"]["block_rows"]>1
    else:
        assert m["rd_x1.4"]["block_rows"]==1
print('Bank sanity checks passed')
PY
read -r budget tag < <(python - "$out/bank/rates.json" <<'PY'
import sys,json
b=json.load(open(sys.argv[1]))['x1.4']
print(b,f'B{b:.3f}')
PY
)
args=(--model "$LLAMA_PATH" --calib "$out/search.pt" --base x1.4 --steps "$steps" --g 4 --nsur 2 --nheld 16)
if [[ ! -f "$out/search/result.json" ]]; then
    python -u ../scripts/rco.py "${args[@]}" --db "$out/bank" --options "$out/bank/options.json" --budgets "$budget" --out "$out/search" 2>&1 | tee "$out/search.log"
fi
if [[ ${CONTROLS:-1} == 1 ]]; then
    if [[ ! -f "$out/plain/result.json" ]]; then
        python -u ../scripts/rco.py "${args[@]}" --db "$out/db" --options "$opt" --budgets "$budget" --out "$out/plain" 2>&1 | tee "$out/plain.log"
    fi
    if [[ ! -f "$out/blocks/result.json" ]]; then
        python -u ../scripts/rco_steps.py "${args[@]}" --db "$out/db" --options "$opt" --budget "$budget" --block_rows 256 --out "$out/blocks" 2>&1 | tee "$out/blocks.log"
    fi
fi
if [[ ${EVAL:-1} == 1 ]]; then
    variants=(rco dp_surrogate)
    if [[ ${CONTROLS:-1} == 1 ]]; then variants+=(plain blocks); fi
    for variant in "${variants[@]}"; do
        action=select
        source_dir="$out/bank"
        search="$out/search"
        method="$variant"
        config="$search/${tag}_$variant.json"
        if [[ "$variant" == plain || "$variant" == blocks ]]; then
            action=raw
            source_dir="$out/db"
            search="$out/$variant"
            method=rco
            config="$search/${tag}_rco.json"
            if [[ "$variant" == blocks ]]; then config="$search/rco.json"; fi
        fi
        dest="$out/frozen_$variant"
        if [[ ! -f "$dest/replay.json" ]]; then
            tmp=$(mktemp -d "$out/select.XXXXXXXX")
            python ../scripts/rd_bank.py "$action" "$source_dir" "$config" "$tmp/frozen"
            mv -T "$tmp/frozen" "$dest"
            rmdir "$tmp"
        fi
        python ../scripts/rate.py "$dest"
        python - "$search/result.json" "$tag" "$method" "$dest/rate.json" "$budget" <<'PY'
import sys,json
_,search,tag,v,rate,budget=sys.argv
r=json.load(open(search))
a=r.get(tag,r)[v]
b=json.load(open(rate))["model"]
for metric in ("ideal_bpw","huffman_bpw"):
    assert abs(a[metric]-b[metric])<1e-7
assert b["ideal_bpw"]<=float(budget)+1e-6
PY
        if [[ ! -f "$dest/result.json" ]]; then
            python -u main.py "${s[@]}" --start_block 16 --resume_dump "$dest" --dump_dir "$dest" 2>&1 | tee "$dest/eval.log"
        fi
    done
fi
