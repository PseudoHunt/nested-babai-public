# Low-entropy 4-bit weights: step-width RCO

Goal: a 4-bit model whose entropy-coded size is close to 3 bits/weight.

Weights stay on one ordinary 4-bit grid (one scale per 128-weight group). Widening the step after the usual scale search puts
more weights on the middle levels, which lowers entropy. This experiment lets RCO (Helcig & Alistarh, arXiv 2605.00649) choose
**how much to widen the step for each block of 256 output rows** (1.0x / 1.2x / 1.4x / 1.6x / 1.8x), minimising the model's KL
to FP16 on wikitext2 *train* text, with total entropy fixed as a hard budget. Nothing is tuned on test PPL.

## Run it
1. Set up the environment as in `HANDOFF.md` section 1 and edit `env.sh` (venv, `HF_HOME`, `NB_ROOT`, `LLAMA_PATH`).
   Leave `HF_HUB_OFFLINE` / `HF_DATASETS_OFFLINE` unset for the first run so the datasets can download.
2. Make sure nothing else is using the GPU (`nvidia-smi`). It needs a 24 GB card.
3. Start it in the background, so closing the terminal does not stop it:
   ```bash
   nohup scripts/run_step_rco.sh > step_rco.log 2>&1 &
   tail -f step_rco.log
   ```

On an A30, expect about 75 min to solve every layer at 5 widths, 20-40 min for the search (estimate; not yet timed at full
size), and 25 min for the final model. If it is interrupted, run the same command again: finished stages are skipped, an
unfinished stage restarts.

## Read the result
The last lines of `step_rco.log` show the final model next to the number to beat: the same 1.4x step everywhere.
The default budget is that model's entropy, so the comparison is at equal size.

| file in `results/step_rco/` | content |
|---|---|
| `search.log` | held-out KL of each uniform width, of a simple allocator (`DP-surrogate`), and of `RCO` |
| `search/rco.json` | chosen width for every row block |
| `final/result.json`, `final/rate.json` | PPL; entropy, ideal and Huffman bits/weight |

If `RCO` is not below `uniform x1.4` on KL in `search.log`, do not expect a PPL gain.

## Variations
- Whole layers instead of row blocks, reusing the solved layers:
  ```bash
  mkdir -p results/step_rco_layer && ln -s "$(realpath results/step_rco/db)" results/step_rco_layer/db
  BLOCK_ROWS=0 scripts/run_step_rco.sh results/step_rco_layer
  ```
- Another entropy budget: run `scripts/rco_steps.py` directly with `--budget <mean ideal bpw>`.
- One uniform width, no RCO: `scripts/run.sh TAG 0 4 --scale_mult 1.4`.

## What was added
- `scripts/rco_steps.py`, `scripts/run_step_rco.sh`, `scripts/step_options.json`: this experiment.
- `scripts/rco.py`: per-layer RCO over nested refinement levels (the earlier version).
- Solver flags, all off by default: `--scale_mult` (widen the step), `--rtn_scales` (min/max scales, no search),
  `--rate_kappa` / `--rate_ref` / `--rate_ref_mult` (bit-counting nested rule), `--rco_db_options`, `--layer_options`,
  `--start_block` / `--resume_dump`.
- `NB_GPU_LOCK=<file>`: runs sharing one GPU take turns on the memory-heavy Hessian stage (about 16 GB).

Tested end to end on a tiny random Llama; the full Llama-3.2-1B run has not been done yet.
