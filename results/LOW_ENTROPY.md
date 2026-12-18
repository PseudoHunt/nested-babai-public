# Low-entropy 4-bit runs (Llama-3.2-1B, A30, calibration seed 0, group size 128)

Code entropy = Shannon entropy of the weight codes. Ideal / Huffman bpw also include scales, zeros and code tables.
FP16: wiki2 9.751, c4-new 14.021.

| run (`results/runs/`) | what it is | wiki2 PPL | c4-new PPL | code entropy | ideal bpw | Huffman bpw |
|---|---|---|---|---|---|---|
| `local_w3_s0` | 3-bit, searched scales | 12.034 | 20.146 | 2.817 | 2.966 | 2.996 |
| `local_w3_rtn_s0` | 3-bit, RTN scales (no search) | 13.821 | 25.672 | 2.589 | 2.737 | 2.782 |
| `local_C_l0.0759_s0` | nested 3->4, 1% refined | 11.735 | 19.456 | 2.882 | 3.031 | 3.086 |
| `local_C_p8_s0` | nested 3->4, 8% refined | 11.276 | 18.298 | 3.166 | 3.315 | 3.361 |
| `local_rco_nested_s0` | RCO per layer: 3-bit, nested 3->4 at three levels, or 4-bit (`allocation.json`) | 10.989 | 17.713 | 3.152 | 3.302 | 3.343 |
| `local_w4_rtn_s0` | 4-bit, RTN scales (no search) | 11.091 | 19.336 | 3.618 | 3.775 | 3.801 |
| `local_w4_step1.4_s0` | 4-bit, searched scales widened 1.4x | 10.943 | 17.361 | 3.232 | 3.389 | 3.427 |
| `local_w4_ra1.36_s0` | 4-bit, 1.36x step + bit-counting nested rule | 10.988 | 17.590 | 3.227 | 3.383 | 3.422 |
| `step_rco/final` | 4-bit, step-width RCO over 256-row blocks (5 widths, budget = 1.4x entropy) | 10.877 | 17.376 | 3.223 | 3.380 | 3.421 |
| `step_rco_layer/final` | 4-bit, step-width RCO over whole layers | 10.943 | 17.401 | 3.227 | 3.383 | 3.425 |
| `w4_s0` (earlier run, A100) | 4-bit, searched scales | 10.224 | 15.428 | 3.718 | 3.875 | 3.902 |

Notes
- The automatic table in `SUMMARY.md` calls every `local_w4_*` run "native W4"; use the descriptions above.
- The 1.4x step and the 8% nested run are not at equal entropy (3.232 vs 3.166), so their PPL gap overstates the difference.
- The 1.4x factor came from a weight-rounding-error test, not from PPL. The bit-counting rule gave no gain at about equal entropy.
- One seed per run; small PPL differences (a few hundredths) are not conclusive.
- `local_rco_nested_s0` had the 8% nested run's ideal bpw (3.315) as its budget. Search used wikitext2 train text only (`search_log.txt`).
  It is not at equal entropy with the 1.4x step run (3.152 vs 3.232).
- Step-width RCO (2026-12-17, same A30): see "Results" in `STEP_RCO.md`. Held-out KL is higher than uniform 1.4x for both variants, so the wiki2 gain of the block variant is not supported by the search metric.
