## Evaluation of 0046 (forward test of the unified model): REJECT

All four steps ran without error. Numbers below are from `D:/NeuBacH/runs/0046-forward-unified/verdict.json`; observation counts are from the two `scorecard.json` files.

### Verdict and reasons
- **Verdict:** reject (judged 2026-12-07T21:39:13, `errors` empty).
- **Only reason, verbatim:** "target not met: blank_far.product.bias_64-73 better by 0.0309 (asked 1) in 51.0% of the resamples (asked 97.5%)"
- **Guarded metrics:** 0 worse, 202 better.
- **Absolute standards:** the candidate meets 1 of 16 (`tests.failed` only). The other 15 are reported "missing" because they refer to suites `blank`, `crab_tested`, `crab_after`, which a forward run does not have. The verdict holds no count for the reference.

### Pre-checks
- **Registration:** the card's SHA-256 starts `7045b5f96fca6a19cc538cc7`, matching line 44 of `harness/register.jsonl` (id 0046, registered 2026-12-07T20:19:04, code `170e5b83c5ba041fe1e16182`). The scorecard's code hash is the same, and it was created at 21:38:59, after registration.
- **Configuration:** the suites are the five of `docs/experiments/0008-forward-reference.config.json`, not those of `harness/baseline.json`; the card says so. `table`, `reduced`, `seconds`, `starts` and `caldb` are identical to the reference configuration.
- **Model root:** `E:/NeuBacH/m2_f22h`, which is neither the baseline's `D:/NeuBacH/y17_25r_e` nor the reference's `D:/NeuBacH/y17_22r`.
- **Wide-band files differ from the reference, and the card does not explain it:**
  - the three blank suites use `E:/NeuBacH/inputs_v1/wide_band.parquet` (reference: `D:/NeuBacH/y17_25r/wide_band.parquet`);
  - `crab_forward` uses `E:/NeuBacH/crab_m2f22h/wide_band.parquet` (reference: `D:/NeuBacH/crab_f22/wide_band.parquet`);
  - `crab_new_forward` uses the same file as the reference.

### Targets
| Metric | Reference | Candidate | Improvement | Asked | Share of resamples better | Met |
|---|---|---|---|---|---|---|
| `blank_far.product.sigma_26-100` | 3.757 | 0.867 | 2.889 | 1.5 | 1.000 | yes |
| `blank_far.product.chi2_dof` | 15.37 | 2.849 | 12.52 | 8.0 | 1.000 | yes |
| `blank_forward.product.sigma_154-258` | 4.745 | 1.035 | 3.710 | 1.5 | 1.000 | yes |
| `blank_far.product.bias_64-73` | -1.825 | -1.794 | 0.0309 | 1.0 | 0.510 | **no** |

All four are paired; the z values are 9.15, 6.19, 3.41 and 0.12.

### Controls
| Metric | Reference | Candidate | Moved | Allowed | Share worse / better | OK |
|---|---|---|---|---|---|---|
| `blank_forward.product.time_ratio` | 1.967 | 1.974 | 0.0067 | 0.05 | 0.003 / 0.997 | yes |
| `blank_near.product.sigma_26-100` | 0.7079 | 0.7147 | 0.0068 (worse) | 0.15 | 0.487 / 0.513 | yes |

### Pairing and observation counts
Every suite and usage is paired per observation: the observation lists are identical and in the same order in both runs. All bias, sigma, shape, chi2, lc and pair metrics carry `paired: true`. The few unpaired entries per usage are info-type metrics (3 per product usage, 1 per trees usage, 2 per Crab usage, plus tests).

| Suite | trees | product | product_level |
|---|---|---|---|
| `blank_forward` | 196 / 196 | 199 / 199 | 199 / 199 |
| `blank_near` | 58 / 58 | 61 / 61 | 61 / 61 |
| `blank_far` | 138 / 138 | 138 / 138 | 138 / 138 |
| `crab_forward` | 3 / 3 | 3 / 3 | not present |
| `crab_new_forward` | 9 / 9 | 9 / 9 | not present |

Counts are candidate / reference. The trees usage has three fewer observations than the product in `blank_forward` and `blank_near`, in both runs alike.

### Worse guarded metrics
None.

### Better guarded metrics (202), reference -> candidate
Share of resamples better is 1.000 unless given in brackets.

**blank_forward.trees (19)**
- bias: 26-100 -2.845 -> -0.3059; 27-35 -6.369 -> -0.4132; 35-50 -7.738 -> -0.3244; 50-64 2.914 -> 0.1897; 64-73 -2.861 -> -1.996
- sigma: 26-100 4.651 -> 1.235; 27-35 6.265 -> 1.596; 35-50 6.188 -> 1.245; 50-64 3.109 -> 1.247; 64-73 4.877 -> 1.748; 73-102 3.578 -> 1.333; 102-154 3.647 -> 1.513; 154-258 4.563 -> 1.714
- shape_tilt 3.47 -> 0.9571; chi2_dof 19.84 -> 2.863; chi2_tail 96.43 -> 72.45
- lc_z_good 4.737 -> 1.279; lc_sigma_good 4.9 -> 1.354; lc_beyond_3 39.18 -> 4.97

**blank_forward.product (25)**
- bias: 26-100 -0.6585 -> -0.1511; 27-35 -2.322 -> 0.02461; 35-50 -2.114 -> -0.1254; 50-64 1.608 -> -0.1121; 102-154 0.6435 -> 0.2883 [0.977]; 154-258 1.07 -> 0.5319 [0.987]
- sigma: 26-100 3.168 -> 0.8278; 27-35 4.893 -> 1.139; 35-50 5.13 -> 0.9605; 50-64 2.656 -> 0.7974; 64-73 3.084 -> 1.269; 73-102 2.735 -> 0.8649; 102-154 3.318 -> 0.9171; 154-258 4.745 -> 1.035
- shape_line 1.918 -> 1.305; shape_tilt 3.617 -> 0.7234; chi2_dof 11.46 -> 2.376; chi2_tail 92.46 -> 61.31
- lc_z_good 3.292 -> 1.205; lc_sigma_good 3.596 -> 1.024; lc_z_added 2.978 -> 1.053; lc_sigma_added 3.605 -> 1.147; lc_z_after 2.226 -> 0.7849; lc_sigma_after 3.401 -> 1.101; lc_beyond_3 22.12 -> 1.791

**blank_forward.product_level (26)**
- bias: 26-100 -0.6111 -> -0.3408 [0.977]; 27-35 -2.26 -> -0.1935; 35-50 -2.07 -> -0.304; 50-64 1.659 -> -0.3203; 73-102 0.9062 -> 0.3605; 102-154 0.7066 -> 0.02593; 154-258 1.07 -> 0.5319 [0.987]
- sigma: 26-100 2.438 -> 0.7008; 27-35 4.142 -> 1.052; 35-50 4.679 -> 0.8422; 50-64 2.097 -> 0.6061; 64-73 2.853 -> 1.254; 73-102 1.943 -> 0.6876; 102-154 2.125 -> 0.583; 154-258 4.745 -> 1.035
- shape_line 1.773 -> 1.264; shape_tilt 3.682 -> 0.7057; chi2_dof 11.74 -> 2.282; chi2_tail 92.96 -> 57.29
- lc_z_good 3.532 -> 1.42; lc_sigma_good 2.735 -> 0.8765; lc_z_added 3.251 -> 1.189; lc_sigma_added 3.077 -> 1.042; lc_z_after 2.355 -> 0.8104; lc_sigma_after 3.052 -> 1.069; lc_beyond_3 19.24 -> 1.711

**blank_near.trees (12)**
- bias: 26-100 0.5157 -> 0.06375 [0.983]; 27-35 -1.067 -> 0.02758 [0.997]; 35-50 -1.906 -> -0.1517; 50-64 3.296 -> 0.2193; 73-102 1.71 -> 0.5626; 102-154 1.084 -> 0.2942; 154-258 1.722 -> 0.8485 [0.997]
- sigma_64-73 1.473 -> 0.7197; shape_line 1.683 -> 0.8403; shape_tilt 1.268 -> 0.4687; chi2_dof 4.481 -> 1.335; chi2_tail 87.93 -> 17.24

**blank_near.product (14)**
- bias: 35-50 -1.177 -> -0.1092; 50-64 1.179 -> 0.02379; 64-73 -0.7535 -> -0.279; 73-102 0.8251 -> 0.4328; 102-154 0.7185 -> 0.1192 [0.997]; 154-258 1.126 -> 0.5325
- sigma: 27-35 1.224 -> 0.8892 [0.980]; 50-64 1.136 -> 0.7542; 64-73 1.186 -> 0.4955; 154-258 1.6 -> 1.087 [0.993]
- shape_line 1.091 -> 0.6296; shape_tilt 1.12 -> 0.4214; chi2_dof 2.612 -> 1.307; chi2_tail 75.41 -> 22.95

**blank_near.product_level (19)**
- bias: 26-100 -0.4268 -> -0.225 [0.983]; 27-35 -0.9793 -> -0.1882; 35-50 -1.55 -> -0.3664; 50-64 0.6694 -> -0.2781 [0.997]; 64-73 -0.922 -> -0.4343; 73-102 0.3675 -> 0.148 [0.987]; 154-258 1.126 -> 0.5325
- sigma: 27-35 1.064 -> 0.6682; 35-50 1.065 -> 0.6875; 50-64 0.8741 -> 0.452; 64-73 1.205 -> 0.4326; 154-258 1.6 -> 1.087 [0.993]
- shape_line 1.023 -> 0.5144; shape_tilt 1.096 -> 0.409; chi2_dof 2.604 -> 1.255; chi2_tail 77.05 -> 14.75
- lc_sigma_good 0.8295 -> 0.6408; lc_z_added 1.457 -> 0.9962; lc_beyond_3 1.399 -> 0.5675 [0.990]

**blank_far.trees (20)**
- bias: 26-100 -4.408 -> -0.4866; 27-35 -8.808 -> -0.6328; 35-50 -10.37 -> -0.41; 50-64 2.734 -> 0.1756; 64-73 -4.313 -> -2.774 [0.997]; 102-154 -1.653 -> 0.7659 [0.993]
- sigma: 26-100 4.825 -> 1.241; 27-35 6.099 -> 1.613; 35-50 5.677 -> 1.248; 50-64 3.575 -> 1.301; 64-73 5.136 -> 1.534; 73-102 3.884 -> 1.332; 102-154 4.028 -> 1.556; 154-258 5.011 -> 1.654
- shape_tilt 2.896 -> 0.9852; chi2_dof 26.3 -> 3.506; chi2_tail 100 -> 95.65
- lc_z_good 5.599 -> 1.327; lc_sigma_good 5.022 -> 1.366; lc_beyond_3 54.72 -> 5.512

**blank_far.product (23)**
- bias: 26-100 -0.9927 -> -0.2513; 27-35 -3.261 -> -0.02712; 35-50 -2.585 -> -0.1336; 50-64 1.819 -> -0.1786
- sigma: 26-100 3.757 -> 0.867; 27-35 5.685 -> 1.237; 35-50 6.12 -> 0.9905; 50-64 3.08 -> 0.8157; 64-73 3.589 -> 1.235; 73-102 3.246 -> 0.88; 102-154 3.936 -> 0.9144; 154-258 5.603 -> 1.015
- shape_line 2.165 -> 1.192; shape_tilt 4.162 -> 0.8109; chi2_dof 15.37 -> 2.849; chi2_tail 100 -> 78.26
- lc_z_good 3.842 -> 1.242; lc_sigma_good 4.043 -> 1.053; lc_z_added 3.501 -> 1.095; lc_sigma_added 4.283 -> 1.191; lc_z_after 2.519 -> 0.8231; lc_sigma_after 3.895 -> 1.161; lc_beyond_3 31.07 -> 2.201

**blank_far.product_level (24)**
- bias: 27-35 -2.903 -> -0.1963; 35-50 -2.333 -> -0.2723; 50-64 2.152 -> -0.3409; 73-102 1.176 -> 0.4664; 102-154 1.029 -> 0.1685
- sigma: 26-100 2.908 -> 0.7787; 27-35 4.86 -> 1.185; 35-50 5.581 -> 0.9015; 50-64 2.309 -> 0.6648; 64-73 3.317 -> 1.24; 73-102 2.249 -> 0.7143; 102-154 2.464 -> 0.5763; 154-258 5.603 -> 1.015
- shape_line 1.941 -> 1.133; shape_tilt 4.223 -> 0.7895; chi2_dof 15.79 -> 2.737; chi2_tail 100 -> 76.09
- lc_z_good 4.138 -> 1.52; lc_sigma_good 3.124 -> 0.952; lc_z_added 3.787 -> 1.265; lc_sigma_added 3.628 -> 1.124; lc_z_after 2.652 -> 0.8718; lc_sigma_after 3.457 -> 1.17; lc_beyond_3 26.92 -> 2.201

**crab_forward.trees (5)**
- chi2_dof 40.24 -> 9.799; chi2_worst 91.43 -> 19.07; flux_scatter 1.136 -> 0.5323; pair_chi2 3143 -> 301.5; lc_beyond_3 1.796 -> 0

**crab_forward.product (5)**
- chi2_dof 6.668 -> 5.824; chi2_worst 10.7 -> 10.18; pair_chi2 681.9 -> 171.4; lc_chi2_bin 3.983 -> 1.322; lc_beyond_3 3.766 -> 0.1299

**crab_new_forward.trees (7)**
- chi2_dof 46.05 -> 10.49; chi2_worst 85.58 -> 17.87; flux_scatter 0.8775 -> 0.6424 [0.990]; pair_chi2 1236 -> 108.4; line_scatter 4.373 -> 1.215; lc_chi2_bin 2.449 -> 1.449; lc_beyond_3 0.7847 -> 0.3487

**crab_new_forward.product (3)**
- chi2_dof 8.815 -> 6.661; pair_chi2 507.8 -> 107.9; lc_chi2_bin 2.443 -> 1.478

### Metrics the card's `controls_note` names that are not in the better list
| Metric | Reference | Candidate | Share better |
|---|---|---|---|
| `blank_far.trees.shape_line` | 1.785 | 1.51 | 0.967 |
| `crab_forward.trees.index_scatter` | 0.007194 | 0.003612 | 0.784 |
| `crab_forward.product.index_scatter` | 0.004303 | 0.002413 | 0.784 |
| `crab_new_forward.trees.index_scatter` | 0.003841 | 0.002931 | 0.802 |
| `crab_new_forward.product.index_scatter` | 0.003841 | 0.0035 | 0.603 |

### Irregularities
- **The failed target is the product's line bin only.** `blank_far.product.bias_64-73` stays at -1.794 (reference -1.825), while the same bin in the trees usage moved -4.313 -> -2.774 and `blank_far.product.sigma_64-73` moved 3.589 -> 1.235.
- **Crab trees-usage values in the card differ from the reference run.** The card's note (c) quotes "6.67 / 8.82, 682 / 508, 0.0043 / 0.0038" for the trees; in the reference run these are the product-usage values. The trees usage there has chi2_dof 40.24 / 46.05 and pair_chi2 3143 / 1236.
- **Run time:** 962 s for 312 metrics, against 743 s for the reference run.
- **Tests:** 178 passed, 72 warnings. No errors or tracebacks in the scorecard log; no NaN or None values, and no metric present on one side only.
- **`quick` field:** it is 1 in both scorecards (no `--quick` was passed; the gate did not treat it as a quick run). Bootstrap is 300 in both.
- **Provenance:** commit `1123816`, 2 uncommitted files at scorecard time.
- **Working tree:** `docs/backlog.md` shows as modified and I did not touch it. `docs/experiments/LEDGER.md` was modified by the gate (line 0046 appended). `harness/register.jsonl` was already modified at the start.
- Nothing was written into `D:/NeuBacH/runs/0008-forward-reference`, `D:/NeuBacH/sealed` was not touched, and there were no commits.

### Files
- `D:/NeuBacH/runs/0046-forward-unified/scorecard.json`
- `D:/NeuBacH/runs/0046-forward-unified/verdict.json`
- `D:/NeuBacH/runs/0046-forward-unified/scorecard.png`
- `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0046\verdict_card.json` (copy of the verdict)
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (line 0046)
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\0046-scorecard.log` (scorecard log)
