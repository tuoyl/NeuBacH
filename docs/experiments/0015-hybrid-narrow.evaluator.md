## Experiment 0015 (hybrid-narrow): REJECT

**Pre-checks**
- Card registered with its present content: SHA-256 `8c2a2f67e581c9b9aca68d5e...` matches line 14 of `harness/register.jsonl` (id 0015, registered 2026-12-03T12:11:15).
- Config vs `harness/baseline.json`: same four suites, same `table`, `reduced`, `seconds`, `starts`, and blank-sky `wide_band`. Model root differs (`D:/NeuBacH/m2_hyb2` vs `D:/NeuBacH/y17_25r_e`). Predictions come from the new roots, as the card says. One difference the card covers only implicitly: the Crab suites use `D:/NeuBacH/crab_m2hyb2/wide_band.parquet` instead of `D:/NeuBacH/crab_r5/wide_band.parquet` (the card names the new Crab directory but does not say why its wide-band file is a different one).

**Verdict (verdict.json, 2026-12-03T13:22:29): reject. `errors` is empty.**

Reasons, verbatim (one):
- "9 guarded metrics are worse: blank.product.sigma_27-35, blank.product.sigma_73-102, blank.product.shape_tilt, blank.product_level.sigma_27-35, blank.product_level.sigma_102-154 ..."

**Targets**

| metric | asked | change | share better | met |
|---|---|---|---|---|
| blank.trees.shape_line | 0.15 | 0.334 (1.144 -> 0.8099 %) | 1.00 | yes |
| blank_new.trees.shape_line | 0.12 | 0.328 (1.052 -> 0.7241 %) | 1.00 | yes |

**Controls**

| metric | within | moved | ok |
|---|---|---|---|
| blank.product.time_ratio | 0.03 | 1.1e-06 | yes |

**Guarded metrics worse (9)**

| metric | baseline -> candidate | share worse |
|---|---|---|
| blank.product.sigma_27-35 | 0.8477 -> 0.8988 % | 99% |
| blank.product.sigma_73-102 | 0.7509 -> 0.7996 % | 100% |
| blank.product.shape_tilt | 0.5704 -> 0.6042 % | 100% |
| blank.product_level.sigma_27-35 | 0.5825 -> 0.6903 % | 100% |
| blank.product_level.sigma_102-154 | 0.4336 -> 0.493 % | 100% |
| blank_new.trees.sigma_73-102 | 1.043 -> 1.149 % | 100% |
| blank_new.product.sigma_73-102 | 0.8466 -> 0.9068 % | 100% |
| blank_new.product_level.sigma_27-35 | 0.9805 -> 1.065 % | 100% |
| blank_new.product_level.sigma_102-154 | 0.5457 -> 0.6251 % | 100% |

**Metrics better (27)**

| metric | baseline -> candidate |
|---|---|
| blank.trees.bias_35-50 | 0.175 -> 0.09933 % |
| blank.trees.sigma_64-73 | 1.318 -> 0.9912 % |
| blank.trees.sigma_154-258 | 1.779 -> 1.706 % |
| blank.trees.shape_line | 1.144 -> 0.8099 % |
| blank.trees.lc_beyond_3 | 1.598 -> 1.372 % |
| blank.product.inject_0.error | 1.506 -> 1.448 mCrab |
| blank.product.inject_10.error | 1.512 -> 1.458 mCrab |
| blank.product.inject_100.error | 1.565 -> 1.524 mCrab |
| blank_new.trees.bias_50-64 | 0.2977 -> 0.1552 % |
| blank_new.trees.sigma_50-64 | 1.313 -> 1.17 % |
| blank_new.trees.bias_64-73 | 0.3821 -> 0.09215 % |
| blank_new.trees.sigma_64-73 | 1.386 -> 1.127 % |
| blank_new.trees.sigma_154-258 | 1.952 -> 1.876 % |
| blank_new.trees.shape_line | 1.052 -> 0.7241 % |
| blank_new.trees.shape_tilt | 0.884 -> 0.8403 % |
| blank_new.product.sigma_50-64 | 0.9739 -> 0.92 % |
| blank_new.product.sigma_64-73 | 1.127 -> 0.952 % |
| blank_new.product.shape_line | 0.9741 -> 0.8063 % |
| blank_new.product_level.sigma_64-73 | 1.119 -> 0.9154 % |
| blank_new.product_level.shape_line | 0.8726 -> 0.7325 % |
| crab_tested.trees.chi2_dof | 1.479 -> 1.111 |
| crab_tested.trees.chi2_worst | 2.289 -> 1.815 |
| crab_tested.trees.pair_chi2 | 117.7 -> 88.33 |
| crab_after.trees.chi2_dof | 2.443 -> 2.023 |
| crab_after.trees.chi2_worst | 5.41 -> 4.592 |
| crab_after.product.chi2_dof | 2.13 -> 1.996 |
| crab_after.product.chi2_worst | 5.529 -> 5.298 |

**Standards (absolute): candidate 12 of 16, baseline 12 of 16; the same four fail in both.**
Candidate values are from this run's verdict.json; baseline values are from the `absolute` block of `D:/NeuBacH/runs/0007-calibration-by-era/verdict.json` (12/16 also agrees with `docs/state.md`).

| standard | range | baseline | candidate | candidate ok |
|---|---|---|---|---|
| tests.failed | [0, 0] | 0 | 0 | ok |
| blank.product.sigma_26-100 | <= 0.7 | 0.681 | 0.6985 | ok |
| blank.product.sigma_64-73 | <= 1.0 | 0.8811 | 0.9605 | ok |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.054 | -0.0511 | ok |
| blank.product.chi2_dof | [0.85, 1.15] | 0.9714 | 0.9488 | ok |
| blank.product.lc_z_good | [0.85, 1.15] | 1.0083 | 1.0110 | ok |
| blank.product.lc_z_added | [0.85, 1.15] | 1.0096 | 1.0099 | ok |
| blank.product.lc_z_after | [0.85, 1.15] | 1.0194 | 1.0266 | ok |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.034 | 1.0950 | ok |
| blank.product.inject_10.bias | [-0.2, 0.2] | -0.0189 | 0.0684 | ok |
| blank.product.time_ratio | >= 2.0 | 2.1291 | 2.1291 | ok |
| crab_tested.product.chi2_dof | <= 1.2 | 1.2868 | 1.2287 | NOT |
| crab_tested.product.index_scatter | <= 0.004 | 0.0033 | 0.0027 | ok |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.8207 | 0.8108 | NOT |
| crab_after.product.chi2_dof | <= 1.5 | 2.1297 | 1.9955 | NOT |
| crab_after.product.index_scatter | <= 0.004 | 0.0052 | 0.0048 | NOT |

**Oddities**
- No errors while running. Scorecard: 224 metrics in 1335 s (baseline log: 224 in 1334 s). Observation counts are identical to the baseline log in every suite (blank 289/297/297, blank_new 396/403/403, crab_tested 18/18, crab_after 9/9).
- Unit tests: 151 passed here, 139 in the baseline log (more tests exist now; none failed).
- `gate judge` exited with code 1; that came with the reject verdict, not with an error message. `page.py` exited 0.
- Three standards that still pass moved towards their limits: `blank.product.sigma_26-100` 0.681 -> 0.6985 (limit 0.7), `blank.product.sigma_64-73` 0.8811 -> 0.9605 (limit 1.0), `blank.product.inject_10.pull` 1.034 -> 1.095 (limit 1.15). The gate does not list any of them as worse.
- `blank.product.sigma_64-73` rose on the older blank sky while `blank.trees.sigma_64-73` and the `blank_new` 64-73 keV product metrics fell.
- The gate's console output and the `reasons` string truncate the list of worse metrics after five; all nine are in the table above.

**Files**
- `D:/NeuBacH/runs/0015-hybrid-narrow/scorecard.json`
- `D:/NeuBacH/runs/0015-hybrid-narrow/verdict.json`
- `D:/NeuBacH/runs/0015-hybrid-narrow/scorecard.png` (page against the baseline)
- `D:/NeuBacH/runs/0015-hybrid-narrow.log`
- `docs/experiments/LEDGER.md` (row for 0015 appended by the gate)

Nothing was rerun, no other file was edited, `--sealed` was not used.
