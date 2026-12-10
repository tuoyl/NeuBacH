## Evaluation of 0020 (cut2024-rolling): REJECT

All numbers are from `D:/NeuBacH/runs/0020-cut2024-rolling/verdict.json` (judged 2026-12-03T20:32:02 against `D:/NeuBacH/runs/0020-cut2024-reference`).

**Pre-checks**
- **Registration:** the card's SHA-256 starts `4b3dcc739b42daf532b7ae3f`, which is line 19 of `harness/register.jsonl` with id 0020 (registered 19:53:35, code `64459d546fe0caf6a747e102`).
- **Configuration:** the suites are the forward ones (`blank_forward`, `blank_near`, `blank_far`, `crab_new_forward`), not those of `harness/baseline.json`; the card names its own reference config. Against that reference every table is the same file with the same hash, and only the predictions differ. The model root `D:/NeuBacH/m2_f23s` is neither the baseline's (`y17_25r_e`) nor the reference's (`m2_f23p`).
- **Scorecard:** full run, exit 0, 280 metrics in 302 s, `errors: []`.

**Reasons (verbatim)**
1. `target not met: blank_far.product.chi2_dof better by 0.587 (asked 0.6) in 100.0% of the resamples (asked 97.5%)`
2. `control moved: crab_new_forward.trees.pair_chi2 by 72.6, allowed 40`

**Targets**

| metric | reference -> candidate | asked | change | share better | met |
|---|---|---|---|---|---|
| blank_far.trees.chi2_dof | 4.139 -> 2.858 | 1.0 | 1.282 (7.3 sigma) | 100% | yes |
| blank_far.product.chi2_dof | 2.932 -> 2.345 | 0.6 | 0.587 (4.4 sigma) | 100% | NO |

**Controls**

| metric | reference -> candidate | allowed | moved | ok |
|---|---|---|---|---|
| blank_near.product.sigma_26-100 | 0.7099 -> 0.7067 % | 0.08 | 0.0032 | yes |
| blank_near.product.lc_beyond_3 | 1.426 -> 1.367 % | 0.6 | 0.059 | yes |
| blank_far.product.sigma_26-100 | 3.287 -> 3.240 % | 0.4 | 0.047 | yes |
| crab_new_forward.trees.pair_chi2 | 89.4 -> 162.0 | 40 | 72.6 | NO |
| blank_forward.product.time_ratio | 1.975 -> 1.975 | 0.03 | 0.00003 | yes |

The failed control is worse in 83% of the resamples (1.2 sigma, 7 observations).

**Guarded metrics:** `worse: []`, because none of these suites is guarded by `harness/rules.json`. `tests.failed` is 0 -> 0.

**Standards:** the candidate meets 1 of 16 (`tests.failed` only). The other 15 are keyed on `blank.*`, `crab_tested.*` and `crab_after.*`, which these configs do not contain, so they are "missing" for both runs. `verdict.json` gives no baseline count; the reference also has `tests.failed` = 0.

### Worse than the reference in at least 97% of the resamples
There are 44 such metrics beyond the slack of the rules. The share of resamples in which each is worse is in brackets. `blank_forward` is the union of near and far.

| suite.usage | metric: reference -> candidate (share worse) |
|---|---|
| blank_near.trees | sigma_64-73 0.690 -> 0.737 % (99.3%); shape_line 0.651 -> 0.795 % (100%); shape_tilt 0.773 -> 0.966 % (99.7%); lc_beyond_3 1.926 -> 2.201 % (100%) |
| blank_near.product | bias_26-100 -0.187 -> -0.261 % (99.0%); sigma_64-73 0.610 -> 0.660 % (99.7%); sigma_154-258 1.147 -> 1.185 % (99.3%); shape_tilt 0.668 -> 0.810 % (97.7%); chi2_tail 8.57 -> 25.71 % (99.7%) |
| blank_near.product_level | sigma_64-73 0.620 -> 0.685 % (100%); sigma_102-154 0.505 -> 0.629 % (99.3%); sigma_154-258 1.147 -> 1.185 % (99.3%); shape_tilt 0.673 -> 0.815 % (98.3%) |
| blank_far.trees | bias_50-64 0.916 -> 1.122 % (98.0%); bias_64-73 1.269 -> 1.538 % (97.0%); sigma_64-73 5.306 -> 5.595 % (100%); sigma_73-102 5.563 -> 5.870 % (99.7%); sigma_102-154 6.181 -> 6.420 % (99.7%); shape_line 1.024 -> 1.139 % (97.7%); shape_tilt 1.456 -> 1.882 % (100%) |
| blank_far.product | sigma_154-258 4.119 -> 4.206 % (99.7%); shape_line 0.982 -> 1.192 % (100%); shape_tilt 1.201 -> 1.487 % (99.0%) |
| blank_far.product_level | sigma_50-64 1.191 -> 1.232 % (99.3%); sigma_64-73 2.346 -> 2.577 % (98.0%); sigma_154-258 4.119 -> 4.206 % (99.7%); shape_line 1.486 -> 1.676 % (99.3%); shape_tilt 1.119 -> 1.360 % (99.0%); lc_sigma_good 1.460 -> 1.537 % (99.7%) |
| blank_forward.trees | sigma_64-73 4.376 -> 4.607 % (100%); sigma_73-102 4.593 -> 4.805 % (99.7%); sigma_102-154 5.079 -> 5.285 % (100%); shape_line 0.905 -> 1.031 % (99.7%); shape_tilt 1.253 -> 1.611 % (100%) |
| blank_forward.product | bias_154-258 0.316 -> 0.622 % (97.0%); sigma_154-258 3.373 -> 3.451 % (99.0%); shape_line 0.857 -> 1.019 % (100%); shape_tilt 1.071 -> 1.287 % (99.3%) |
| blank_forward.product_level | bias_50-64 0.132 -> 0.241 % (98.0%); sigma_64-73 1.953 -> 2.133 % (98.3%); bias_154-258 0.316 -> 0.622 % (97.0%); sigma_154-258 3.373 -> 3.451 % (99.0%); shape_line 1.219 -> 1.376 % (99.7%); shape_tilt 1.016 -> 1.197 % (99.3%) |

- **Within the slack, though worse in at least 97%:** the six `time_ratio` metrics (changes of 2e-5 to 5e-5); `crab_new_forward.trees.index_scatter` 0.00165 -> 0.00318 (97.3%); `crab_new_forward.product.lc_chi2_bin` 1.609 -> 1.624 (99.3%).
- **Just under the 97% line:** `crab_new_forward.product.pair_chi2` 79.1 -> 121.7 (96.7%); `blank_near.product.chi2_dof` 1.204 -> 1.356 (93.3%).

### Ten most important improvements
The verdict lists 60 metrics as better; these ten are my selection, all better in at least 99% of the resamples.

| metric | reference -> candidate |
|---|---|
| blank_far.trees.chi2_dof | 4.139 -> 2.858 |
| blank_far.product.chi2_dof | 2.932 -> 2.345 |
| blank_far.product_level.chi2_dof | 3.305 -> 2.373 |
| blank_near.trees.chi2_dof | 1.606 -> 0.936 |
| blank_far.trees.chi2_tail | 82.8 -> 23.4 % |
| blank_far.product.chi2_tail | 70.3 -> 34.4 % |
| crab_new_forward.product.chi2_dof | 6.364 -> 5.099 |
| blank_far.product.bias_73-102 | 1.288 -> 0.304 % |
| blank_far.product_level.bias_26-100 | 0.917 -> 0.441 % |
| blank_near.product.bias_64-73 | -0.586 -> -0.482 % |

### The two runs (reference -> candidate)

| metric | blank_near (35 obs) | blank_far (64 obs) |
|---|---|---|
| trees.chi2_dof | 1.606 -> 0.936 | 4.139 -> 2.858 |
| product.chi2_dof | 1.204 -> 1.356 | 2.932 -> 2.345 |
| product.sigma_26-100 (%) | 0.710 -> 0.707 | 3.287 -> 3.240 |
| product.bias_64-73 (%) | -0.586 -> -0.482 | 0.393 -> 0.520 |
| product.shape_tilt (%) | 0.668 -> 0.810 | 1.201 -> 1.487 |
| product.shape_line (%) | 0.555 -> 0.608 | 0.982 -> 1.192 |
| product.lc_beyond_3 (%) | 1.426 -> 1.367 | 9.935 -> 9.820 |
| product.chi2_tail (%) | 8.57 -> 25.71 | 70.31 -> 34.38 |

| crab_new_forward (7 obs) | reference -> candidate |
|---|---|
| trees.chi2_dof | 4.837 -> 4.806 |
| trees.pair_chi2 | 89.4 -> 162.0 |
| product.chi2_dof | 6.364 -> 5.099 |
| product.pair_chi2 | 79.1 -> 121.7 |
| product.line_mean (%) | -2.415 -> -2.163 (info only, not compared) |

### Oddities
1. **`src/` changed while the scorecard was running.** `src/neubach/models/structured.py` and `tests/test_structured.py` were modified at 20:27:58, about 70 s after the scorecard started at 20:26:48. I did not make this edit.
   - The change makes `monitors()` accept an "a/b" ratio monitor and adds the test `test_a_ratio_monitor_ignores_a_common_loss_of_rate`.
   - The candidate scorecard therefore records code hash `34f10636a933846ee0bbdbcb`, not the registered `64459d546fe0caf6a747e102` that the reference also carries. The card says "No change of the recipe or of src/".
   - The unit-test count is 154 passed for the candidate against 153 for the reference.
   - The gate did not raise this. No file under `src/neubach/eval` or `src/neubach/products` names `structured`, and the predictions are read from parquet, so the scored numbers probably do not depend on the edit. I did not verify that further and did not rerun.
2. **Git provenance differs:** the candidate records commit `9fe90a6` with 3 uncommitted files, the reference `6d5a3b7` with 2.
3. **Observation counts match the reference in every suite:** 99 / 35 / 64 blank sky and 7 Crab, with the same metric keys. The duration (302 s) is close to the reference's 307 s.
4. **The gate exited with code 1**, which is its code for "reject", not an error. It appended the 0020 line to `docs/experiments/LEDGER.md`.
5. **The standards count says nothing about usability here**, since 15 of 16 are "missing" by construction of the forward configs.
