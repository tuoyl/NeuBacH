## Experiment 0012 (csi-monitors): REJECT

**Verdict: reject.** The single reason in `verdict.json`:

- `control moved: blank_near.product.sigma_26-100 by 0.485, allowed 0.15`

The control moved in the direction of improvement (1.195% -> 0.709%, better in 99.7% of resamples). The gate treats a control as two-sided, so it counts as moved. All three targets were met, the gate's `worse` list is empty, `errors` is empty, and tests passed (148).

### Pre-checks
- **Registration:** OK. The card's SHA-256 starts `107d2052afb01b00e9d8f5c2`, which matches the 0012 line in `harness/register.jsonl` (registered 2026-12-03T08:31:27, before the scorecard at 08:55).
- **Configuration:** the suites are not those of `harness/baseline.json` (`blank`, `blank_new`, `crab_tested`, `crab_after`); they are the forward suites. The card names `D:/NeuBacH/runs/0011-elevation-edge` as the gate baseline. Against the 0011 config, only the name, the model root (`m2_f22e` -> `m2_f22w`) and the prediction and Crab wide-band paths differ; tables, `seconds` and `starts` are identical.
- **Model root:** `D:/NeuBacH/m2_f22w`, not the baseline's (`y17_25r_e`) and not 0011's.

### Targets
| metric | baseline -> candidate | change | asked | share better | met |
|---|---|---|---|---|---|
| `blank_far.trees.chi2_dof` | 5.636 -> 3.909 | 1.727 | 1.0 | 100% | yes |
| `blank_near.trees.chi2_dof` | 1.930 -> 1.357 | 0.572 | 0.15 | 100% | yes |
| `blank_far.product.chi2_dof` | 4.844 -> 3.458 | 1.386 | 0.6 | 100% | yes |

### Controls
| metric | baseline -> candidate | moved | allowed | ok |
|---|---|---|---|---|
| `blank_near.product.sigma_26-100` | 1.195% -> 0.709% (improved) | 0.485 | 0.15 | **no** |
| `blank_forward.product.time_ratio` | 1.975 -> 1.973 | 0.0021 | 0.03 | yes |

### Metrics worse in at least 95% of resamples
None of these reached the gate's `worse` list; this is every metric with `share_worse` >= 0.95.

| metric | baseline -> candidate | share worse |
|---|---|---|
| `blank_forward.trees.sigma_27-35` | 2.540 -> 3.401 % | 100% |
| `blank_far.trees.sigma_27-35` | 2.827 -> 3.933 % | 99.7% |
| `blank_forward.trees.bias_73-102` | -0.216 -> -1.056 % | 99.3% |
| `blank_far.trees.bias_73-102` | -0.332 -> -1.347 % | 99.3% |
| `blank_near.trees.bias_73-102` | 0.024 -> -0.447 % | 96.0% |
| `blank_forward.product.bias_73-102` | -0.270 -> -0.671 % | 99.7% |
| `blank_far.product.bias_73-102` | -0.514 -> -0.945 % | 99.7% |
| `blank_forward.product_level.bias_73-102` | -0.346 -> -0.786 % | 100% |
| `blank_near.product_level.bias_73-102` | -0.046 -> -0.563 % | 100% |
| `blank_far.product_level.bias_73-102` | -0.494 -> -0.896 % | 100% |
| `blank_forward.product.bias_50-64` | 0.017 -> 0.321 % | 95.0% |
| `blank_near.product.lc_z_after` | 0.664 -> 0.502 (further from 1) | 99.3% |
| `blank_near.product_level.lc_z_after` | 0.745 -> 0.583 | 99.0% |
| `crab_new_forward.product.flux_scatter` | 0.650 -> 0.772 % | 96.0% |
| `time_ratio`, blank_forward product and product_level | 1.975 -> 1.973 | 100% |
| `time_ratio`, blank_near product and product_level | 2.006 -> 2.004 | 100% |
| `time_ratio`, blank_far product and product_level | 1.962 -> 1.960 | 100% |
| `crab_forward.product.time_ratio` | 2.124 -> 2.124 (6e-5 lower) | 100% |

Two patterns stand out: the 73-102 keV bias goes negative in every blank suite and usage, and the raw-stage 27-35 keV scatter rises by about 0.9-1.1 points.

### Ten most important improvements (158 metrics in the `better` list)
| metric | baseline -> candidate | share better |
|---|---|---|
| `blank_forward.product.chi2_dof` | 3.947 -> 2.804 | 100% |
| `blank_near.product.chi2_dof` | 1.918 -> 1.325 | 100% |
| `blank_forward.trees.chi2_dof` | 4.540 -> 3.154 | 100% |
| `blank_forward.product.bias_26-100` | -0.990 -> -0.462 % | 100% |
| `blank_forward.product.sigma_26-100` | 1.880 -> 1.516 % | 100% |
| `blank_forward.product.bias_64-73` | -3.317 -> -2.274 % | 100% |
| `blank_forward.product.shape_line` | 1.625 -> 0.999 % | 100% |
| `blank_forward.trees.bias_102-154` | 1.851 -> 0.322 % | 100% |
| `blank_forward.product.lc_beyond_3` | 13.0 -> 4.57 % | 100% |
| `crab_new_forward.product.chi2_dof` | 10.67 -> 8.765 | 100% |

The Crab check named in the card, `crab_new_forward.trees.chi2_dof`, fell from 10.73 to 8.913 (better in 100% of resamples). Also in the `better` list: `crab_forward.product.chi2_dof` 9.656 -> 7.620, and `pair_chi2` 567.3 -> 320.9 (crab_forward) and 207.0 -> 116.9 (crab_new_forward).

### Standards
The candidate meets 1 of 16, the same as the baseline run 0011 (1 of 16). In both, only `tests.failed` is met; the other 15 are reported "missing" because they are keyed on `blank.*`, `crab_tested.*` and `crab_after.*`, which a forward configuration does not contain.

### Oddities
- **Runtime:** normal. 301 metrics in 755 s, against 757 s for 0011; wall time 08:55 to 09:08. No errors or tracebacks.
- **Observation counts:** identical to 0011 in every suite (196/199/199, 58/61/61, 138/138/138, Crab 3 and 9).
- **Usable time:** slightly lower in the blank product suites (blank_forward 1190 -> 1188 ks, blank_far 831 -> 830 ks), which is the small `time_ratio` drop above.
- **Gate exit code:** `gate judge` exited 1, which goes with the reject, not a failure. `page.py` exited 0.
- **Ledger:** the 0012 line was appended to `docs/experiments/LEDGER.md` by the gate, so that file is now modified and uncommitted.

### Files
- `D:/NeuBacH/runs/0012-csi-monitors/scorecard.json`
- `D:/NeuBacH/runs/0012-csi-monitors/verdict.json`
- `D:/NeuBacH/runs/0012-csi-monitors/scorecard.png`
- `D:/NeuBacH/runs/0012-csi-monitors.log`
- `docs/experiments/LEDGER.md`
