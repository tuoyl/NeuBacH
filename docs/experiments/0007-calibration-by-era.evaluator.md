# Evaluation of experiment 0007-calibration-by-era

**Verdict: REJECT** (`D:/NeuBacH/runs/0007-calibration-by-era/verdict.json`, written 2026-12-02T13:23:18, `errors` empty).

All steps ran without a command failure. `gate judge` exited with code 1, which is its reject code.

## Checks before the run

- **Registration: passed.** SHA-256 of `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0007-calibration-by-era.json` starts `d60fd18c2a7b44c7290a3c85`. Line 7 of `harness/register.jsonl` carries id `0007` and that hash, registered 2026-12-02T12:44:23, code hash `de08d1597091f64ee5a218c5`.
- **Configuration: passed.**
  - Model root is `D:/NeuBacH/y17_25r_e`; the baseline's is `D:/NeuBacH/y123r_lc2`.
  - Tables differ per suite from `harness/baseline.json` (`y17_25r`, `reduced3`, `crab_r5` instead of `y123r`, `reduced2`, `crab_r`), with `starts` on every suite and a fourth suite `blank_new`.
  - The card's `change` field says the config is "that of 0006 with the new model root", and the mechanism names the trees and predictions of 0005. A diff against the 0006 config shows only `name` and `model_root` differ.
- The run directory did not exist before the run.

## Reasons (both, verbatim)

1. "5 guarded metrics are worse: blank.product_level.bias_50-64, blank.product_level.sigma_50-64, blank.product_level.sigma_73-102, crab_tested.product.chi2_dof, crab_tested.product.lc_beyond_3"
2. "control moved: crab_tested.product.chi2_dof by 0.176, allowed 0.08"

## Targets (all three met)

| Metric | Asked | Change | Share of resamples better | Met |
|---|---|---|---|---|
| `crab_after.trees.chi2_dof` | 8.0 | +15.07 (17.51 -> 2.443) | 1.00 | yes |
| `crab_after.product.chi2_dof` | 0.8 | +1.048 (3.177 -> 2.13) | 1.00 | yes |
| `blank.product.sigma_27-35` | 0.05 | +0.1309 (0.9786 -> 0.8477 %) | 1.00 | yes |

## Controls (four held, one moved)

| Metric | Allowed | Moved | OK |
|---|---|---|---|
| `blank.product.time_ratio` | 0.02 | 0.0018 | yes |
| `blank.product.chi2_dof` | 0.05 | 0.0184 | yes |
| `blank.product.inject_10.error` | 0.08 | 0.0059 | yes |
| `blank.product.bias_26-100` | 0.07 | 0.0141 | yes |
| `crab_tested.product.chi2_dof` | 0.08 | 0.1761 | **no** |

## Guarded metrics that got worse (5)

| Metric | Baseline | Candidate | Share of resamples worse |
|---|---|---|---|
| `blank.product_level.bias_50-64` | -0.0648 % | -0.1473 % | 0.99 |
| `blank.product_level.sigma_50-64` | 0.5800 % | 0.6456 % | 1.00 |
| `blank.product_level.sigma_73-102` | 0.5401 % | 0.5916 % | 1.00 |
| `crab_tested.product.chi2_dof` | 1.111 | 1.287 | 1.00 |
| `crab_tested.product.lc_beyond_3` | 0.02691 % | 0.08073 % | 1.00 |

## Metrics that got better (30)

| Metric | Baseline | Candidate | Share of resamples better |
|---|---|---|---|
| `blank.trees.sigma_26-100` | 1.037 % | 1.004 % | 0.980 |
| `blank.trees.sigma_27-35` | 1.421 % | 1.309 % | 1.000 |
| `blank.trees.sigma_35-50` | 1.080 % | 1.017 % | 1.000 |
| `blank.trees.sigma_64-73` | 1.411 % | 1.318 % | 0.987 |
| `blank.trees.sigma_102-154` | 1.347 % | 1.290 % | 1.000 |
| `blank.trees.sigma_154-258` | 1.841 % | 1.779 % | 0.983 |
| `blank.trees.shape_line` | 1.304 % | 1.144 % | 1.000 |
| `blank.trees.shape_tilt` | 0.8291 % | 0.7652 % | 1.000 |
| `blank.product.sigma_26-100` | 0.7153 % | 0.6810 % | 0.993 |
| `blank.product.sigma_27-35` | 0.9786 % | 0.8477 % | 1.000 |
| `blank.product.sigma_35-50` | 0.7927 % | 0.7458 % | 1.000 |
| `blank.product.shape_line` | 0.8954 % | 0.8008 % | 1.000 |
| `blank.product.lc_sigma_good` | 0.8873 % | 0.8512 % | 0.997 |
| `blank.product.lc_sigma_added` | 1.036 % | 0.9191 % | 1.000 |
| `blank.product.lc_sigma_after` | 1.109 % | 1.009 % | 1.000 |
| `blank.product.lc_beyond_3` | 0.8894 % | 0.6717 % | 0.980 |
| `blank.product_level.sigma_27-35` | 0.6975 % | 0.5825 % | 1.000 |
| `blank.product_level.shape_line` | 0.8010 % | 0.7202 % | 0.993 |
| `blank.product_level.shape_tilt` | 0.6151 % | 0.5655 % | 0.980 |
| `blank.product_level.lc_sigma_added` | 0.8701 % | 0.7708 % | 0.997 |
| `blank.product_level.lc_sigma_after` | 0.9622 % | 0.8822 % | 0.980 |
| `crab_tested.trees.pair_chi2` | 143.3 | 117.7 | 0.980 |
| `crab_tested.trees.line_scatter` | 1.729 % | 1.375 % | 0.997 |
| `crab_after.trees.chi2_dof` | 17.51 | 2.443 | 1.000 |
| `crab_after.trees.chi2_worst` | 83.58 | 5.41 | 1.000 |
| `crab_after.trees.pair_chi2` | 2423 | 147.7 | 1.000 |
| `crab_after.trees.lc_beyond_3` | 0.3824 % | 0 % | 1.000 |
| `crab_after.product.chi2_dof` | 3.177 | 2.13 | 1.000 |
| `crab_after.product.chi2_worst` | 9.283 | 5.529 | 1.000 |
| `crab_after.product.pair_chi2` | 319.6 | 160.3 | 0.983 |

## Standards

The candidate meets **12 of 16**. The baseline also meets 12 of 16, but that count is not in the 0007 `verdict.json`: it comes from the baseline's own `verdict.json` and agrees with applying the same limits to the baseline scorecard. (0006 met 11 of 16.)

Two standards differ between candidate and baseline:

- `blank.product.sigma_26-100` (limit <= 0.7): the candidate meets it at 0.681; the baseline does not at 0.7153.
- `crab_tested.product.chi2_dof` (limit <= 1.2): the candidate does not meet it at 1.287; the baseline does at 1.111.

Three standards are missed by both:

- `crab_tested.product.lc_chi2_bin`: 0.8207 against a range of 0.85–1.15 (baseline 0.799).
- `crab_after.product.chi2_dof`: 2.13 against a limit of 1.5 (baseline 3.177).
- `crab_after.product.index_scatter`: 0.00516 against a limit of 0.004 (baseline 0.007148).

## Additional facts asked for

### 1. The ten metrics in the worse list of 0006

All five metrics in the worse list of 0007 were already in the worse list of 0006; 0007 adds none. None of the ten is in the better list of 0007.

| Metric | Baseline | 0006 | 0007 | In worse list of 0007 | 0007 share worse |
|---|---|---|---|---|---|
| `blank.product.inject_0.error` (mCrab) | 1.512 | 1.624 | 1.506 | no | 0.00 |
| `blank.product.inject_10.error` (mCrab) | 1.518 | 1.631 | 1.512 | no | 0.00 |
| `blank.product.inject_100.error` (mCrab) | 1.576 | 1.696 | 1.565 | no | 0.00 |
| `blank.product_level.bias_26-100` (%) | -0.0610 | -0.1244 | -0.0756 | no | 0.847 |
| `blank.product_level.bias_50-64` (%) | -0.0648 | -0.1933 | -0.1473 | **yes** | 0.99 |
| `blank.product_level.sigma_50-64` (%) | 0.5800 | 0.6399 | 0.6456 | **yes** | 1.00 |
| `blank.product_level.sigma_73-102` (%) | 0.5401 | 0.6060 | 0.5916 | **yes** | 1.00 |
| `crab_tested.trees.lc_chi2_bin` | 0.7673 | 0.7351 | 0.7457 | no | 0.953 |
| `crab_tested.product.chi2_dof` | 1.111 | 1.273 | 1.287 | **yes** | 1.00 |
| `crab_tested.product.lc_beyond_3` (%) | 0.02691 | 0.08073 | 0.08073 | **yes** | 1.00 |

In 0006 the share worse was 1.00 for all of these except `crab_tested.product.chi2_dof` (0.99).

### 2. `blank_new` metrics from the two `scorecard.json` files (value ± se)

The gate does not judge this suite. Both runs use the same observations: n = 403 for `product`, 396 for `trees`.

| Metric | 0006 | 0007 |
|---|---|---|
| `blank_new.product.sigma_26-100` (%) | 0.9075 ± 0.080 | 0.9200 ± 0.081 |
| `blank_new.product.bias_26-100` (%) | -0.0496 ± 0.044 | -0.0788 ± 0.044 |
| `blank_new.product.chi2_dof` | 1.093 ± 0.043 | 1.052 ± 0.042 |
| `blank_new.product.chi2_tail` (%) | 7.692 ± 1.29 | 6.452 ± 1.21 |
| `blank_new.product.lc_z_good` | 1.182 ± 0.074 | 1.158 ± 0.074 |
| `blank_new.product.lc_z_added` | 1.122 ± 0.047 | 1.113 ± 0.048 |
| `blank_new.product.lc_z_after` | 1.013 ± 0.040 | 1.007 ± 0.040 |
| `blank_new.trees.chi2_dof` | 1.085 ± 0.050 | 1.106 ± 0.052 |

### 3. `calibration` key in the check files

No observation in any suite lacks the `calibration` key. The `product` counts are below; the `trees` and `product_level` directories give the same split over their own files (`blank/trees` 289, `blank_new/trees` 396).

| Suite | Check files | `2017-2020` | `2020-2025` |
|---|---|---|---|
| `blank` | 297 | 297 | 0 |
| `blank_new` | 403 | 0 | 403 |
| `crab_tested` | 18 | 14 | 4 |
| `crab_after` | 9 | 0 | 9 |

The card's mechanism text says 13 of the 18 `crab_tested` observations start in the first era; the files say 14.

### 4. Model files

- **`y17_25r_e/models_live` against `y17_25r_c/models_live`:** `diff -rq` reports one difference only, `eras.json`, which exists only in `y17_25r_e`. Every other file is byte-identical.
- **Tree files against `y17_25r/models_live`:** all 41 files (`s_00.txt` to `s_38.txt`, `blind_lo.txt`, `blind_hi.txt`) are byte-identical.
- **Era directories (`eras/2017-2020/models_live` and `eras/2020-2025/models_live`):**
  - Identical to `y17_25r_c`: `aperture.json`, `exposure_loss.json`, `reference.json`, `calibration_sample.json`.
  - Different from `y17_25r_c`: `error_model.npz`, `error_model_tied.npz`, `error_model_occult.npz`, `error_model_occult_tied.npz`, `occult.json`, `tie.json`.
  - The fitted files are dated 12:49–12:59, after the registration at 12:44:23.
  - `D:/NeuBacH/y17_25r_e/logs/calibration_sample_*.log` report 289 of 685 observations in the first era and 396 of 685 in the second.

### 5. Observation counts and list hashes

Every count and hash agrees with the baseline, and with 0006. The gate raised no observation-list reason.

| Suite and use | 0007 | Baseline | Hash | Agrees |
|---|---|---|---|---|
| `blank.trees` | 289 | 289 | `479af7ac86d40df8` | yes |
| `blank.product` | 297 | 297 | `0115c2829ddc8bc3` | yes |
| `blank.product_level` | 297 | 297 | `0115c2829ddc8bc3` | yes |
| `crab_tested.trees` and `.product` | 18 | 18 | `d631345535c3dd5c` | yes |
| `crab_after.trees` and `.product` | 9 | 9 | `d29d4d7fb1dcd454` | yes |
| `blank_new.trees` | 396 | not in baseline | `31297405c6764e2f` | same as 0006 |
| `blank_new.product` and `.product_level` | 403 | not in baseline | `df061e760e23c39b` | same as 0006 |

All 138 baseline metric keys are present in 0007. The 86 extra keys are all `blank_new.*`, giving 224 metrics in total.

## Anything odd

- **No errors, warnings or memory problems.** The log has no traceback and ends `224 metrics in 1334 s`, `exit 0`.
- **Timing is normal.** The scorecard ran 13:00:51 to 13:23:09 (1334 s); 0006 took 1327 s. The baseline's 628 s is for three suites without `blank_new`.
- **Code hash changed after registration, as announced.** The scorecard records commit `5b7c395`, 0 uncommitted files, code hash `c6acb6bebf435587abf1b82f`. The registered hash `de08d1597091f64ee5a218c5` is the code hash of the 0006 scorecard. The gate raised no reason about it.
- **One more unit test.** 139 passed in 106 s (`tests.failed` = 0); 0006 had 138 and the baseline 117.
- **Two tree-only numbers moved slightly against 0006** although the tree files are byte-identical: `blank_new.trees.chi2_dof` 1.085 -> 1.106, and the log's `crab_tested.trees` chi2/dof 1.49 -> 1.48. I only observed this and did not look into it.
- **`crab_tested.product.lc_beyond_3` is exactly the 0006 value** (0.08073 %).
- **Files written during the run:**
  - the run directory itself;
  - `D:/NeuBacH/runs/0007-calibration-by-era.log`, which I created by redirecting the scorecard's output, following the `.log` files beside the earlier runs;
  - one appended line in `docs/experiments/LEDGER.md` from `gate judge --ledger` (the only modified file in the repository, uncommitted);
  - two scratch scripts in the session scratchpad.
  - Nothing changed in the model roots, in `crab_r5`, `crab_frozen` or the baseline's roots, or in other run directories. `D:/NeuBacH/sealed` was not touched; no `--sealed`, no `--quick`.
- **Cosmetic:** `ls` shows the mtime of `scorecard.png` as "Dec 2 2026" without a time, unlike its neighbours. The file is 369 kB and `page.py` exited 0.

## Files

- `D:/NeuBacH/runs/0007-calibration-by-era/scorecard.json`
- `D:/NeuBacH/runs/0007-calibration-by-era/verdict.json`
- `D:/NeuBacH/runs/0007-calibration-by-era/scorecard.png`
- `D:/NeuBacH/runs/0007-calibration-by-era/boot.npz`
- `D:/NeuBacH/runs/0007-calibration-by-era.log`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (one line appended)
