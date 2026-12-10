# Evaluation of experiment 0006-product-sample

## Verdict: REJECT

Source: `D:\NeuBacH\runs\0006-product-sample\verdict.json`, written 2026-12-02T12:37:44, against baseline `D:\NeuBacH\runs\0002-lightcurve-error-cut`. `gate judge` exited 1 as expected for a reject; `errors` is empty.

Reasons, all of them:
1. `10 guarded metrics are worse: blank.product.inject_0.error, blank.product.inject_10.error, blank.product.inject_100.error, blank.product_level.bias_26-100, blank.product_level.bias_50-64 ...`
2. `control moved: blank.product.inject_10.error by 0.113, allowed 0.08`

All three targets were met and unit tests passed; the reject rests on the worse guarded metrics and the one control.

## Steps 1 to 4

- **Registration: ok.** Card SHA-256 starts `9e010af4e4c894c1586f8f7b`, which is line 6 of `harness/register.jsonl` (id 0006, registered 2026-12-02T11:41:30).
- **Configuration: ok.**
  - Model root is `D:/NeuBacH/y17_25r_c`; the baseline's is `D:/NeuBacH/y123r_lc2`.
  - Tables differ from `harness/baseline.json` in every suite (`y17_25r`, `crab_r5`, `reduced3` against `y123r`, `crab_r`, `reduced2`); the card's "change" field names these sources.
  - The config differs from the 0005 config only in `name` and `model_root`.
- **Scorecard: ran clean.** Full run, no `--quick`, no `--sealed`, exit 0, no warnings or tracebacks in the log. 224 metrics in 1327 s (12:15:11 to 12:37:21). The run directory did not exist beforehand.
- **Gate and page: ran.** The ledger line for 0006 was appended to `docs/experiments/LEDGER.md`; the figure is `D:\NeuBacH\runs\0006-product-sample\scorecard.png`.

## Targets (all met)

| Metric | Asked | Change | Share better | Met |
|---|---|---|---|---|
| `crab_after.trees.chi2_dof` | 8.0 | 15.02 (17.512 -> 2.490) | 1.000 | yes |
| `crab_after.product.chi2_dof` | 0.8 | 0.910 (3.177 -> 2.267) | 0.983 | yes |
| `blank.product.sigma_27-35` | 0.05 | 0.0915 (0.9786 -> 0.8871 %) | 1.000 | yes |

## Controls

| Metric | Allowed | Moved | Ok |
|---|---|---|---|
| `blank.product.time_ratio` | 0.02 | 0.0018 | yes |
| `blank.product.chi2_dof` | 0.05 | 0.0029 | yes |
| `blank.product.inject_10.error` | 0.08 | 0.1134 | **no** |
| `blank.product.bias_26-100` | 0.07 | 0.0298 | yes |

## Guarded metrics worse (10)

| Metric | Baseline | 0006 | Share worse |
|---|---|---|---|
| `blank.product.inject_0.error` | 1.5116 | 1.6243 mCrab | 1.000 |
| `blank.product.inject_10.error` | 1.5180 | 1.6313 mCrab | 1.000 |
| `blank.product.inject_100.error` | 1.5760 | 1.6960 mCrab | 1.000 |
| `blank.product_level.bias_26-100` | -0.0610 | -0.1244 % | 1.000 |
| `blank.product_level.bias_50-64` | -0.0648 | -0.1933 % | 1.000 |
| `blank.product_level.sigma_50-64` | 0.5800 | 0.6399 % | 1.000 |
| `blank.product_level.sigma_73-102` | 0.5401 | 0.6060 % | 1.000 |
| `crab_tested.trees.lc_chi2_bin` | 0.7673 | 0.7351 | 1.000 |
| `crab_tested.product.chi2_dof` | 1.1107 | 1.2732 | 0.990 |
| `crab_tested.product.lc_beyond_3` | 0.0269 | 0.0807 % | 1.000 |

## Guarded metrics better (24)

| Metric | Baseline | 0006 | Share better |
|---|---|---|---|
| `blank.trees.sigma_26-100` | 1.0371 | 1.0044 % | 0.980 |
| `blank.trees.sigma_27-35` | 1.4214 | 1.3091 % | 1.000 |
| `blank.trees.sigma_35-50` | 1.0801 | 1.0171 % | 1.000 |
| `blank.trees.sigma_64-73` | 1.4107 | 1.3182 % | 0.987 |
| `blank.trees.sigma_102-154` | 1.3469 | 1.2899 % | 1.000 |
| `blank.trees.sigma_154-258` | 1.8415 | 1.7795 % | 0.983 |
| `blank.trees.shape_line` | 1.3042 | 1.1437 % | 1.000 |
| `blank.trees.shape_tilt` | 0.8291 | 0.7652 % | 1.000 |
| `blank.product.sigma_27-35` | 0.9786 | 0.8871 % | 1.000 |
| `blank.product.shape_line` | 0.8954 | 0.8021 % | 1.000 |
| `blank.product.lc_sigma_added` | 1.0359 | 0.9270 % | 1.000 |
| `blank.product.lc_sigma_after` | 1.1091 | 1.0131 % | 1.000 |
| `blank.product_level.sigma_27-35` | 0.6975 | 0.6200 % | 0.997 |
| `blank.product_level.shape_line` | 0.8010 | 0.7161 % | 0.993 |
| `blank.product_level.lc_sigma_added` | 0.8701 | 0.7750 % | 0.997 |
| `crab_tested.trees.pair_chi2` | 143.34 | 117.68 | 0.980 |
| `crab_tested.trees.line_scatter` | 1.7289 | 1.3739 % | 0.997 |
| `crab_after.trees.chi2_dof` | 17.512 | 2.4898 | 1.000 |
| `crab_after.trees.chi2_worst` | 83.578 | 5.7373 | 1.000 |
| `crab_after.trees.pair_chi2` | 2423.3 | 147.68 | 1.000 |
| `crab_after.trees.lc_beyond_3` | 0.3824 | 0 % | 1.000 |
| `crab_after.product.chi2_dof` | 3.1774 | 2.2672 | 0.983 |
| `crab_after.product.chi2_worst` | 9.2833 | 5.7543 | 1.000 |
| `crab_after.product.pair_chi2` | 319.63 | 159.63 | 0.980 |

## Standards

The candidate meets **11 of 16**; the baseline meets **12 of 16**. The baseline count comes from the `absolute` list of the baseline run's own `verdict.json`, and applying the limits to the baseline values inside the 0006 `verdict.json` gives the same 12. 0005 met 12 of 16.

Standards that differ between baseline and 0006:

| Standard | Limit | Baseline | 0006 |
|---|---|---|---|
| `blank.product.sigma_26-100` | <= 0.7 | 0.7153, not met | 0.6996, met |
| `crab_tested.product.chi2_dof` | <= 1.2 | 1.1107, met | 1.2732, not met (0005: 1.1579, met) |
| `crab_tested.product.index_scatter` | <= 0.004 | 0.00328, met | 0.004075, not met (0005: 0.004031, not met) |

`crab_tested.product.index_scatter` is not in the worse list (share worse 0.933).

Not met by both baseline and 0006:
- `crab_tested.product.lc_chi2_bin`: 0.7990 and 0.7968, limit [0.85, 1.15]
- `crab_after.product.chi2_dof`: 3.177 and 2.267, limit <= 1.5
- `crab_after.product.index_scatter`: 0.00715 and 0.00543, limit <= 0.004

The other 10 standards are met by both.

## Extra fact 1: the 18 worse metrics of 0005

Eight of the 18 are still in the worse list of 0006; ten are not.

| Metric | Baseline | 0005 | 0006 | Worse in 0006 | Share worse in 0006 |
|---|---|---|---|---|---|
| `blank.product.bias_26-100` | -0.0681 | -0.1645 | -0.0979 % | no | 0.953 |
| `blank.product.bias_35-50` | -0.0653 | -0.1500 | -0.0539 % | no | 0.290 |
| `blank.product.bias_64-73` | -0.1162 | -0.2463 | -0.1456 % | no | 0.880 |
| `blank.product.chi2_dof` | 0.9529 | 0.8956 | 0.9501 | no | 0.543 |
| `blank.product.inject_0.error` | 1.5116 | 1.7602 | 1.6243 mCrab | **yes** | 1.000 |
| `blank.product.inject_10.error` | 1.5180 | 1.7646 | 1.6313 mCrab | **yes** | 1.000 |
| `blank.product.inject_100.error` | 1.5760 | 1.8242 | 1.6960 mCrab | **yes** | 1.000 |
| `blank.product_level.bias_26-100` | -0.0610 | -0.1938 | -0.1244 % | **yes** | 1.000 |
| `blank.product_level.bias_27-35` | -0.0355 | -0.1748 | -0.1057 % | no | 0.950 |
| `blank.product_level.bias_35-50` | -0.0587 | -0.1765 | -0.0776 % | no | 0.820 |
| `blank.product_level.bias_50-64` | -0.0648 | -0.2404 | -0.1933 % | **yes** | 1.000 |
| `blank.product_level.sigma_50-64` | 0.5800 | 0.6223 | 0.6399 % | **yes** | 1.000 |
| `blank.product_level.bias_64-73` | -0.1156 | -0.2536 | -0.1511 % | no | 0.920 |
| `blank.product_level.sigma_73-102` | 0.5401 | 0.5980 | 0.6060 % | **yes** | 1.000 |
| `blank.product_level.chi2_dof` | 0.9443 | 0.8817 | 0.9262 | no | 0.910 |
| `crab_tested.trees.lc_chi2_bin` | 0.7673 | 0.6559 | 0.7351 | **yes** | 1.000 |
| `crab_tested.product.lc_chi2_bin` | 0.7990 | 0.7430 | 0.7968 | no | 0.537 |
| `crab_tested.product.lc_beyond_3` | 0.0269 | 0.0807 | 0.0807 % | **yes** | 1.000 |

- **Worse in 0006 but not in 0005:** `crab_tested.product.chi2_dof` (1.1107 baseline, 1.1579 in 0005, 1.2732 in 0006).
- **Moved further from baseline than in 0005:** the two `product_level` sigmas (`sigma_50-64` 0.6223 -> 0.6399, `sigma_73-102` 0.5980 -> 0.6060).
- **Better list:** five metrics of 0005's better list are not in 0006's: `blank.product.sigma_26-100`, `blank.product.sigma_35-50`, `blank.product.chi2_tail`, `blank.product_level.sigma_64-73`, `blank.product_level.lc_sigma_after`. One is new in 0006's: `crab_after.product.pair_chi2`.

## Extra fact 2: `blank_new.product.*` (from `scorecard.json`, not judged)

| Metric | 0005 | 0006 |
|---|---|---|
| `sigma_26-100` | 0.8968 % | 0.9075 % |
| `bias_26-100` | -0.1024 % | -0.0496 % |
| `chi2_dof` | 1.0189 | 1.0931 |
| `chi2_tail` | 6.452 | 7.692 |
| `lc_z_good` | 1.0823 | 1.1820 |
| `lc_z_added` | 1.0695 | 1.1220 |
| `lc_z_after` | 1.0164 | 1.0134 |
| `flagged` | 33.0025 | 33.0025 (identical) |

## Extra fact 3: `models_live` of `y17_25r_c` against `y17_25r` (`cmp`)

- **Byte-identical:** `s_00.txt` to `s_38.txt` (all 39), `blind_lo.txt`, `blind_hi.txt`, `features.json`, `reference.json`, `exposure_loss.json`.
- **Differ:** `aperture.json`, `error_model.npz`, `error_model_occult.npz`, `error_model_occult_tied.npz`, `error_model_tied.npz`, `occult.json`, `tie.json`.
- **Only in `y17_25r_c`:** `calibration_sample.json`. It lists 9 left-out observations of 700: P0501293093, P0601293107, P0601293117 to P0601293122, P0701293021.
- No file is only in `y17_25r`.

## Extra fact 4: observation counts

| Suite and case | 0006 | 0005 | Baseline |
|---|---|---|---|
| `blank.trees` | 289 | 289 | 289 |
| `blank.product` | 297 | 297 | 297 |
| `blank.product_level` | 297 | 297 | 297 |
| `blank_new.trees` | 396 | 396 | absent |
| `blank_new.product` | 403 | 403 | absent |
| `blank_new.product_level` | 403 | 403 | absent |
| `crab_tested.trees` / `.product` | 18 / 18 | 18 / 18 | 18 / 18 |
| `crab_after.trees` / `.product` | 9 / 9 | 9 / 9 | 9 / 9 |
| unit tests | 138 passed, 0 failed | 137 passed | 117 passed |

The observation-list hashes in `scorecard.json` are equal between 0006 and the baseline for all 138 shared metrics, and between 0006 and 0005 for all 224. All verdict metrics are `paired: true`.

## Odd things seen

1. **`crab_after.trees.chi2_dof` did not stay at 2.30.** The card states it "stays at 2.30 exactly"; the scorecards give 2.2971 for 0005 and 2.4898 for 0006. The target is still met against the baseline.
2. **Several trees-only metrics differ between 0005 and 0006**, although the trees and predictions are byte-identical or shared:
   - `blank.trees.chi2_dof` 0.9428 -> 1.0055, `chi2_tail` 3.46 -> 5.19, `lc_z_good` 0.903 -> 0.970
   - `crab_tested.trees.chi2_dof` 1.361 -> 1.492, `lc_chi2_bin` 0.656 -> 0.735
   - `crab_after.trees.chi2_worst` 5.29 -> 5.74, `lc_chi2_bin` 0.701 -> 0.779
   - small shifts in the fitted index, flux and line metrics of the Crab trees
   - The level, shape, `lc_sigma_good`, `lc_beyond_3` and `flagged` metrics of `blank.trees` and `blank_new.trees` are exactly identical. In all, 63 of 224 metrics are identical between the two scorecards.
3. **Card predictions against the verdict.**
   - `blank.product.inject_10.error`: the card predicted within 0.08 mCrab of 1.52; it is 1.6313 (moved 0.113).
   - Named in advance as likely to stay worse, and in the worse list: `crab_tested.product.lc_beyond_3`, `blank.product_level.sigma_50-64`, `blank.product_level.sigma_73-102`.
   - In the worse list and not named: the three `inject_*.error`, `blank.product_level.bias_26-100`, `blank.product_level.bias_50-64`, `crab_tested.trees.lc_chi2_bin`, `crab_tested.product.chi2_dof`.
   - The gate makes no exemption for named metrics.
4. **Code hash.** The scorecard's code hash (`de08d1597091f64ee5a218c5`) equals the `code` field of the register line, so `src/` was unchanged between registration and the scorecard and the source changes of the card were already in place at registration. The copied files in `models_live` keep earlier dates; the recalibrated ones are dated 11:43 to 12:14, after registration.
5. **Timing.** `tie.json` of the candidate root was written at 12:14, about a minute before the scorecard started at 12:15:11. No Python process was running at start, and the SHA-256 of all 58 files of `D:/NeuBacH/y17_25r_c` was the same before and after the run.
6. **Files written during the work.** Only the run directory, `D:/NeuBacH/runs/0006-product-sample.log` (stdout of the scorecard, as for earlier runs) and the ledger line. Nothing under the model roots or input directories changed. `D:/NeuBacH/sealed` was not touched.
7. **Duration.** 1327 s against 1323 s for 0005; the baseline's own scorecard took 628 s (it has no `blank_new` suite). Not unusual for this configuration.
8. **Provenance.** `uncommitted_files` is 40 (0005: 40, baseline: 37), commit `4b87a0c`.

## Files

- `D:\NeuBacH\runs\0006-product-sample\scorecard.json`
- `D:\NeuBacH\runs\0006-product-sample\verdict.json`
- `D:\NeuBacH\runs\0006-product-sample\scorecard.png`
- `D:\NeuBacH\runs\0006-product-sample\boot.npz`
- `D:\NeuBacH\runs\0006-product-sample.log`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (0006 line appended by the gate)
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0006-product-sample.json`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0006-product-sample.config.json`
