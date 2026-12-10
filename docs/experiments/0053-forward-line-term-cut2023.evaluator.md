## 0053 evaluated: REJECT — target missed by 0.007 (better by 0.603, asked 0.61) and one-sided control `blank_near.trees.lc_beyond_3` worse by 0.413 (allowed 0.319); the Crab reading passes (+0.23 ± 0.18 %, threshold 0.6 %)

All numbers below are from `out/harness/0053/verdict.json` (copied right after the single judge run, identical hash to the run's copy), the two `scorecard.json` files and `out/harness/0053/occulted_line_both.json`.

### Pre-run checks (all passed)
- **Registration:** card SHA-256 `199ba662edc77fd9f0a393ea` with id 0053 is the last line of `harness/register.jsonl`, registered 2026-12-10T09:29:40 with code `640df44c1a75e5363c855d37`.
- **Configurations:** candidate and reference differ only in `name` and the four `predictions` paths. Model root (`E:/NeuBacH/m2_f23h`), tables, wide band, seconds and `starts` are identical, as the card states. The root differs from that of `harness/baseline.json` (`D:/NeuBacH/y17_25r_e`); the suites are the forward ones, as the card states.
- **Predictions written after registration:**
  - `E:/NeuBacH/m2_f23l/sums.parquet` 09:30:04
  - `forward/test_predictions.parquet` 09:30:18
  - `crab_new/predictions.parquet` 09:30:30
  - `line_state.parquet` 09:30:32
- **Run directory:** did not exist before. Scorecard ran 09:31:28 to 09:39:57, `created` 09:39:56, so the gate's order check holds.

### Verdict
- **Verdict:** `reject`, judged once at 09:40:11. `errors`: none.
- **Reasons:**
  1. `target not met: blank_far.product.bias_64-73 better by 0.603 (asked 0.61) in 100.0% of the resamples (asked 97.5%)`
  2. `control worse: blank_near.trees.lc_beyond_3 by 0.413, allowed 0.319`

### Target
| metric | baseline | candidate | change | asked | z | share_better | met |
|---|---|---|---|---|---|---|---|
| `blank_far.product.bias_64-73` | -1.1108 | +0.5077 | 0.6032 | 0.61 | 4.18 | 1.0 | no |

The paired se is 0.144. The candidate crossed zero, so the distance to the target went from 1.111 to 0.508.

### Controls
Five controls carry `"side": "worse"` (one-sided, new in the gate); the first three are two-sided.

| metric | side | baseline -> candidate | moved | worse_by | within | ok |
|---|---|---|---|---|---|---|
| `blank_far.product.bias_50-64` | two-sided | 0.26005 -> 0.25978 | 0.00027 | n/a | 0.106 | yes |
| `blank_far.product.bias_73-102` | two-sided | 0.47105 -> 0.47077 | 0.00028 | n/a | 0.094 | yes |
| `blank_far.product.outside` | two-sided | 0.0 -> 0.0 | 0.0 | n/a | 0.01 | yes |
| `blank_near.trees.lc_beyond_3` | worse | 0.9629 -> 1.3755 | 0.4127 | +0.4127 | 0.319 | **no** |
| `blank_near.product_level.batch_64-73` | worse | 0.3124 -> 0.3575 | 0.0450 | +0.0450 | 0.078 | yes |
| `blank_near.trees.bias_26-100` | worse | -0.0845 -> +0.0008 | 0.0854 | -0.0837 | 0.159 | yes |
| `crab_new_forward.trees.pair_chi2` | worse | 79.83 -> 68.79 | 11.03 | -11.03 | 16.0 | yes |
| `crab_new_forward.product.pair_chi2` | worse | 89.91 -> 85.35 | 4.556 | -4.556 | 14.0 | yes |

- `blank_near.trees.lc_beyond_3`: share_worse 1.0, se 0.428.
- `blank_near.product_level.batch_64-73`: share_worse 0.83.
- Both pair_chi2 rows: share_better 0.78.

### Rows the card reads from the verdict (not controls)
"Worse by the gate's reading" means `gate.is_worse` with `harness/rules.json`: worse_by above the slack (0.03 here) and share_worse at least 0.99.

| metric | baseline | candidate | worse_by | se | share_worse | share_better | worse by gate's reading |
|---|---|---|---|---|---|---|---|
| `blank_far.product.bias_26-100` | 0.3346 | 0.5759 | +0.2414 | 0.0164 | 1.0 | 0.0 | **yes** |
| `blank_far.trees.bias_26-100` | 0.4076 | 0.8100 | +0.4023 | 0.0132 | 1.0 | 0.0 | **yes** |
| `blank_far.product.sigma_26-100` | 0.5779 | 0.5438 | -0.0342 | 0.0146 | 0.007 | 0.993 | no |
| `blank_near.product.bias_64-73` | -0.6288 | -0.2700 | -0.3588 | 0.0476 | 0.0 | 1.0 | no |
| `blank_far.product.sigma_64-73` | 0.8513 | 0.4475 | -0.4038 | 0.0886 | 0.0 | 1.0 | no |
| `blank_far.product.chi2_dof` | 1.8740 | 1.4931 | -0.3810 | 0.0470 | 0.0 | 1.0 | no |
| `blank_far.trees.bias_64-73` | -1.9594 | +0.6360 | -1.3234 | 0.2050 | 0.0 | 1.0 | no |
| `blank_near.trees.bias_64-73` | -0.9466 | -0.3917 | -0.5549 | 0.0659 | 0.0 | 1.0 | no |
| `blank_near.product.sigma_64-73` | 0.5215 | 0.5878 | +0.0663 | 0.0411 | 0.937 | 0.063 | no (share below 0.99) |

Neither `bias_26-100` row is in the verdict's `worse` list, because the forward suites are not guarded.

**`batch_64-73` rows**

| metric | baseline -> candidate | worse_by | share_worse |
|---|---|---|---|
| `blank_far.product` | 0.5339 -> 0.2473 | -0.2866 | 0.007 |
| `blank_far.product_level` | 0.5949 -> 0.3147 | -0.2802 | 0.007 |
| `blank_far.trees` | 0.3795 -> 0.3725 | -0.0071 | 0.554 |
| `blank_forward.product` | 0.4877 -> 0.3323 | -0.1554 | 0.007 |
| `blank_forward.product_level` | 0.5087 -> 0.3217 | -0.1871 | 0.003 |
| `blank_forward.trees` | 0.4528 -> 0.4508 | -0.0020 | 0.57 |
| `blank_near.product` | 0.4043 -> 0.4510 | +0.0467 | 0.837 |
| `blank_near.product_level` | 0.3124 -> 0.3575 | +0.0450 | 0.83 |
| `blank_near.trees` | 0.6073 -> 0.5688 | -0.0385 | 0.02 |

**`crab_new_forward` rows**
- `trees.chi2_dof`: 5.518 -> 4.767 own value; `background_part` 4.767, `error_part` 0.0; worse_by -0.751, share_better 1.0.
- `product.chi2_dof`: 5.445 -> 5.243 own value; `background_part` 5.243, `error_part` -1.4e-6; worse_by -0.202, share_better 1.0.
- `line_mean` (info, no direction): trees -2.893 -> -1.247; product -1.554 -> -1.109.
- `index_scatter`: trees 0.00343 -> 0.00325 (share_better 0.655); product 0.00356 -> 0.00332 (share_better 1.0).
- `lc_beyond_3`: trees 0.5502 -> 0.5502; product 0.5063 -> 0.5063 (worse_by 0.0 on both).
- Other rows:
  - `chi2_worst`: trees 8.626 -> 6.471; product 8.103 -> 7.423.
  - `line_scatter`: trees 0.924 -> 0.741; product 0.530 -> 0.469.
  - `flux_scatter`: product 0.7214 -> 0.7160.
  - `lc_chi2_bin`: trees 1.4703 -> 1.4746 (share_worse 0.973); product 1.6657 -> 1.6674.
  - `raw.earth_step_pred`: 1.7832 -> 1.7901 (share_worse 0.98, below slack).
  - `time_ratio`: unchanged at 2.0097.

### Lists of the verdict
**`worse` (guarded): 0.** No forward suite matches the guards (`blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*`, `tests.failed`).

Applying the same `is_worse` rule to every row, guarded or not, gives 21 rows. This is my application of the gate's function to the verdict's rows, not a list in `verdict.json`. Share_worse is 1.0 unless noted.

| metric | trees | product | product_level |
|---|---|---|---|
| `blank_forward.bias_26-100` | 0.2153 -> 0.4932 | 0.1645 -> 0.3271 | 0.1706 -> 0.3333 |
| `blank_far.bias_26-100` | 0.4076 -> 0.8100 | 0.3346 -> 0.5759 | 0.2826 -> 0.5238 |
| `blank_forward.lc_beyond_3` | 1.198 -> 2.545 | 0.999 -> 1.533 | 0.581 -> 0.836 |
| `blank_near.lc_beyond_3` | 0.963 -> 1.376 | 0.595 -> 0.714 | not worse |
| `blank_far.lc_beyond_3` | 1.331 -> 3.211 | 1.258 -> 2.058 | 0.762 -> 1.181 |
| `blank_forward.lc_z_good` | not worse | 1.092 -> 1.163 | 1.173 -> 1.252 |
| `blank_near.lc_z_good` | not worse | not worse | 1.061 -> 1.083 (share 0.993) |
| `blank_far.lc_z_good` | not worse | 1.135 -> 1.232 (share 0.997) | 1.234 -> 1.341 |
| `blank_forward.lc_sigma_after` | not worse | 1.087 -> 1.127 | 1.005 -> 1.053 |

**`better`: 54** (baseline -> candidate, share_better):
- **`blank_forward.trees`**
  - `bias_64-73` -1.566 -> 0.2318 (1.0)
  - `shape_line` 1.133 -> 0.5869 (1.0)
  - `chi2_dof` 1.927 -> 1.526 (1.0)
  - `chi2_tail` 52.53 -> 37.37 (1.0)
- **`blank_forward.product`**
  - `batch_64-73` 0.4877 -> 0.3323 (0.993)
  - `bias_64-73` -0.9107 -> 0.1823 (1.0)
  - `sigma_64-73` 0.7848 -> 0.603 (0.983)
  - `shape_line` 0.925 -> 0.5109 (1.0)
  - `chi2_dof` 1.626 -> 1.364 (1.0)
  - `chi2_tail` 41.41 -> 30.3 (1.0)
- **`blank_forward.product_level`**
  - `batch_26-100` 0.3236 -> 0.2896 (0.98)
  - `batch_64-73` 0.5087 -> 0.3217 (0.997)
  - `bias_64-73` -0.9084 -> 0.1848 (1.0)
  - `sigma_64-73` 0.7429 -> 0.5484 (0.993)
  - `shape_line` 0.9186 -> 0.4987 (1.0)
  - `chi2_dof` 1.555 -> 1.293 (1.0)
  - `chi2_tail` 36.36 -> 21.21 (1.0)
- **`blank_near.trees`**
  - `batch_64-73` 0.6073 -> 0.5688 (0.98)
  - `bias_64-73` -0.9466 -> -0.3917 (1.0)
  - `shape_line` 0.772 -> 0.6049 (1.0)
  - `chi2_dof` 1.247 -> 1.175 (1.0)
  - `chi2_tail` 14.29 -> 8.571 (1.0)
- **`blank_near.product`**
  - `bias_64-73` -0.6288 -> -0.27 (1.0)
  - `shape_line` 0.6403 -> 0.5491 (0.98)
  - `chi2_dof` 1.174 -> 1.128 (1.0)
  - `chi2_tail` 14.29 -> 11.43 (1.0)
- **`blank_near.product_level`**
  - `bias_64-73` -0.5811 -> -0.2219 (1.0)
  - `chi2_tail` 5.714 -> 2.857 (1.0)
- **`blank_far.trees`**
  - `sigma_26-100` 0.7599 -> 0.7138 (1.0)
  - `bias_64-73` -1.959 -> 0.636 (1.0)
  - `sigma_64-73` 0.8843 -> 0.5723 (1.0)
  - `chi2_dof` 2.299 -> 1.718 (1.0)
  - `chi2_tail` 73.44 -> 53.12 (1.0)
  - `lc_sigma_good` 0.9765 -> 0.9399 (1.0)
- **`blank_far.product`**
  - `batch_64-73` 0.5339 -> 0.2473 (0.993)
  - `sigma_26-100` 0.5779 -> 0.5438 (0.993)
  - `bias_64-73` -1.111 -> 0.5077 (1.0)
  - `sigma_64-73` 0.8513 -> 0.4475 (1.0)
  - `shape_line` 0.8468 -> 0.485 (1.0)
  - `chi2_dof` 1.874 -> 1.493 (1.0)
  - `chi2_tail` 56.25 -> 40.62 (0.997)
  - `lc_sigma_good` 0.7892 -> 0.7558 (0.997)
- **`blank_far.product_level`**
  - `batch_26-100` 0.3584 -> 0.3121 (0.983)
  - `batch_64-73` 0.5949 -> 0.3147 (0.993)
  - `bias_64-73` -1.141 -> 0.4771 (1.0)
  - `sigma_64-73` 0.8075 -> 0.428 (1.0)
  - `shape_line` 0.8512 -> 0.4421 (1.0)
  - `chi2_dof` 1.814 -> 1.436 (1.0)
  - `chi2_tail` 53.12 -> 31.25 (1.0)
  - `lc_sigma_good` 0.7298 -> 0.6972 (0.997)
- **`crab_new_forward`**
  - `trees.chi2_dof` 5.518 -> 4.767 (1.0, at the baseline's covariance)
  - `trees.chi2_worst` 8.626 -> 6.471 (1.0)
  - `product.chi2_dof` 5.445 -> 5.243 (1.0, at the baseline's covariance)
  - `product.chi2_worst` 8.103 -> 7.423 (1.0)

**Standards:** the candidate meets 1 of 16 (`tests.failed` = 0); the other 15 are `missing` because the `blank.*`, `crab_tested.*` and `crab_after.*` suites are not in this configuration. The reference scorecard also meets 1 of 16.

### `outside` rows
- All six `outside` rows (`blank_forward`, `blank_near`, `blank_far`, each `.product` and `.product_level`) are 0.0 -> 0.0.
- No observation's `outside_training` weight changed side of 0.5, and none is within 0.1 of 0.5.
- Largest weights (reference -> candidate):
  - blank_near / blank_forward product: 0.0252 -> 0.0227
  - blank_far product: 0.0112 -> 0.0150
  - Crab product: 0.0021 -> 0.0026
- Largest per-observation change: 0.0078 on blank sky, 0.0005 on the Crab.

### Reading of the card: occulted line minus band on the Crab
Suite `crab_new_forward`, case product, 7 observations in both runs, none left out.

| | mean | error | weighted by seconds | line | band |
|---|---|---|---|---|---|
| reference | -1.41 % | 0.29 % | -1.29 % | -1.75 % | -0.34 % |
| candidate | +0.23 % | 0.18 % | +0.38 % | +0.19 % | -0.04 % |

The candidate's |mean| of 0.23 % is at most the card's 0.6 %: **pass**.

| obsid | occulted s | reference line / band / line minus band (%) | candidate line / band / line minus band (%) |
|---|---|---|---|
| P0602122012 | 11605 | -1.74 / -1.19 / -0.54 | -1.39 / -1.14 / -0.25 |
| P0602122014 | 19078 | -1.58 / -1.01 / -0.57 | -0.77 / -0.89 / +0.11 |
| P0602122017 | 1284 | -0.09 / +1.05 / -1.15 | +0.96 / +1.22 / -0.26 |
| P0702840001 | 16461 | -1.28 / -0.14 / -1.14 | +1.11 / +0.24 / +0.87 |
| P0702840006 | 4523 | -2.79 / -0.35 / -2.44 | +0.34 / +0.13 / +0.22 |
| P0702840011 | 5997 | -2.56 / -0.79 / -1.77 | -0.39 / -0.45 / +0.06 |
| P0702840013 | 17487 | -2.23 / +0.04 / -2.27 | +1.44 / +0.59 / +0.85 |

The script prints no "old R2" (the card says it is reported beside the reading); I did not compute it.

### Run notes
- **Scorecard log:** clean, 14 lines, exit 0, no error or traceback. 308 metrics in 505 s (reference 494 s). Observation counts match the reference: blank_forward 99, blank_near 35, blank_far 64, crab_new_forward 7. All 308 metric keys are shared, observation lists are identical, and every row with a direction is paired except `tests.failed`.
- **Unit tests:** 183 passed, 0 failed, 72 warnings. The reference had 182 passed.
- **Code hash:** the candidate run has `640df44c1a75e5363c855d37`, equal to the hash at registration (commit `09eb00d`, 0 uncommitted files). The reference run has `f95c0d751fcf8dee6f536d83` (commit `6eccbbd`). Between those commits `src/` differs only in `src/neubach/eval/gate.py` (+10 lines, the one-sided control) and `tests/test_gate.py` (+17 lines), which accounts for the extra test. The models hash is the same in both runs (`335596581c255260355c946d`), and the gate's check of the baseline files raised no error.
- **Card times:** `runs_before_registration` gives 09:30:00 for the occulted-line reading on the reference, 20 s after the registration time. The file `out/harness/0053/occulted_line_reference.json` is dated 09:17:05, and the reference scorecard was created 09:16:53 (card: 09:20:00). The stated times look approximate; the gate does not check them.
- **Other files:** `out/harness/0053/delay_{30,60,90,180}.config.json` (dated 09:31:13) were already there; I did not write or use them.
- **Repository state:** the only modification is the ledger line appended by the gate to `docs/experiments/LEDGER.md`, left uncommitted. `out/` is git-ignored. No code or card was changed, and nothing was rerun.

### Files
- `D:/NeuBacH/runs/0053-forward-line-term-cut2023/scorecard.json`
- `D:/NeuBacH/runs/0053-forward-line-term-cut2023/verdict.json`
- `D:/NeuBacH/runs/0053-forward-line-term-cut2023/scorecard.png` (the page)
- `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0053\verdict.json`
- `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0053\occulted_line_both.json`
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard-0053.log`
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\gate-0053.log`
