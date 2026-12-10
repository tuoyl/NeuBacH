## Skeptic review of 0051 (forward line term)

**Outcome: doubt, limited.** The gain is real, causal and not tuned. But the pre-stated Crab reading R2 is not met as written, and that is one of the mentor's stop conditions. The gate's accept is also a replay of a pre-registration run of the product code on the same observations, so it confirms rather than tests.

Nothing was changed, no training was run, the sealed directory was not touched. My scripts are `s3.py` to `s10.py` in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic51`.

### 1. Leak: not found

- **Reproduction.** `line_state` run on `E:/NeuBacH/m2_f22l/sums.parquet` reproduces `line_state.parquet` exactly (max difference 0.0).
- **Files.** The three candidate prediction files differ from the reference files only in `p_13..p_15`, by term × live (max deviation 1e-14 over 3.44 M, 2.11 M and 1.04 M rows). All other columns are identical (143 / 139 columns), and rows before the cut are unchanged.
- **Own counts.** An observation's own counts, or those of its campaign, cannot reach its term. The 199 measuring observations form 42 campaigns. Over all targets, the smallest distance between the end of any used observation and the target's start is 5.14 days. The longest blank observation lasts 0.40 days.
- **Wording.** The "end" of a campaign in the code is the start of its last observation, not its end. With observations under 0.4 days this changes nothing, but the text should say it.
- **Source.** The Crab's term comes from blank sky only; no Crab counts enter.
- **Free numbers.** None are fitted on scored data. The 128 filters are weighted by their one-step likelihood on past campaigns only; `unit` and the campaign scatter come from the training period.
- **Coverage.** 5 of 199 targets have no campaign yet (term 0). The newest campaign used is 13.6 days old at the median, 42 days at the 90 % point and 93 days at most.

### 2. Forced, not physical: mostly not found, three things to state

**What the mechanism explains**
- All three line bins are low by a similar fraction, so it is line strength, not a shift: bins 13 / 14 / 15 at −0.35 / −0.46 / −0.28 c/s go to −0.06 / −0.07 / −0.04.
- `blank_far.trees.bias_26-100` moves by 0.41; the line bins are 15.1 % of the predicted 26–100 keV counts, times 2.64 %, gives 0.40.
- On the Crab the change of the on-source line residual per observation is proportional to the term: 2.63 to 2.71 % per c/s in all 11 observations with a term.
- The occultation monitor no longer corrects the line a second time. Its mean change of 64–73 keV on `blank_far.product` (100 of 138 observations where applied) goes from −1.45 % to −0.13 %. On the 12 Crab products it goes from −2.05 % to −0.19 %. The set of observations it applies to and its occulted seconds are unchanged everywhere.

**(a) The remaining deficit is larger than the target metric suggests**
- Against its neighbours the line is still low: −0.162 ± 0.024 c/s (−0.45 %) in the usable seconds of `blank_far`, negative in every quarter (−0.10 to −0.31 c/s).
- From the scorecard's per-observation residuals, line minus its two neighbour bands is −0.35 ± 0.05 % (product) and −0.44 ± 0.06 % (trees).
- This is the lag of a random-walk tracker behind a steady trend.
- The −0.11 % of `bias_64-73` is that lag plus the positive level of the neighbours, which the line bins inherit because the term is defined against the neighbours.
- The Crab on-source line shows the same lag: −1.57 % after, against −1.14 % for the observation 19 days after the cut.

**(b) Moved and not named: the "outside the training" weight**
- `outside_by_shape` in `src/neubach/products/occultation.py` uses the occulted line residual as its early warning. The term removes that signal.
- 100 of 138 weights changed. P0701293009 fell from 0.909 to 0.531, which is 0.031 above the switch. P0701293007 fell from 0.348 to 0.087.
- Through that weight the term moved other bands of those two observations by up to 1.9 % (P0701293009, 35–50 keV: +2.23 → +0.35 %).
- These two carry most of the "worse in ≥ 99 % of draws" rows `blank_far.product.sigma_73-102` and `sigma_102-154`. The spread over observations goes 0.908 → 0.924 with them and 0.910 → 0.912 without (my reading of the per-observation residuals).
- Four observations changed exposure by 1 to 119 s, through the aperture flag. P0701293009 lost a flag.

**(c) Near suite**
- `blank_near.trees.lc_beyond_3` 3.68 → 3.93 % (share_worse 1.0) and `blank_near.trees.bias_26-100` +0.064 → +0.119 are the same effect: the line deficit had hidden a surplus of the other bins.
- `blank_near.product_level.batch_64-73` 0.249 → 0.298 (share_worse 0.87) is the term's noise.
- None is significant; each must be named.

### 3. One source, one epoch: not carried by a few; one cut only

- **Blank far.** |residual 64–73| is smaller in 96 % (trees) and 91 % (product) of the 138 observations. In `blank_near` it is 67 % and 64 %.
- **Crab.** All 11 observations with a term improve in χ² and line residual. The twelfth (2023-01-19, term −0.03) is unchanged. `crab_new_forward.trees.index_scatter` is 0.00293 → 0.00301.
- **Inside the training.** The term is 0 by construction. My null test used pseudo-cuts at 2019, 2020, 2021 and 2022 on the out-of-fold predictions. Rms about zero in the first nine months: 0.75 → 0.69, 0.57 → 0.60, 0.62 → 0.55, 0.94 → 0.91 %. No harm.
- **Noise where the drift is small.** Present but small. In 2023Q1 (21 observations) the rms beyond counting goes 0.66 → 0.75 %. The scatter about the mean rises slightly in each quarter of the near suite (0.64 → 0.75, 0.68 → 0.74, 0.49 → 0.51 %). The near suite's gain comes from removing the trend in Q2 and Q3.
- **One cut: could not check.** There is one fit, one cut and one monotonic drift (−0.08 → −1.81 c/s over nine quarters).

### 4. Tuned on the test: constants no; controls yes

- **Constants.** They are those of commit `7415142` (0026), unchanged. The result does not depend on them:
  - campaign gap 1, 2 or 5 days and clip 0, 3 or 5 give −0.151 to −0.163 c/s on far;
  - a plain mean of the campaigns of the last 60 days does as well (−0.094 ± 0.024 c/s).
- **Form.** The additive form, chosen on the scored observations, has no leverage. A factor measured in the usable seconds gives R1 = −0.022 ± 0.090 c/s against −0.100 ± 0.091 for the additive term. The difference is 0.078, below the reading's error. The data do not establish "additive"; the physical argument does.
- **Emulation.** `emul_prod.py` ran `SC.blank_table` and `SC.run_products` on the full `blank_near` and `blank_far` suites with the term before the registration. The candidate reproduces it to three digits (−0.113, −0.135). All eight blank control widths were written after it and sized to it: 0.07 for an emulated 0.055, 0.04 for 0.021, 0.05 for 0.039. These controls could not fail.
- **Two emulations.** The card says "one run of the emulation". There were two. The first (`emul51.py`, arithmetic on stored products) gave `blank_far.product` bias +1.497 and sigma 1.995, and near sigma 0.569. That is still in `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0051\emulation_occulted.json` and is not mentioned. It was a sign error in the emulation's monitor arithmetic, not a variant of the term, but it must be disclosed.
- **Ledger.** This is the fifth card on the same residual and the same observations (0019, 0020, 0026, 0028, 0051).
- **Thresholds.** File times are consistent with the thresholds being written (06:08:44) before the first emulation (06:09:39).

### 5. Scope: found, minor

- Commit `970a922` also changes `.claude/skills/experiment/SKILL.md` (who may change rules, baseline and commits). The card's file list does not name it.
- The card lists a change to `src/neubach/eval/gate.py`; that change is in `ebf74ac`, not in this commit.
- The re-made reference `D:/NeuBacH/runs/0046-forward-unified-b` equals the run of 2026-12-08 in all 312 common metrics. Both runs have code hash `1213a190…`.
- The roadmap says to return to the mentor if the three classes of seconds disagree. They disagree at 2.5 σ in per cent, the form the mentor prescribed, and agree in c/s. The form was changed and the card registered without going back.

### 6. Errors: not found

- No stated error was changed; the error model is the reference's.
- Where no calibration saw the data, the "should be 1" metrics move towards 1: `blank_far.product.chi2_dof` 2.85 → 2.02, `lc_z_good` 1.24 → 1.22, `lc_z_added` 1.10 → 1.07.
- The term's own uncertainty is not in the covariance.
- Injection is off in the forward suites, so pulls could not be checked.

### The three readings against their thresholds (recomputed from the prediction files)

| Reading | Threshold | Result | Verdict |
|---|---|---|---|
| R1 blank far, occulted seconds | \|deficit\| ≤ 0.25 c/s | −0.950 ± 0.103 → −0.100 ± 0.091 | pass |
| R2 12 forward Crab, occulted seconds | \|mean\| ≤ 0.5 % | −2.95 ± 0.58 → −0.73 ± 0.57 (of the sums −0.71, unweighted −1.00, median −0.12) | **fail as written** |
| R3 `crab_new_forward.trees.line_mean` | −1.9 … −1.2 | −4.27 → −1.57 | pass |

More on R2:
- Split by set: `crab_new` −0.37 ± 0.29 (9 observations), `crab` −2.0 ± 2.5 (3).
- It is driven by P0502132008 (2023-01-19, term −0.03, −6.9 % before and after), P0702840011 (−4.56 % after) and P0702840006 (−2.15 % after).
- Without the first, it is −0.24 ± 0.27 %. That exclusion is post hoc.
- The reading could not decide at this threshold: its own error (0.57) exceeds the threshold (0.5).
- It is made on all seconds with elevation below −3° that are not usable, not on the product's occulted seconds. On blank sky the same class scatters by 3.3 % rms per observation after the term (38 of 124 beyond 2 %).
- On the product's own normal-mode occulted seconds the three "outliers" are ordinary. From the `_he_check.json` files of the 12 Crab products, the 64–73 keV occulted residual goes −3.18 → −0.31 %. Line minus the 26–100 keV band goes −1.99 ± 0.37 → +0.44 ± 0.14 %.
- So the failure is one of the reading's definition and power, not evidence against the term. It is still a failure of what was written, and "R2 or R3 failed" is a stop condition "read as it stands". That call belongs to the mentor, not the implementer.

### Other limits the write-up must carry

- **Cadence.** With the term available later, the far deficit against the neighbours in usable seconds grows: −0.45 % at 5 days, −0.56 % at 15, −0.69 % at 30, −0.91 % at 60, −1.10 % at 90, −1.54 % at 180. Roughly, the absolute bias is 0.3 % less negative. So |bias| ≤ 0.5 % needs blank sky at hand within about one to two months. This is an estimate from usable seconds, not run through the product code.
- **Sealed set.** The term cannot be confirmed on `sealed_forward` under the present rules. All blank sky after 2025-03 is sealed, and sealed observations may not enter a calibration. Without them the term stays frozen at its February 2025 value there, or at 0 for a fit to all data.

### What the write-up must say

1. R2 is not met as written (−0.73 ± 0.57 % against ≤ 0.5 %), with the per-observation table, the post hoc reading without P0502132008 marked as such, and the fact that the reading uses seconds the product does not. The mentor decides on the stop condition before the term is adopted or card 2 is opened.
2. The gate's accept reproduces a pre-registration run of the product code on the scored observations, and the control widths were set from it. The independent evidence is R1, R3 and the Crab metrics that were not emulated.
3. Two emulations were run; the first gave +1.497 for the product and why.
4. The line remains −0.35 to −0.45 % low against its neighbours (lag); −0.11 % is not the remaining line error.
5. The term weakens the product's "outside the training" detector. Name P0701293009 (0.909 → 0.531) and P0701293007, and the `sigma_73-102` / `sigma_102-154` rows they carry.
6. The near-suite rows that moved for the worse: `blank_near.trees.lc_beyond_3`, `blank_near.trees.bias_26-100`, `blank_near.product_level.batch_64-73`; and the 2023Q1 noise.
7. The additive form is not distinguished from a factor by these data (R1 −0.10 against −0.02, error 0.09).
8. The dependence on blank-sky cadence, and that the sealed set cannot test the term.
9. One cut, one drift; "campaign end" means the start of its last observation; `SKILL.md` was changed in the same commit.

**doubt: limited — the gain is causal, robust to the constants and seen on 96 % of far blank-sky observations and 11 of 12 Crab observations, but the pre-stated reading R2 fails as written (a mentor stop condition), the gate only replays a pre-registration emulation, and there is one cut. What would settle it: the mentor's ruling on R2, then card 2 at the end-of-2023 cut with form and constants frozen, R2 redefined beforehand on the product's normal-mode occulted seconds with a threshold above its expected error, the control widths written before any emulation, and a delay sweep (30 / 60 / 90 days) through the product code.**
