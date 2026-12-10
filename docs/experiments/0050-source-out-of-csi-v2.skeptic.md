## Skeptic review of 0050 (accepted against 0045)

**Short version.** The mechanism is physical and its size is about right: a check that uses no background model, no response and no power law supports it in both eras. The gate's verdict is much weaker evidence than it looks. The gated gain comes entirely from the 14 observations before 2020-05, on one source, and its outcome was known from an emulation on the scored products before registration.

Numbers marked [sc] are from `scorecard.json` / `verdict.json` / `boot.npz` of the three runs. Numbers marked [own] are my read-only computations (scripts listed at the end). I changed nothing in the repository, the data or the runs, and did not touch the sealed directory.

### 1. Leak: not found

- **Table.** 10 counts plus 1 unit, from 116 passages of 8 observations. None of the 8 is among the 23 distinct scored observations [sc], and all 8 are `crab,dev` in `harness/split_v1.csv`.
- **Reproducible.** `scripts/m2/limb/limb_table.py` on the stacks reproduces `scripts/m2/crab_in_csi_v2.json` exactly [own].
- **Regression coefficients.** 4 x 10, from 1300 blank-sky passages. Blank predictions are the reference's files (same hashes), so nothing scored depends on them.
- **Strength per observation.** One number per scored observation from its own 102-154 keV net rate (0.960 to 1.014 for the scored ones, `E:/NeuBacH/m2_allm1/logs/source_in_csi_crab.log`). This is the source entering the background, but a new observation can do the same, and a 1.5 % change of strength moves the background by about 0.01 %.
- **Exposure-loss curve.** 12 numbers refitted on 17 scored Crab observations. This exists in the reference too and is not the origin of the gain: the emulation without the refit gives 1.2000, the run 1.2050.
- **Predictions.** They differ only inside `source_rows` (1 110 360 s); 0 s differ outside; observed counts are identical [own]. Covariances are identical (max difference 0 for trees, 2e-8 for product) [own].
- **Caveat.** The table is measured on 2020-10 to 2025-04 and applied back to 2017. There is no limb measurement before 2019-09, so the four P0111605 observations are an extrapolation.

### 2. Forced, not physical: found in part

**For the mechanism** [own, model-free]: the Crab's limb step in the NaI at 154-258 keV, with the same regression as the table, against the good-time net rate (observed minus predicted) on the 17 on-axis scored observations.

| Epoch | Limb step (counts/s) | Reference net vs limb | Candidate net vs limb |
|---|---|---|---|
| All 17 | 14.57 +- 0.21 | -9.3 % | -2.9 % (+- 2.8) |
| 2019-09 to 2020-04 | 14.48 +- 0.39 | -8.9 % | -2.4 % (+- 4.3) |
| 2020-09 on | 14.64 +- 0.22 | -9.7 % | -3.3 % (+- 3.9) |

- Paired per observation, the reference is -1.08 counts/s from the limb step and the candidate -0.15, with an error of about 0.45.
- At 102-154 keV the two are -0.1 % and +0.8 % (+- 0.9).
- So the reference's background was too high at 154-258 keV by about 2.4 sigma, and the candidate is consistent with the limb step, with no overcorrection.

**Against the gate metric as evidence** [own, refit of the stored products; reproduces the scorecard chi2 to two decimals]:

- The background change is the same in all epochs: about -0.3 / -0.6 / -0.65 % (trees) and -0.26 / -0.54 / -0.58 % (product). The net above 188 keV rises by about 12 % everywhere.
- The diagonal-only chi2 falls in every epoch.
- The gated full-covariance chi2 does not follow:

| Group | Trees | Product |
|---|---|---|
| 14 observations before 2020-05 | -0.030 | -0.058 |
| 9 observations from 2020-09 | -0.003 | +0.021 (worse in 95 % of resamples [sc]) |

- Scaling the change of the background by alpha and refitting gives the scale each group prefers:

| Group | Trees | Product |
|---|---|---|
| 14 early | 1.49 +- 0.37 | 1.77 +- 0.30 |
| 9 late | 0.57 +- 0.61 | 0.07 +- 0.22 to 0.50 |
| 7 late without the two worst | 1.05 | 0.41 |

- In the product case the two eras disagree by about 3 sigma on a quantity the mechanism says is the same. The early era would still score better than the reference at 3 times the table (1.208 against 1.246).
- The target metric therefore confirms the direction in one era and does not measure the size.

**Unnamed moves** [sc]: index scatter of trees is worse in both suites (share 0.99 and 1.00, inside slack); `crab_after.trees.pair_chi2` is worse in 98.3 %. A common-mode correction predicts no change there, so this is unexplained but small.

**Late era, trees:** the residual above 188 keV goes from -3..-8 % to +3..+8 %, while the limb check says the net is still 3 % low. The power law plus response is not a reliable judge after 2020-09.

### 3. One source, one epoch: found

- **Epoch.** `crab_tested` has 18 observations, 4 of which (P0302290001/04/08/12) are also in `crab_after` [sc]. All the gated gain is in the other 14 (2017-11 to 2020-04, the "before" calibration era). Per-observation chi2 falls in 13 and 14 of 18.
- **`crab_after`.** Two observations with chi2/dof 4 to 6 (P0602122011, P0702840004) carry +6.5 of the +7.0 total chi2 change in product.
- **All 23 distinct observations** [own, 1e6 draws]: trees -0.020 (better in 96.5 %), product -0.027 (98.9 %).
- **Source.** The Crab only. The table is in Crab units; calibration and test are the same source. The injection suite cannot see the mechanism (injected sources put nothing into the CsI). No second source exists: MAXI J1820+070 was unusable (`docs/decisions.md` line 299). Blank sky is unchanged by construction.

### 4. Tuned on the test: weak signs, no tuning of the table

- **Not at an optimum.** The table is not at the optimum of the scored metric (preferred scale 1.3 to 1.5 for `crab_tested`, 0.1 to 0.6 for `crab_after`).
- **Emulated before registration.** The gate statistic was computed on the scored products for this table before the card (`e49/emul2.py`, 03:52; registration 03:55). It gave trees 1.3134 at 99.4 % and product 1.2000; the run gave 1.3135 at 98.3 % and 1.2050. The card discloses this and the harness allows it, but the verdict adds no independent information.
- **No sealed safeguard.** There is no sealed Crab data on disk for the Crab targets.
- **Second attempt.** 0050 is the second card on the same 18 observations within about 100 minutes, with the same mean gain as 0049 (0.0248 both) [sc].
- **Gate noise.** With 1e6 draws [own] the trees share is 97.6 % for 0049 and 99.4 % for 0050. The gate's 300 draws carry about +-0.9 % noise at this level: 0049 was a coin flip at the threshold, 0050 is robustly above.
- **Design choices.** The on-axis cut at 38 /s and the three templates were made with the scored observations' limb steps in view (`e49/regress.py`), not their spectra.

### 5. Scope: found (limits, not a violation of the card)

- **Files.** The commits touch exactly what the card lists. `src/` is unchanged since before 0049, and the code hash equals the registered one.
- **Not in the product path.** The correction lives in `scripts/m2/source_in_csi.py`, upstream of `neubach.products.background.products`, and needs a first pass and a per-source table. A user's new source observation does not get it. Adopting 0050 as reference adopts Crab predictions that the delivered product cannot yet reproduce.
- **Controls.** The four controls are blank-sky metrics that cannot move by construction; they test nothing about the risk. The risky ones (`crab_after.*`, index scatter, `pair_chi2`, `earth_step_pred`) are only expectations in the text, though they are guarded by the rules.
- **Reading (a) of the card.** It passes (`e49/read50.log`) but cannot tell right from overcorrected above 100 keV. For the scored set, Crab minus blank went from +0.35 +- 0.24 and +0.33 +- 0.23 % to -0.21 +- 0.24 and -0.26 +- 0.23 %.
- **Context.** The reference 0045 was itself rejected for these same two metrics (trees 1.059 to 1.338, product 1.164 to 1.249 against 0043) [sc]. 0050 recovers 0.025 and 0.044 of that.

### 6. Errors: not found

- The error model is byte-identical in effect; no stated error became smaller.
- "Should be 1" metrics [sc]:
  - `crab_tested.product.chi2_dof` 1.249 to 1.205 and `lc_chi2_bin` 0.841 to 0.846 move toward 1.
  - `crab_after.product.chi2_dof` 2.156 to 2.177 and `inject_10.pull` 1.069 to 1.074 move away, inside slack.
  - Blank `chi2_dof` is unchanged.

### Files

- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0050-source-out-of-csi-v2.json`
- `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\source_in_csi.py`
- `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\crab_in_csi_v2.json`
- `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\limb\limb_table.py`
- `D:\NeuBacH\runs\0050-source-out-of-csi-v2\scorecard.json`
- `D:\NeuBacH\runs\0045-calibration-without-short-state\scorecard.json`
- `D:\NeuBacH\runs\0049-source-out-of-csi\scorecard.json`
- `E:\NeuBacH\m2_allm1\logs`
- Implementer's scratch: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\e49`
- My scripts and outputs, all in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic50`:
  - `refit.py`, `refit.pkl`, `analyse.py`, `scan.py` (refit of the stored products, epoch split, scale scan)
  - `limb_nai.py`, `limb_epoch.py` (limb step against net rate)
  - `table_repro.json` (reproduction of the table)

doubt: limited. The direction and size of the correction are supported by a model-free check, but the gated gain rests on the 14 observations before 2020-05 and on the Crab alone, the product-case fits from 2020-09 prefer no correction, and the gate's outcome was emulated on the scored products before registration. What would settle it: (1) register the limb-step-against-net-rate comparison at 154-258 keV, per era and on all 25 on-axis observations, as the reading that fixes the scale; (2) measure the CsI counts per NaI count at the limb on a second bright hard source (Swift J1727.8-1613 on the server) and compare with the table; (3) put the correction into the product path and score it there.
