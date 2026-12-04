**Verdict: holds.** The duplication is real and exact, and halving restores the level to better than 0.5%, on evidence that uses neither the model nor the scorecard. The gate's acceptance adds no information of its own, and three defects need fixing before the correction goes into the unified table.

## The six questions

| # | Question | Result | Evidence in short |
|---|---|---|---|
| 1 | Leak | not found | No fitted numbers. Three constants (9, 8, 60) and the result does not depend on them. Recognition uses only the exposure's own counters, so a new observation can be treated the same way. |
| 2 | Forced, not physical | found (small) | Level and sign are explained everywhere. The thinning rule leaves a per-bin distortion the mechanism does not predict: 41 of the chi2 of 196.6 of P0601293117. |
| 3 | One source, one epoch | found, by construction | Four observations within 20 days, blank sky only, after the training only. The metrics equal those obtained by deleting the four. |
| 4 | Tuned on the test | found (disclosed) | The emulation finished 07:51:14, the card was registered 07:54:52. Targets 0.08 and 0.05 were set against known 0.1356 and 0.1045. |
| 5 | Scope | found | The changed files do what the card says. The correction is missing from `build_table`, from the product's reader and from the sealed pipeline. |
| 6 | Errors | not found | Corrected counts are Poisson (variance/mean 0.89–1.09). The error model is unchanged. |

## What I checked

**1. Is it duplication, and is halving right?**
- **Source:** all four come from archive 1L event files (attribute `source_file`), not from the 1K rebuild. File size equals 16 bytes times the event number, so the copies are in the event file, not made by the reduction.
- **Parity** in doubled (second, box):
  - 100.000% even for `rates/all`, `csi_all`, `event_type1`, `flagged`, `glitch`, `short_pw`.
  - `no_pi` is 99.89–99.97% even and NaI totals per detector 99.93–100%. The card's "NaI totals are even" is not literally true: a few events have one copy without PI.
- **Housekeeping hardware counters, which the correction never uses:** at the four edges where a box stays on (±60 s, against boxes whose state does not change), the events step by 2.014±0.007, 1.995±0.007, 1.994±0.009, 1.988±0.008.
  - NaI 26–100 keV steps by 1.98, 1.92, 2.04, 1.98 (each ±0.05).
  - `Cnt_PHODet`, `Cnt_LarEvt`, `Cnt_VetoDet` and the dead-time counter stay continuous within 1.5%. So `pm`, `veto`, `large_evt` and the live time are rightly left alone.
- **No rate-dependent loss:** halved events per hardware count, relative to a box that is not doubled and to normal seconds, is 1.004 on average (sd 0.012, 25 cells). In the lowest and highest rate bins it is 1.003 and 0.999.
- **Live time:** the dead fraction of a doubled box against another box shifts by −3% to +3% of a 2–4% dead fraction, so the live time changes by less than 0.1%.
- **Variance/mean of counts per second, 26–100 keV:** stored 1.75–2.17, corrected 0.89–1.09, normal seconds 0.99–1.04.
- **Not over-correction.** After correction the four sit among their neighbours in time (trees case):
  - 64–73 keV: −3.83, −4.49, −4.90, −5.04, against −2.94 to −5.50 for the ten neighbours P0601293103–116.
  - P0601293117 at 26–100 keV: −2.04, against −3.51, −3.59, −0.95 for 114–116.
  - Inside each observation (usable time), corrected minus other seconds at 64–73 keV: −0.56±0.77 (108), −0.40±0.44 (109), +0.03±0.37 (117).
  - The chi2 rise of 108 and 109 is the model's 64–73 keV deficit of that month, no longer masked.
- **Defect: the thinning rule is biased.** The ceil rule always assigns a split pair to the lower channel.
  - Against plain halves, in doubled box-seconds, with the same pattern in all four exposures: single bins −3.9% to +5.2%; 35–50 keV −1.2 to −1.9%; 50–64 keV +0.5 to +0.8%; 64–73 keV −0.5 to −0.9%; 26–100 keV −0.3 to −0.4%.
  - In the good-time spectrum of 117, where 43% of the counts come from doubled boxes: single bins −1.4% to +1.7%; 35–50 keV −0.57%; 26–100 keV −0.14%.
  - With plain halves and the product's own covariance, 117's chi2 goes from 196.6 to 155.7, its 26–100 keV residual from −2.04 to −1.90 and its tilt from 0.86 to 0.93.
  - The same calculation was not done for 107–109. With counting errors alone the difference there is about 1.2 in chi2 (107, 109).
  - The unit test models the copy as moving only upward, which hides this.

**2. What must not be halved, and what was missed?**
- The 17 inputs not replaced are all housekeeping or orbit: `cor`, `lat`, `lon`, `alt`, `elv`, `dye_elv`, `t_saa`, `tn_saa`, `sun_ang`, `sunshine`, `ascending`, `pm`, `veto`, `large_evt` and their 32 s means.
- Every event-derived column of the predictions file is replaced.
- The cache holds the raw table columns (checked equal), so the swap in `predict.py` is right.

**3. Recognition, over 983 exposures (15.87 million seconds)**
- 17418 s in the same four exposures and no other.
- Even-but-unflagged seconds: 138, against 151 expected by chance.
- No hit anywhere for: one detector alone, one counter alone, triplication, a box with a detector off.
- The constants do not matter: (9,9), (9,7), (17,12) and events 0 or 200 all give 17418 s.
- **One miss:** windows of 5 or 3 give 17423 s. The extra 5 s are in P060129310801 at index 1845–1849: box 1 has about 7100 events against 3400–3650 in the others, at switch-on, with all detectors on and outside the good time.
- Episodes switch at second boundaries, mostly at switch-on and switch-off. They run to the last second of 107 and 109 and start in the first second of 108, so the state crosses exposure boundaries.

**4. Inputs and what else is wrong on those days**
- Blind predictions: identical outside the rows file; inside it, the non-doubled seconds have a median ratio of 1.000.
- **P0601293117's new blind flag is its neighbours' state.** It reads −8.6% after (+2.1% before); 114–116 read −9.8, −11.6, −8.9. The far-set mean is −7.3% and 51% of the far set is flagged. The duplication was hiding it.
- **P0601293107 has more wrong than duplication:**
  - The shield-rate housekeeping is frozen for 4765 s (index about 9096–14186, runs up to 1770 s). The freeze ends within a second of the start of the third doubled episode.
  - The hardware and dead-time counters are frozen for about 600 s inside it.
  - Its 2617 non-doubled usable seconds with a frozen shield rate stand at −8.5%.
  - The card's check "−0.96 against −3.77 in the rest" compares against these. With them excluded it is −0.92±0.15 against +0.24±0.11.
  - Its blind detector stands at +1.4% (low) and +9.3% (high), while 103–106 read −4.7 to −8.7 and −5.2 to +1.5. This is unexplained.

**5. Scoring**
- The scorecard reproduces the emulation to six digits, so nothing was learned from the gate beyond the evaluator's identity checks.
- Deleting the four gives nearly the same metrics:

| Metric (blank_far) | Reference | Candidate | Reference without the four |
|---|---|---|---|
| trees `shape_tilt` | 1.1308 | 0.9952 | 0.9787 |
| trees `sigma_26-100` | 3.3128 | 3.2083 | 3.2496 |
| trees `bias_26-100` | −0.5519 | −0.6807 | −0.6884 |
| product `sigma_26-100` | 1.7361 | 1.6959 | 1.7103 |
| product `shape_tilt` | 0.9651 | 0.9093 | 0.9122 |

- The three mean residuals that move away from zero are the arithmetic of the mean: without the four they read −2.449, −3.421, −1.312, against −2.437, −3.461, −1.324 for the candidate.
- Each target is carried mostly by one observation: 63% of the sigma gain is P0601293107 (696 s of exposure in the trees case) and 61% of the tilt gain is P0601293117.

**6. Scope**
- `harness/split_v1.csv` (the role list, not sealed data) has 14 blank-sky observations between 2024-07-15 and 2024-08-25, all in the development set. The sealed set therefore cannot confirm this experiment.

## Conditions for the unified model's input table

1. Replace the ceil thinning by plain halves per channel, or by rounding that alternates. Check that 117's chi2 falls to about 156 and nothing else moves.
2. Shorten the window to 3–5 s; this recovers the 5 s of 108 with no false positive in 983 exposures.
3. Build the table once with `single=True` and the box fill of 0029 together, and make the cache from that table. Do not rely on the swap in `predict.py`, where the two exclude each other.
4. Mask the doubled seconds in the fit (17423 s, 0.13%) and keep them as a check: predicted from repaired inputs, they should match the rest of each observation.
5. Mask frozen housekeeping in the fit (shield rate, hardware and dead-time counters). 107 alone has 4765 s.
6. Run the same recognition in the product's reader and flag the seconds, and in the sealed pipeline, which should log only the number of doubled seconds per run.
7. Do not count 0030 as a gain of the model in any summary: it removes four bad truths.

## Could not check

- The event files themselves (pairs with identical time stamp and channel) are not on this machine.
- Whether the official pipeline removes the copies.
- The exposures adjacent in time to 107, 108 and 109, which are not in the development set.
- Whether any sealed observation has the state at another date.
- Box-to-box spectral ratios drift by 1–5% with orbit conditions, so they could not test the shape of the corrected spectra better than that.
- Corrected seconds lie 0.3–1.2% below the rest of their observation in three of the four. This is partly the thinning bias and is not separable from the model's own scatter along the orbit.

Notes: nothing in the repository, the data, the roots or the runs was changed, and the sealed directory was not touched. One of my commands left two idle interpreter processes waiting on input; I stopped them. Scripts and logs are in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic30` (`four`, `edges`, `loss`, `census`, `score`, `inputs`, `last`, each as `.py` and `.log`; `fin.py`, `light.py`, `hk1.py`, `look.py` printed only).

no reason found to doubt the acceptance; the open defect (thinning rule) is settled by remaking the rows of the four with plain halves, where the chi2 of P0601293117 should fall from 196.6 to about 156 with every other record unchanged.
