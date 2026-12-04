**Verdict: holds, with conditions.** For the purpose "put the fill into the inputs of the unified model" I found no way in which the fill is wrong, leaked or tuned. Two things in the write-up do not hold, and the fill is not yet built where the unified model needs it. The gate's reject stands; nothing here argues with it.

Sources: [S] `scorecard.json` / `verdict.json` of `D:/NeuBacH/runs/0029-csi-box-fill` and `D:/NeuBacH/runs/0025-fixed-length-reference`; [E] the evaluator's report; [L] the implementer's scratch logs; [C] computed by me from the reduced files, the prediction files of the two roots, the cache and the gain tables. I ran no fit, no scorecard, no gate, did not touch `sealed`, and wrote only into `skeptic29`.

## What does not hold in the write-up

**1. "The NaI counts of detectors 12-17 are 6-12% high in that state" is not supported.** [C]
- In the good time, box 12-17 over boxes 0-11 at 26-100 keV is 3.46% above the eight neighbours (five 0.397-0.405, neighbours 0.384-0.391).
- By band the excess is +5.4, +2.7, +4.0, +1.1, +2.3, +3.9, +4.3% (27-35 ... 154-258 keV). On the summed counts that is about +1.0 point at 26-100 keV, and it does not have the band pattern of the residual.
- An excess of that size occurs in ordinary data:
  - Over 129 ordinary far observations the ratio spans 0.377-0.407 (sd 1.5%); the five sit at the 92nd percentile.
  - 2 of 27 ordinary batch means are at or above the five's mean.
  - P0701293011 (2024-10-24, CsI working) shows the same per-detector pattern: detectors 14, 15 +5.9 / +5.8%, 16 +3.2%, 11 +3.5%, against +4.9 / +5.2 / +5.1 / +3.1% in the five.
- Among ordinary observations the ratio does not go with the residual (detrended slope -0.02 points per %).
- At the onset of the two short episodes the NaI of the box does not step: +0.6% (sd of the windows before 1.7%) in P0501293008, +0.2% in P0501293081 (my estimate of the counting error 0.6%).
- What does step with the state, in the five and at both onsets:

| Quantity of box 12-17 | Five vs ordinary | Onset P0501293008 / P0501293081 |
|---|---|---|
| `event_type1` | -2.5% (ordinary sd 0.28%) | -2.7% / about -4% |
| `glitch` | -72% | -72% / -68% |
| live time | +0.2% | +0.4% / +0.3% |
| `short_pw` | +6% (95th percentile of ordinary) | +7% / rising |

- Caveat: against observations of the same sky field within 120 days, the five are higher in all 12 comparisons. A real excess of 2-3% that develops over hours is not excluded.
- Consequence: there is no ground to treat the NaI targets of these seconds as faulty.

**2. The level and band offsets after the fill are inside ordinary batch scatter.** [S]
- Scale: a batch's mean minus the mean of its two adjacent batches, over 25 ordinary batches of the far suite.

| Five minus adjacent batches | trees | product |
|---|---|---|
| 26-100 keV level | +1.30 (1.8 sd) | +0.61 (0.8 sd) |
| 102-154 keV relative to level | +1.06 (2.2 sd) | +0.54 (1.3 sd) |
| 73-102 keV relative to level | +0.64 (1.3 sd) | +0.28 (0.6 sd) |

- The fill is not the cause; see the shares below. The largest candidate, band 8, would move its own input by 0.55%.

## What I checked on the fill

**Arithmetic.** [C] The CsI total in `csi_fill.parquet` for P0601293118 equals my recomputation (boxes 0-11 divided by 1 - 0.2915, running mean) to 3e-5 on all 13,691 silent seconds. My per-second sums reproduce the scorecard residuals of the five (-1.37, -1.23, -0.98, -1.91, -1.35).

**Shares between exposures.** [C] 940 exposures (718 blank, 222 Crab), shares from the five before in the same directory:

| Box declared silent | Error of the filled CsI total, sd | Largest |
|---|---|---|
| 0-5 | 0.43% | 1.98% |
| 6-11 | 0.39% | 1.58% |
| 12-17 | 0.34% | 1.20% |

- No trend with year (0.23-0.50%); the same on the Crab (0.26-0.44%).
- With the sensitivity of the fits (0.38 points per % in the implementer's injection; 0.40 in the 0027 review) this is 0.13-0.17% in the level, worst about 0.8%.

**Shares inside an orbit.** [C] 47,351 pieces of 256 s:
- Scatter around the exposure's own share is 0.42-0.52% (counting noise 0.06%).
- The mean dependence on rigidity is at most 0.1% (box 12-17: +0.04% below 4 GV, -0.03% above 12 GV). On time since the SAA, latitude and elevation it is below 0.1%.
- Good time against added time differs by less than 0.1%.
- A constant share per band is good enough.

**Band shares.** [C] 101 exposures:
- Bands 0-7 of box 12-17 are 0.290-0.294; the filled band scatters by 0.2-0.3% locally.
- The 0.332 of band 8 is real, not a fill bias. Since 2020 box 6-11 has lost share in that band (0.354 to 0.294), and boxes 12-17 and 0-5 gained (0.294 to 0.332-0.336; 0.351 to 0.374). The causal share follows it: 0.3316 used, 0.3353 after the episode.
- Total share after the episode is 0.2923 against 0.2915 used, i.e. -0.11% on the filled total.

**The two working boxes in the five are normal.** [C] CsI box 0-5 over box 6-11 is 0.992-1.014 (others 0.971-1.018); CsI over other events is 8.07-8.44 (others 7.96-8.85).

**Injection, extended.** [C] I reused `csi_inject.py`; the Crab run used the gain table built as `neubach.products.background.table` builds it, which reproduces the cache to 0.1-2%.

| Set | Level error by box (0-5 / 6-11 / 12-17) | Worst | Light curve sd, 256 s |
|---|---|---|---|
| 22 Crab exposures (2023-12, 2024-09) | +0.05 ± 0.17 / +0.05 ± 0.15 / -0.08 ± 0.23% | 0.65% | 0.20-0.23% (max 1.8%) |
| 3 blank sky (2019, 2020, 2021) | within ±0.5% | 0.50% | 0.11-0.45% |

- Shape rms on the Crab is 0.10-0.17%; unfilled the level is -16 to -19%.
- The "three times larger scatter" for the other boxes was the sample of eight: on the Crab, box 12-17 is the least precise.
- A future episode in another box would be filled about as well.

**Inside the five.** [C] Good time, 128 s bins, level freed: scatter beyond counting noise is 0.00-0.56% after the fill (0.26-0.68% unfilled), against 0.0-1.97% in 13 ordinary neighbours.

## Recognition, over all 983 exposures (13.08 million all-on seconds) [C]

- **Hits.** The seven named exposures, plus one single second in P0501293037 (not all-on, no effect). None on the 254 Crab exposures.
- **Margin.** A silent box has 0.004-0.023 of the median ratio. The lowest ordinary box-second is 0.78. 27 seconds lie between 0.5 and 0.8, all at edges. The threshold 0.5 is not at an edge.
- **Duplicated events.** The four exposures are not taken for silent (0.87-1.26).
- **Short episodes.** Only 10 and 9 good seconds are truly silent in P0501293008 / P0501293081. The 137 / 136 rewritten good seconds are the 256 s means reaching into them.
- **Not seen, by construction.**
  - Two silent boxes: the median is then a silent box. No case exists.
  - A silent box whose blind detector 16 is off while the science detectors are on: the box counts as off, the seconds are used unfilled. No case exists.
- **A box that counts as on but delivers no events at all:** 901 s in 35 exposures, 437 usable, 3 good; 7,289 usable seconds lie within 128 s of one. The fill rightly does nothing, but nothing else removes them either.
- **A box that loses part of all its events:** P0101293136 and P0101293137 (2018-12-07), 1,359 and 364 s. `box_odd` flags them; they are neither filled nor masked.

## The six checks

1. **Leak: not found.** The fitted numbers are 38 independent shares per episode, from at most 15,000 s of five earlier exposures (1.1-3.8 million counts per clean band per exposure), plus two recognition constants. None uses NaI counts or the scored observation.
2. **Forced: found for the explanation only** (items 1 and 2 above). The other movements follow the mechanism:
   - the 24 bias metrics are arithmetic (the 133 others average -1.093 in both cards [S]);
   - all far light-curve metrics improve (`blank_far.product.lc_sigma_added` 2.004 to 1.203 [S]).
3. **One episode: found.** Without the five, the plain scatter is 1.349 in both cards (trees) and 1.030 / 1.031 (product) [S]. The fill has never acted on a source or, beyond 10 good seconds, inside the training.
4. **Tuned: not found for the constants; found for the record.**
   - Three variants ran in the 15 minutes before registration [L] and are not in the card: recognition 29 hits then 7; share 0.2834 then 0.2915.
   - Both changes have independent reasons. I confirm 0.2915: neighbouring exposures give 0.2898-0.2934.
   - This is the seventh judgment on the same 138 observations.
5. **Scope: found.**
   - The fill exists only as a swap in `predict.py --csi-fill`. `build_table` and `neubach.products.background.table` call `load_exposure` without shares, so neither a training table nor a user's observation gets it.
   - `csi_fill.py` was given the blank-sky gain table for the Crab directories. That table has no Crab exposure, so a hit there would have stopped the build ("only 0 exposures before it", reproduced).
   - `--csi-fill` and `--rows` (0030) exclude each other.
   - The product records nothing: flags 4,4,4,3,4 become 2,2,2,1,4, and `outside_training` 1,1,1,1,0 becomes at most 0.011 [S].
6. **Errors: not found.** `blank_far.product.chi2_dof` 3.746 to 3.595, `lc_z_added` 1.606 to 1.173 [S]. The five's product chi2 sit at the 87th, 28th, 68th, 82nd and 69th percentile of the others [E]. The fill's own uncertainty (about 0.15%) is not in the stated errors and is small.

## Scoring

- The two targets cannot tell the fill from deleting the five: deletion gives 1.349 / 1.031, the fill 1.315 / 1.011, the common scale of 0027 1.323 / 1.015 [S].
- What distinguishes the fill is the per-observation shape and the injection.
- In the all-data tree root the five are in folds 2, 2, 2, 2, 0 [C]. A cross-predicted model without the fill sees the state in training, so "fill against no fill" on cross-predictions understates the fill.

## Conditions

1. **Training.** Keep the seven exposures in the fit with filled inputs; there is no evidence against their targets. Not fixed by the fill: `self_short` of the box is +6% (about +1.5% on the science sum).
2. **Masks.** Take out of fit and product the seconds where a box that counts as on delivers no events, and the `box_odd` seconds that are neither silent nor duplicated.
3. **Build.** Put the fill into `build_table` and `neubach.products.background.table`, with shares from a stored causal table by date rather than "five exposures before in the same directory". A user has one observation, and the sealed directory is separate. Show it equals `csi_fill.parquet` on the seven exposures and changes no other second.
4. **Share sources.** Leave out exposures with duplicated events: P0601293107 gives 0.2963 against 0.2920 around it, even with `box_odd` excluded.
5. **Recognition.** Add an absolute criterion so that two silent boxes are seen: the lowest ordinary ratio of CsI to other events over 16 s is 1.35, a silent box is at most 0.20. Define "box on" without the blind detector.
6. **Product.** Write a flag and the number of filled seconds into the check file.
7. **Judging.** Put the five in one fold, or judge them forward with a cut before 2024-08-29. Compare against the same model with those seconds masked, not against unfilled inputs.

## Could not check

- Whether sealed observations contain silent-box seconds, and whether the sealed build would fill them.
- The product in the added time second by second: raw predictions there are not judgeable (particle events), only the product's light-curve metrics.
- That the calibration changes of 1e-3 come from the 138 rows of P0501293008 (not recomputed).
- A slow NaI change during the state; a source brighter than the Crab; a single silent detector; two silent boxes.

## Files

Scripts and tables are in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic29`:
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic29\scan.py` and `scan_exps.parquet`, `scan_runs.parquet`, `scan_pieces.parquet` there (recognition census, shares of the total)
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic29\nai_box.py`, `det_census.py`, `onset.py` (NaI per box and detector, onset test)
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic29\band_shares.py`, `batches.py`, `lc_good.py`, `noevents.py`, `arith.py`
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic29\inj\inject_crab.parquet` and `inject_early.parquet` (injection)

no reason found to doubt taking the fill into the inputs; doubt: its explanation of the remaining offset is wrong and it is not yet built into the table or the product — settled by condition 3 followed by condition 7.
