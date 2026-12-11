"""The two supplementary checks of the source pass (mentor review 13): the option on blank sky, and identical inputs.

    python -I scripts/harness/source_pass_checks.py      (reads E:/NeuBacH/src_all and the baseline Crab predictions)

Writes out/harness/source_pass/checks.json. Run on 2026-12-11 from the scratch directory; committed afterwards unchanged
but for this text (mentor review 14).
"""
import numpy as np, pandas as pd, json
P = [f'p_{i:02d}' for i in range(39)]
B = {'26-100': slice(0, 21), '102-154': slice(21, 30), '154-258': slice(30, 39)}
A = 'E:/NeuBacH/src_all'
out = {'blank': {}, 'identical_inputs': {}}
for o in open(A + '/ids_blank.txt').read().split():
    f = pd.read_parquet(f'{A}/blank/{o}/predictions.parquet', columns=['time'] + P); s = pd.read_parquet(f'{A}/blank/{o}/predictions_source.parquet', columns=['time'] + P)
    ok = np.isfinite(f.p_00.to_numpy()) & np.isfinite(s.p_00.to_numpy())
    out['blank'][o] = {k: float(100 * (s[P[sl]].to_numpy(float)[ok].sum() / f[P[sl]].to_numpy(float)[ok].sum() - 1)) for k, sl in B.items()}
    print(o, 'second pass / first - 1 (%):', {k: round(v, 4) for k, v in out['blank'][o].items()})
o = 'P0302290001'
cols = ['time', 'obsid'] + P
bu = pd.read_parquet(A + '/baseline_uncorrected/predictions.parquet', columns=cols); bu = bu[bu.obsid == o]
bc = pd.read_parquet('E:/NeuBacH/crab_m2allm1/predictions.parquet', columns=cols); bc = bc[bc.obsid == o]
d1 = pd.read_parquet(f'{A}/crab/{o}/predictions.parquet', columns=cols); d2 = pd.read_parquet(f'{A}/crab/{o}/predictions_source.parquet', columns=cols)
m = bu.merge(bc, on=['time', 'obsid'], suffixes=('_bu', '_bc')).merge(d1.rename(columns={c: c + '_d1' for c in P}), on=['time', 'obsid']).merge(d2.rename(columns={c: c + '_d2' for c in P}), on=['time', 'obsid'])
for k, sl in B.items():
    g = {t: m[[c + '_' + t for c in P[sl]]].to_numpy(float).sum(1) for t in ('bu', 'bc', 'd1', 'd2')}
    ok = np.all([np.isfinite(v) for v in g.values()], axis=0)
    first, second = g['d1'][ok] / g['bu'][ok] - 1, g['d2'][ok] / g['bc'][ok] - 1
    corr_b, corr_d = g['bc'][ok] / g['bu'][ok] - 1, g['d2'][ok] / g['d1'][ok] - 1
    w = int(np.argmax(np.abs(second)))
    r = {'seconds': int(ok.sum()), 'first_pass_vs_baseline_uncorrected_rms': float(100 * np.sqrt(np.mean(first ** 2))), 'second_pass_vs_baseline_rms': float(100 * np.sqrt(np.mean(second ** 2))),
         'difference_of_the_two_rms': float(100 * np.sqrt(np.mean((second - first) ** 2))), 'correlation': float(np.corrcoef(first, second)[0, 1]),
         'worst_second': {'time': int(m.time.to_numpy()[ok][w]), 'second_pass': float(100 * second[w]), 'first_pass': float(100 * first[w])},
         'correction_baseline_mean': float(100 * (g['bc'][ok].sum() / g['bu'][ok].sum() - 1)), 'correction_delivery_mean': float(100 * (g['d2'][ok].sum() / g['d1'][ok].sum() - 1)),
         'correction_difference_rms': float(100 * np.sqrt(np.mean((corr_d - corr_b) ** 2)))}
    out['identical_inputs'][k] = r
    print(k, json.dumps(r))
import pathlib
pathlib.Path('out/harness/source_pass/checks.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
