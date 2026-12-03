"""A blank-sky suite of a scorecard configuration through the steps of the product layer, on every k-th observation:
which step changes the chi2 of the spectra against the error model (diagnosis after experiment 0014).

    python -I -X utf8 scripts/physics_study/blank_stages.py <config.json> <suite> <out dir> [k (6)]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from neubach.eval import scorecard as SC

CASES = {"good": ("good", "off", False, False), "usable": ("usable", "off", False, False), "usable, tied": ("usable", "changes", False, False),
         "good, occulted": ("good", "off", False, True), "usable, occulted": ("usable", "off", False, True), "usable, tied, occulted": ("usable", "changes", False, True)}


def main():
    warnings.simplefilter("ignore")
    cfg, name, out = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], Path(sys.argv[3])
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    root = Path(cfg["model_root"])
    pred = SC.blank_table(cfg["suites"][name], k)
    result = {}
    for case, spec in CASES.items():
        d = out / case.replace(", ", "_")
        summary = SC.run_products(pred, root, d, None, spec)
        r = SC.read_blank(d, list(summary.obsid))
        lo = slice(0, 21)
        res = r["o"][:, lo].sum(1) / r["b"][:, lo].sum(1) - 1
        line = r["o"][:, 13:16].sum(1) / r["b"][:, 13:16].sum(1) - 1
        result[case] = {"line": line.tolist(), "obsid": list(summary.obsid), "chi2": r["chi2"].tolist(), "residual": res.tolist(), "applied": r["applied"].tolist()}
        print(f"{case:24s} n {len(res):3d}  chi2 mean {r['chi2'].mean():6.1f} median {np.median(r['chi2']):5.1f}, above 80: {int((r['chi2'] > 80).sum()):2d};  "
              f"26-100 keV: mean {100 * res.mean():+.2f}%, rms {100 * res.std():.2f}%;  64-73 keV: mean {100 * line.mean():+.2f}%, rms {100 * line.std():.2f}%, "
              f"beyond counting noise {SC.sigma_sys(line, np.sqrt(r['o'][:, 13:16].sum(1)) / r['b'][:, 13:16].sum(1)) * 100:.2f}%", flush=True)
    json.dump(result, open(out / "stages.json", "w"), indent=1)


if __name__ == "__main__":
    main()
