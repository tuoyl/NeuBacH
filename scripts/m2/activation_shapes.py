"""The spectra of activation components of a fitted structured model, for the error model (neubach.models.nuisance.EXTRA).

    python -I scripts/m2/activation_shapes.py <fits dir> <out.npz> [states, default 19d,86d,1y] [tag of the fit, default all]

Writes ``names`` ("activation <state>") and ``rate`` [state, bin]: softplus of the weights of the fit <tag> (mean over its
seeds <tag>_s*), counts per second per unit of the normalised state. The amplitudes of these components follow the dose
history, which is modelled and not measured before 2019 and noisy at short ranges after: where the prediction of an
observation is off through its activation, it is off in these spectra. With the variable set to this file the error
model takes them as shapes next to level, slope, gain and lines, and a source is fitted with them as nuisances.
"""
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    fits, out = Path(sys.argv[1]), sys.argv[2]
    which = (sys.argv[3] if len(sys.argv) > 3 else "19d,86d,1y").split(",")
    tag = sys.argv[4] if len(sys.argv) > 4 else "all"
    dirs = [fits / tag] + sorted(fits.glob(f"{tag}_s*"))
    w, states = [], None
    for d in dirs:
        s = torch.load(d / "model.pt", weights_only=False)
        w.append(torch.nn.functional.softplus(s["state"]["w"]).cpu().numpy())
        import json
        log = json.load(open(d / "log.json"))
        states = log.get("states", states)
        cache = Path(str((log.get("args") or log).get("cache", "")))
        if not states and (cache / "names.json").is_file():      # the names of the states are those of the cache of the fit
            states = json.load(open(cache / "names.json"))["states"]
    w = np.mean(w, axis=0)
    names = states if states else ["0.6h", "3h", "19h", "6d", "19d", "86d", "1y"][:len(w)]
    rate = np.stack([w[names.index(s)] for s in which])
    np.savez(out, names=np.array([f"activation {s}" for s in which]), rate=rate, fits=str(fits), seeds=len(dirs))
    for s, r in zip(which, rate):
        print(f"activation {s}: {r.sum():.2f} counts/s over the {len(r)} bins, {len(dirs)} fits")


if __name__ == "__main__":
    main()
