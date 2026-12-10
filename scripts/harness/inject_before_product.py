"""A source injected BEFORE the product is made (framework item H25, reading R-d of mentor review 10).

    python -I scripts/harness/inject_before_product.py [--config harness/baseline.json] [--work E:/NeuBacH/readings/h25_1]
           [--out out/harness/inject_before_product] [--only <configuration> ...] [--collect]

Why. The injection of the scorecard adds the source to the spectrum after the product was written, so it cannot pass
through anything the product reads from the science detectors themselves: the tie to 154 - 258 keV (modes "changes"
and "level"), the occultation correction, the aperture monitor. With Crab out of the gate (rules version 5) nothing
else can see such a path, and every candidate of line L9 (the level of an observation) is one.

What. The cross-predicted blank-sky seconds of suite ``blank`` of the baseline configuration; of its observations the
scorecard of the baseline run counts as unflagged (case ``product``), every ``EVERY``-th in order of start. To the
observed counts of every second and every one of the 39 bins Poisson counts of a point source are added:

    expected = live time of the second  x  (photon spectrum folded through the summed response of the scorecard)

and nothing in the seconds in which the Earth is in front of the target (``elv <= IN_VIEW_ELV``; the occultation
correction of the product reads ``elv < -3``, the usable time ``elv > 10``). The two wide detectors are among the 17:
their low-energy counts (``wide_lo``, read by the aperture monitor) get a binomial share 2/17 of the injected counts
of the monitor's bins. Then the products are made as the scorecard makes them (``BLANK_CASES``):

    product         usable time, tie "changes", occultation correction     (the default product)
    product_level   usable time, tie "level",   occultation correction

Sources (photon index, e-folding energy): a Crab-like power law (2.1), a hard one (1.5) and a cut-off one (1.5,
20 keV), each at 10 and 100 mCrab, where x mCrab is the total count rate in the 39 bins of x thousandths of the
canonical Crab of the scorecard (the convention of its injection). And no source at all, the control: it has to give
back the per-observation residuals of the scorecard.

Measured per observation, in 26 - 100 and 100 - 150 keV: recovered = observed - background of the product, against the
counts that were injected into the seconds the product kept (observed with the source - observed of the control when
the two kept the same seconds, else expected rate x exposure; the number of such observations is given).

Thresholds, written before the script was run:

    safe     the level tie is safe for a source class if the median over the observations of
             (recovered - injected) / injected in 26 - 100 keV is within +-SAFE_REL (5 %)
             AND the same difference is within +-SAFE_BKG (0.2 %) of the background rate there
    useful   the scatter over the observations of the recovered rate (counts/s) is smaller with the level tie
             than with "changes"

Both are given for every source and both cases, with the bias in per cent of the background; and, as the clean measure
of what the source does to the background, the paired bias: -(background with the source - background of the control).

Limits. The predictions themselves are not made again: an input of the model that read the science detectors would not
see the injected source here. Product directories are new ones under ``--work``; a configuration that is there with
its DONE file is not made again.
"""

from __future__ import annotations

import argparse
import json
import time as clock
import warnings
from pathlib import Path

import numpy as np

from neubach.data import dataset as D
from neubach.eval import scorecard as SC
from neubach.eval import source as SRC
from neubach.products import aperture as AP
from neubach.products import background as PB
from neubach.products import response as R

SOURCES = {"crab-like": (2.1, None), "hard": (1.5, None), "cut-off": (1.5, 20.0)}      # photon index, e-folding energy (keV)
FLUXES = (10.0, 100.0)                                                                # mCrab (count rate of the 39 bins)
CASES = ("product", "product_level")
EVERY = 3                    # every third unflagged observation of the suite, in order of start
IN_VIEW_ELV = 0.0            # degrees: above it the target is in view
SAFE_REL, SAFE_BKG = 0.05, 0.002
SEED = 20261210
BASELINE_RUN = Path("D:/NeuBacH/runs/0052-unified-against-trees")
BANDS = {"26-100": PB.BANDS["26-100"], "100-150": PB.BANDS["100-150"], "154-258": PB.BANDS["150-258"]}


def spectrum(edges: np.ndarray, index: float, fold: float | None) -> np.ndarray:
    """Photons / cm2 / s per energy bin of E^-index (x exp(-E / fold)), norm 1 at 1 keV."""
    f = R.powerlaw(edges, 1.0, index)
    return f if fold is None else f * np.exp(-np.sqrt(edges[:-1] * edges[1:]) / fold)


def rates(rsp) -> dict:
    """Counts / s in the 39 bins of every source at 1 mCrab (same total count rate as a thousandth of the canonical Crab)."""
    energy, resp = rsp
    crab = 1e-3 * (R.powerlaw(energy, *SRC.CANONICAL) @ resp).sum()
    out = {}
    for name, (index, fold) in SOURCES.items():
        r = spectrum(energy, index, fold) @ resp
        out[name] = r * crab / r.sum()
    return out


def chosen(run: Path) -> list:
    rows = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))["suites"]["blank"]["cases"]["product"]["observations"]
    rows = sorted((r for r in rows if not r["flags"]), key=lambda r: r["start"])
    return [r["obsid"] for r in rows[::EVERY]]


def configurations() -> list:
    return [("control", None, 0.0)] + [(f"{name}_{flux:.0f}", name, flux) for name in SOURCES for flux in FLUXES]


def make(a) -> None:
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    suite, root = cfg["suites"]["blank"], Path(cfg["model_root"])
    rsp = R.summed_response(Path(cfg["caldb"]))
    unit = rates(rsp)
    obsids = chosen(BASELINE_RUN)
    todo = [c for c in configurations() if (not a.only or c[0] in a.only) and not (a.work / c[0] / "DONE").exists()]
    if not todo:
        print("nothing to make")
        return
    t0 = clock.time()
    pred = SC.blank_table(suite)
    base = pred[np.isin(pred.obsid.to_numpy(), obsids)].reset_index(drop=True)
    del pred
    print(f"{len(obsids)} observations, {len(base)} s, table read in {clock.time() - t0:.0f} s", flush=True)
    s0, w0 = base[PB.S].to_numpy(float), base.wide_lo.to_numpy(float)
    live = np.nan_to_num(base.live.to_numpy(float))
    view = (base.elv.to_numpy(float) > IN_VIEW_ELV) & np.isfinite(s0[:, 0])
    ap_file = root / "models_live" / "aperture.json"
    lo = slice(*AP.load(ap_file)["bins"]) if ap_file.exists() else slice(0, 21)
    share = 2.0 / len(D.SCIENCE_DET)
    for k, (label, name, flux) in enumerate(configurations()):
        if (label, name, flux) not in todo:
            continue
        t0 = clock.time()
        rng = np.random.default_rng(SEED + k)                     # one draw per configuration, the same for both cases
        if name is None:
            base[PB.S], base["wide_lo"] = s0, w0
        else:
            counts = rng.poisson(np.outer(live * view, flux * unit[name])).astype(float)
            base[PB.S] = s0 + counts
            base["wide_lo"] = w0 + rng.binomial(counts[:, lo].sum(1).astype(np.int64), share)
            del counts
        for case in CASES:
            directory = a.work / label / case
            if directory.exists() and any(directory.iterdir()):
                raise SystemExit(f"{directory} holds files of an unfinished run: give a new --work")
            SC.run_products(base, root, directory, None, SC.BLANK_CASES[case])
        (a.work / label / "DONE").write_text(json.dumps({"observations": obsids, "source": name, "mCrab": flux, "seed": SEED + k}), encoding="utf-8")
        print(f"{label}: {clock.time() - t0:.0f} s", flush=True)


def read(directory: Path, obsids) -> dict:
    out = {"o": [], "b": [], "exposure": [], "have": []}
    for o in obsids:
        f = directory / f"{o}_he_bkg.pha"
        out["have"].append(f.exists())
        if f.exists():
            p = PB.read(f)
            out["o"].append(p["observed"]), out["b"].append(p["background"]), out["exposure"].append(p["exposure"])
        else:
            out["o"].append(np.full(len(PB.S), np.nan)), out["b"].append(np.full(len(PB.S), np.nan)), out["exposure"].append(np.nan)
    return {k: np.array(v) for k, v in out.items()}


def collect(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    ours, off, grey = "#0D59A7", "#ED7D31", "#9CA3AF"
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    unit = rates(R.summed_response(Path(cfg["caldb"])))
    obsids = json.loads((a.work / "control" / "DONE").read_text(encoding="utf-8"))["observations"]
    control = {case: read(a.work / "control" / case, obsids) for case in CASES}
    card = json.loads((BASELINE_RUN / "scorecard.json").read_text(encoding="utf-8"))["suites"]["blank"]["cases"]
    num = {"observations": len(obsids), "rule": f"every {EVERY}th unflagged observation of suite blank of {BASELINE_RUN.name}, in order of start",
           "thresholds": {"safe_relative": SAFE_REL, "safe_of_background": SAFE_BKG}, "seed": SEED, "model_root": cfg["model_root"],
           "mCrab": "total count rate of the 39 bins of a thousandth of the canonical Crab", "control": {}, "sources": {}}
    for case in CASES:
        c = control[case]
        ref = {r["obsid"]: r["residual"]["26-100"] for r in card[case]["observations"]}
        here = c["o"][:, BANDS["26-100"]].sum(1) / c["b"][:, BANDS["26-100"]].sum(1) - 1
        there = np.array([ref.get(o, np.nan) for o in obsids])
        num["control"][case] = {"with_a_product": int(c["have"].sum()),
                                "largest_difference_to_the_scorecard_26-100": float(np.nanmax(np.abs(here - there))),
                                "level_sd_26-100_percent": float(100 * np.nanstd(here, ddof=1)),
                                "background_rate": {b: float(np.nanmedian(c["b"][:, w].sum(1) / c["exposure"])) for b, w in BANDS.items()}}
    fig, ax = plt.subplots(len(SOURCES), len(FLUXES), figsize=(13.2, 9.0), sharex=True, gridspec_kw={"hspace": 0.28, "wspace": 0.14})
    for i, name in enumerate(SOURCES):
        for j, flux in enumerate(FLUXES):
            label = f"{name}_{flux:.0f}"
            if not (a.work / label / "DONE").exists():
                continue
            entry = {"injected_rate": {b: float(flux * unit[name][w].sum()) for b, w in BANDS.items()}, "cases": {}}
            for case, colour in zip(CASES, (ours, off)):
                c, s = control[case], read(a.work / label / case, obsids)
                same = np.abs(s["exposure"] - c["exposure"]) <= 1e-6 * c["exposure"]
                ok = c["have"] & s["have"]
                r = {"observations": int(ok.sum()), "kept_other_seconds_than_the_control": int((ok & ~same).sum())}
                for band, w in BANDS.items():
                    expected = flux * unit[name][w].sum() * s["exposure"]
                    injected = np.where(same, s["o"][:, w].sum(1) - c["o"][:, w].sum(1), expected)
                    recovered = s["o"][:, w].sum(1) - s["b"][:, w].sum(1)
                    rel = (recovered - injected)[ok] / np.maximum(injected[ok], 1e-9)
                    of_bkg = (recovered - injected)[ok] / s["b"][:, w].sum(1)[ok]
                    paired = -(s["b"][:, w].sum(1) - c["b"][:, w].sum(1))[ok]
                    rate = (recovered / s["exposure"])[ok]
                    r[band] = {"median_relative_bias": float(np.median(rel)), "median_bias_of_background": float(np.median(of_bkg)),
                               "scatter_of_recovered_rate": float(rate.std(ddof=1)), "scatter_relative_to_injected": float(rate.std(ddof=1) / max(flux * unit[name][w].sum(), 1e-12)),
                               "paired_bias_relative_to_injected": float(np.median(paired / np.maximum(injected[ok], 1e-9))),
                               "paired_bias_of_background": float(np.median(paired / c["b"][:, w].sum(1)[ok]))}
                    if band == "26-100":
                        ax[i, j].plot(np.flatnonzero(ok), 1 + rel, "o", ms=3.5, color=colour,
                                      label=f"{'默认产品（changes）' if case == 'product' else '高能段定水平（level）'}：中位数 {100 * np.median(rel):+.1f}%，弥散 {100 * rel.std(ddof=1):.1f}%")
                low = r["26-100"]
                r["safe"] = bool(abs(low["median_relative_bias"]) <= SAFE_REL and abs(low["median_bias_of_background"]) <= SAFE_BKG)
                entry["cases"][case] = r
            entry["useful"] = bool(entry["cases"]["product_level"]["26-100"]["scatter_of_recovered_rate"] < entry["cases"]["product"]["26-100"]["scatter_of_recovered_rate"])
            num["sources"][label] = entry
            ax[i, j].axhline(1, color="#16A34A", lw=0.9)
            ax[i, j].axhspan(1 - SAFE_REL, 1 + SAFE_REL, color=grey, alpha=0.18, lw=0)
            ax[i, j].set_title(f"{name}，{flux:.0f} mCrab（26–100 keV 注入 {entry['injected_rate']['26-100']:.2f} c/s，154–258 keV {entry['injected_rate']['154-258']:.3f} c/s）", fontsize=9.5, loc="left")
            ax[i, j].legend(fontsize=8.5, loc="best")
            ax[i, j].grid(color="#E5E7EB", lw=0.6)
            ax[i, j].set_axisbelow(True)
            if j == 0:
                ax[i, j].set_ylabel("26–100 keV 找回/注入")
            if i == len(SOURCES) - 1:
                ax[i, j].set_xlabel("观测（按开始时间排序）")
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "recovered.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (a.out / "readings.json").write_text(json.dumps(num, indent=1, ensure_ascii=False), encoding="utf-8")
    print("control", json.dumps(num["control"]))
    for label, e in num["sources"].items():
        for case, r in e["cases"].items():
            for band in ("26-100", "100-150"):
                print(label, case, band, {k: round(v, 4) for k, v in r[band].items()}, "safe" if r["safe"] else "not safe", "| useful" if e["useful"] else "| not useful",
                      "| other seconds:", r["kept_other_seconds_than_the_control"])
    print("written", a.out / "readings.json", a.out / "recovered.png")


def main() -> None:
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("harness/baseline.json"))
    ap.add_argument("--work", type=Path, default=Path("E:/NeuBacH/readings/h25_1"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/inject_before_product"))
    ap.add_argument("--only", nargs="*", help="configurations to make in this call (control, crab-like_10, ...)")
    ap.add_argument("--collect", action="store_true", help="read the products and write the numbers and the figure")
    a = ap.parse_args()
    if a.collect:
        collect(a)
    else:
        make(a)


if __name__ == "__main__":
    main()
