"""The only way a scorecard or a verdict of the sealed suites is read: summary rows, never the per-observation part.

    python -I scripts/harness/sealed_read.py card <run dir> [<run dir> ...]          the metrics of the sealed suites, side by side
    python -I scripts/harness/sealed_read.py pair <verdict.json> [--out <json>]      a verdict of the gate on two sealed runs
    python -I scripts/harness/sealed_read.py batch <candidate run> <baseline run> <suite> [--out <json>] [--rows]
                                                                                     rule A of card 0057: the combined gain above 73 keV

scorecard.json holds per-observation rows under "suites" (obsid, chi2, residual per band); a sealed run is read for its
summary numbers only (docs/harness.md; mentor's fifth review, 2026-12-10), so this script reads "metrics" and nothing
else of a scorecard, and of a verdict the lists and the rows of the sealed suites.

pair prints the verdict, its reasons, the guarded rows that are worse and the rows that are better, and for the three
main rows of the default product on each suite (sigma_26-100, chi2_dof, sigma_64-73) the paired difference with its
error and the smallest worsening the gate could have flagged (the larger of the slack and 2.33 paired errors, for
share_worse 0.99): "not flagged" is not "not worse" below that.

batch (mentor review 25) is the one place where per-observation rows of a sealed scorecard are used, and nothing of them
is printed or written: G = the mean over 73-102, 102-154 and 154-258 keV of |bias of the baseline| - |bias of the
candidate| in the default product (per cent; positive = the candidate is nearer to zero), its error by resampling
batches of observations (starts chained within one day, the scorecard's rule) and by resampling observations, both arms
with the same draw, 2000 draws, and the two ratios; the numbers of observations and batches. --rows (refused on a suite
whose name starts with "sealed_") adds, for the named rows of the card, the difference candidate - baseline with the
same two errors: the widths of the controls are set from it on development runs.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAIN = ("sigma_26-100", "chi2_dof", "sigma_64-73")


PREFIX = "sealed_"                 # --prefix <text>: other suites, to try the script on development runs


def sealed(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k.startswith(PREFIX)}


def card(runs):
    cards = [sealed(json.load(open(Path(r) / "scorecard.json"))["metrics"]) for r in runs]
    print("runs:", *runs)
    for k in cards[0]:
        cells = []
        for c in cards:
            m = c.get(k)
            cells.append("-" if m is None or m.get("value") is None else f"{m['value']:.4g}" + (f" +/- {m['se']:.2g}" if m.get("se") else "") + (f" (n {m['n']})" if m.get("n") else ""))
        print(f"{k:55s} " + "   ".join(f"{c:28s}" for c in cells))


def pair(verdict_file, out=None):
    v = json.load(open(verdict_file))
    rules = json.load(open(REPO / "harness" / "rules.json"))
    rows = sealed(v["metrics"])
    res = {"verdict": v["verdict"], "errors": v["errors"], "reasons": v["reasons"], "worse": [k for k in v["worse"] if k.startswith(PREFIX)],
           "better": [k for k in v["better"] if k.startswith(PREFIX)], "main": {}, "rows": {}}
    for k, r in rows.items():
        res["rows"][k] = {x: r.get(x) for x in ("candidate", "baseline", "worse_by", "se", "share_worse", "share_better", "paired", "unit")}
    for suite in sorted({k.split(".")[0] for k in rows}):
        for m in MAIN:
            k = f"{suite}.product.{m}"
            r = rows.get(k)
            if r is None or r["worse_by"] is None:
                continue
            slack = max(rules["slack"].get(r["unit"], rules["slack"]["default"]), rules["slack_relative"] * abs(r["baseline"]))
            res["main"][k] = {"candidate": r["candidate"], "baseline": r["baseline"], "worse_by": r["worse_by"], "paired_error": r["se"], "share_worse": r["share_worse"],
                              "smallest_flagged": None if r["se"] is None else max(slack, 2.33 * r["se"]), "flagged": k in res["worse"]}
    print("verdict:", res["verdict"], "| errors:", res["errors"])
    for x in res["reasons"]:
        print("  reason:", x)
    for name in ("worse", "better"):
        print(f"{name} ({len(res[name])}):")
        for k in res[name]:
            r = res["rows"][k]
            print(f"  {k:55s} {r['baseline']:.4g} -> {r['candidate']:.4g}  (worse by {r['worse_by']:.3g}, paired error {r['se'] if r['se'] is None else round(r['se'], 4)}, share worse {r['share_worse']})")
    print("main rows:")
    for k, r in res["main"].items():
        print(f"  {k:45s} {r['baseline']:.4g} -> {r['candidate']:.4g}  worse by {r['worse_by']:.3g} +/- {r['paired_error']:.3g}; smallest worsening that would be flagged {r['smallest_flagged']:.3g}; flagged: {r['flagged']}")
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


HIGH = ("73-102", "102-154", "154-258")
ROWS = ("bias_26-100", "bias_50-64", "bias_64-73", "bias_73-102", "bias_102-154", "bias_154-258", "sigma_26-100", "obs_p90_26-100", "obs_pull_26-100")


def batch(cand, base, suite, out=None, rows=False):
    import numpy as np

    from neubach.eval import scorecard as SC

    if rows and suite.startswith("sealed_"):
        raise SystemExit("--rows is for development suites: on a sealed suite only G, its errors and the counts are given")
    arm = {}
    for name, run in (("candidate", cand), ("baseline", base)):
        card = json.load(open(Path(run) / "scorecard.json"))
        obs = card["suites"][suite]["cases"]["product"]["observations"]
        if "observed" not in obs[0]:
            raise SystemExit(f"{run}: the scorecard does not hold the sums per observation (made before they were stored)")
        arm[name] = {"id": [r["obsid"] for r in obs], "start": np.array([r["start"] for r in obs]), "flag": np.array([r["flags"] for r in obs]) > 0,
                     "o": {b: np.array([r["observed"][b] for r in obs]) for b in obs[0]["observed"]},
                     "b": {b: np.array([r["predicted"][b] for r in obs]) for b in obs[0]["predicted"]},
                     "err": np.array([np.nan if r.get("level_err") is None else r["level_err"] for r in obs], float),
                     "metrics": {k[len(suite) + 9:]: v["value"] for k, v in card["metrics"].items() if k.startswith(suite + ".product.")}}
    c, v = arm["candidate"], arm["baseline"]
    if c["id"] != v["id"]:
        raise SystemExit(f"the two runs hold other observations ({len(c['id'])} and {len(v['id'])})")
    n, k = len(c["id"]), SC.batches(c["start"])

    def value(a, row, i):
        kind, band = row.split("_", 1) if not row.startswith("obs_") else (row.rsplit("_", 1)[0], "26-100")
        o, b = a["o"][band][i], a["b"][band][i]
        if kind == "bias":
            return 100 * (o.sum() / b.sum() - 1)
        if kind == "sigma":
            return 100 * SC.sigma_sys(o / b - 1, np.sqrt(o) / b)
        if kind == "obs_p90":
            return SC.single_observation(100 * (o / b - 1), a["flag"][i])["p90"]
        return SC.level_pull(o / b - 1, a["err"][i], np.sqrt(o) / b, ~a["flag"][i])

    def gain(i):
        return float(np.mean([abs(value(v, f"bias_{b}", i)) - abs(value(c, f"bias_{b}", i)) for b in HIGH]))

    every = np.arange(n)
    # the script computes what the scorecard computed: the rows it rebuilds agree with the stored metrics
    off = max(abs(value(a, row, every) - a["metrics"][row]) for a in (c, v) for row in ROWS if row in a["metrics"] and np.isfinite(a["metrics"][row]))
    rng, members = np.random.default_rng(57), [np.flatnonzero(k == j) for j in range(k.max() + 1)]
    draws = {"batches": [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(2000)],
             "observations": [rng.integers(0, n, n) for _ in range(2000)]}

    def errors(f):
        res = {}
        for how, dd in draws.items():
            x = []
            for i in dd:
                try:
                    x.append(f(i))
                except ValueError:                     # a draw without an unflagged observation
                    pass
            res[how] = float(np.nanstd(x))
        return res

    g, e = gain(every), errors(gain)
    res = {"suite": suite, "observations": n, "batches": int(k.max() + 1), "largest difference from the stored metrics": float(off),
           "G": g, "error by batches": e["batches"], "error by observations": e["observations"],
           "G over its error by batches": g / e["batches"], "G over its error by observations": g / e["observations"],
           "G over the larger error": g / max(e.values())}
    print(json.dumps(res, indent=1))
    if rows:
        res["rows"] = {}
        for row in ROWS:
            d = lambda i, row=row: value(c, row, i) - value(v, row, i)       # noqa: E731
            er = errors(d)
            res["rows"][row] = {"candidate": float(value(c, row, every)), "baseline": float(value(v, row, every)), "difference": float(d(every)),
                                "error by batches": er["batches"], "error by observations": er["observations"]}
            print(f"  {row:18s} {res['rows'][row]['baseline']:+.3f} -> {res['rows'][row]['candidate']:+.3f}   difference {d(every):+.3f} +/- {er['batches']:.3f} (batches), {er['observations']:.3f} (observations)")
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


def main():
    global PREFIX
    if "--prefix" in sys.argv:
        k = sys.argv.index("--prefix")
        PREFIX = sys.argv[k + 1]
        del sys.argv[k:k + 2]
    if len(sys.argv) < 3 or sys.argv[1] not in ("card", "pair", "batch"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "batch":
        rows = "--rows" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
        batch(sys.argv[2], sys.argv[3], sys.argv[4], out, rows)
    elif sys.argv[1] == "card":
        card(sys.argv[2:])
    else:
        pair(sys.argv[2], sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None)


main()
