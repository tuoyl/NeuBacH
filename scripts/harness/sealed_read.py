"""The only way a scorecard or a verdict of the sealed suites is read: summary rows, never the per-observation part.

    python -I scripts/harness/sealed_read.py card <run dir> [<run dir> ...]          the metrics of the sealed suites, side by side
    python -I scripts/harness/sealed_read.py pair <verdict.json> [--out <json>]      a verdict of the gate on two sealed runs

scorecard.json holds per-observation rows under "suites" (obsid, chi2, residual per band); a sealed run is read for its
summary numbers only (docs/harness.md; mentor's fifth review, 2026-12-10), so this script reads "metrics" and nothing
else of a scorecard, and of a verdict the lists and the rows of the sealed suites.

pair prints the verdict, its reasons, the guarded rows that are worse and the rows that are better, and for the three
main rows of the default product on each suite (sigma_26-100, chi2_dof, sigma_64-73) the paired difference with its
error and the smallest worsening the gate could have flagged (the larger of the slack and 2.33 paired errors, for
share_worse 0.99): "not flagged" is not "not worse" below that.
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


def main():
    global PREFIX
    if "--prefix" in sys.argv:
        k = sys.argv.index("--prefix")
        PREFIX = sys.argv[k + 1]
        del sys.argv[k:k + 2]
    if len(sys.argv) < 3 or sys.argv[1] not in ("card", "pair"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "card":
        card(sys.argv[2:])
    else:
        pair(sys.argv[2], sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None)


main()
