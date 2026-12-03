"""A source suite of a scorecard configuration through every case of the products (neubach.eval.source.CASES):
which step of the product layer changes the fit of a steady source (diagnosis after experiments 0008 and 0010).

    python -I -X utf8 scripts/physics_study/crab_stages.py <config.json> <suite> <out dir> [case ...]

Writes <out dir>/stages.json (summary of every case and the per-observation rows) and the products of every case.
"""
import json
import sys
import warnings
from pathlib import Path

from neubach.eval import scorecard as SC
from neubach.eval import source as SRC
from neubach.products import response as R


def main():
    warnings.simplefilter("ignore")
    cfg, name, out = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], Path(sys.argv[3])
    cases = sys.argv[4:] or list(SRC.CASES)
    root = Path(cfg["model_root"])
    rsp = R.summed_response(Path(cfg["caldb"]))
    pred = SC.source_table(cfg["suites"][name], json.load(open(root / "models_live" / "reference.json")))
    result = {}
    for case in cases:
        t, _, res = SRC.run_case(pred, root, rsp, out / case.replace(", ", "_"), SRC.CASES[case], SC.STEP)
        result[case] = {k: v for k, v in res.items() if k != "fits"} | {"observations": [
            {k: row[k] for k in ("obsid", "start", "exposure", "chi2", "dof", "index", "flux50", "line_residual", "occulted_seconds", "occultation_64_73", "outside_training", "flags")}
            for row in res["fits"]]}
        print(f"{case:24s} chi2/dof {res['chi2_per_dof']:6.2f}  worst {res['chi2_worst']:6.2f}  pair chi2 {res['pair_chi2'][0]:7.1f}  line {100 * res['line_residual_mean']:+6.2f}% "
              f"(scatter {100 * res['line_residual_scatter']:.2f}%)  index {res['index']:.3f} (scatter {res['index_scatter']:.4f})  outside "
              + " ".join("-" if r["outside_training"] is None else f"{r['outside_training']:.2f}" for r in res["fits"]), flush=True)
    json.dump(result, open(out / "stages.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
