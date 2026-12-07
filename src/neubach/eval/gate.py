"""The gate: a candidate scorecard against the baseline, by rules written down before the result is known.

    python -I -m neubach.eval.gate register <card.json>
    python -I -m neubach.eval.gate judge <candidate run> <baseline run> [--card <card.json>] [--rules harness/rules.json]
                                         [--ledger docs/experiments/LEDGER.md]
    python -I -m neubach.eval.gate verify <run>

``register`` writes the hash of an experiment card and the time into ``harness/register.jsonl``. A card says, before
anything is run, what is expected (docs/harness.md):

    {"id": "0007", "title": "...", "hypothesis": "...", "mechanism": "...",
     "targets":  [{"metric": "crab_after.product.chi2_dof", "by": 0.3}],        must get better by at least this much
     "controls": [{"metric": "blank.product.sigma_26-100", "within": 0.03}]}    must not move by more than this

``judge`` compares every metric the two scorecards share (``neubach.eval.scorecard``). Which way is worse comes from
the metric itself: "lower" and "higher" as they say, "target" by the distance to the target. Whether a difference
is real comes from the bootstrap over observations, pair by pair when both scorecards hold the same observations: the
share of the resamples in which the candidate is worse (those in which nothing changes left aside). A change carried
by two observations of nine is worse in every resample that holds one of them, while the scatter of the resamples is
as large as the change itself, so the share is asked for and not a number of sigma. The verdict

    accept   the unit tests pass, no guarded metric is worse (by more than the slack of the rules and in at least
             ``share_worse`` of the resamples), every target of the card is met (by its amount and in at least
             ``share_better`` of the resamples), every
             control stays, the card was registered before the candidate was computed and has not been edited since,
             and the baseline files are the ones its scorecard was computed from
    reject   otherwise, with the reasons

is written to <candidate run>/verdict.json and, with ``--ledger``, as a line of the ledger. Without a card the
comparison is printed and nothing can be accepted. The standards of ``absolute`` in the rules (what "usable" means)
are reported for the candidate and do not enter the verdict. Exit code: 0 accept, 1 reject, 2 cannot judge.

``verify`` tells whether the model files and input tables of a run are still those of its scorecard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time as clock
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from neubach.eval import scorecard as SC

REPO = SC.REPO
REGISTER = REPO / "harness" / "register.jsonl"
RULES = REPO / "harness" / "rules.json"


def badness(value, metric: dict):
    """Larger is worse; None for a metric that is information only."""
    v = np.asarray(value, float)
    if metric["better"] == "lower":
        return v
    if metric["better"] == "higher":
        return -v
    if metric["better"] == "target":
        return np.abs(v - metric["target"])
    return None


def load(run: Path) -> tuple[dict, dict]:
    run = Path(run)
    card = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))
    boot = dict(np.load(run / "boot.npz")) if (run / "boot.npz").exists() else {}
    return card, boot


def compare(cand: dict, cand_boot: dict, base: dict, base_boot: dict) -> dict[str, dict]:
    """Per metric of both scorecards: the values, the change in the direction of worse, its noise and z."""
    out = {}
    for key, m in cand["metrics"].items():
        b = base["metrics"].get(key)
        if b is None:
            continue
        row = {"candidate": m["value"], "baseline": b["value"], "unit": m["unit"], "better": m["better"], "criterion": m["criterion"],
               "label": m["label"], "worse_by": None, "se": None, "z": None, "paired": False, "share_worse": None, "share_better": None}
        bad_c, bad_b = badness(m["value"], m), badness(b["value"], b)
        if bad_c is not None:
            row["worse_by"] = float(bad_c - bad_b)
            rc, rb = cand_boot.get(key), base_boot.get(key)
            same = m.get("observations") is not None and m.get("observations") == b.get("observations")
            if rc is not None and rb is not None and same and len(rc) == len(rb):
                d = badness(rc, m) - badness(rb, b)
                row["se"], row["paired"] = float(np.nanstd(d)) if np.isfinite(d).sum() > len(d) // 2 else None, True
                moved = d[np.isfinite(d) & (np.abs(d) > 1e-12)]              # resamples in which nothing changes say nothing
                if len(moved) >= len(d) // 10:
                    row["share_worse"], row["share_better"] = float((moved > 0).mean()), float((moved < 0).mean())
            elif m.get("se") is not None and b.get("se") is not None:
                row["se"] = float(np.hypot(m["se"], b["se"]))
            if row["se"]:
                row["z"] = row["worse_by"] / row["se"]
            elif row["worse_by"] == 0:
                row["z"] = 0.0
        out[key] = row
    return out


def slack(row: dict, rules: dict) -> float:
    """What a metric may move without it counting: an amount in its unit or a share of the baseline, the larger."""
    return max(rules["slack"].get(row["unit"], rules["slack"]["default"]), rules["slack_relative"] * abs(row["baseline"]))


def is_worse(row: dict, rules: dict) -> bool:
    if row["worse_by"] is None or row["worse_by"] <= slack(row, rules):
        return False
    if row["share_worse"] is not None:
        return row["share_worse"] >= rules["share_worse"]
    return row["z"] is None or row["z"] > rules["z_worse"]            # without a noise estimate any change beyond the slack counts


def is_better(row: dict, rules: dict, by: float = 0.0) -> bool:
    if row["worse_by"] is None or -row["worse_by"] < max(by, 1e-12):
        return False
    if row["share_better"] is not None:
        return row["share_better"] >= rules["share_better"]
    return row["z"] is None or -row["z"] > rules["z_better"]


def verify(run: Path) -> list[str]:
    """What differs between the files on disk and those the scorecard of ``run`` was computed from."""
    card, _ = load(run)
    cfg, was = card["config"], card["provenance"]
    out = []
    if SC.tree_hash(Path(cfg["model_root"]) / "models_live") != was["models"]:
        out.append(f"the model files in {cfg['model_root']}/models_live have changed")
    for name, rec in was["inputs"].items():
        p = Path(rec["path"])
        if not p.exists() or SC.file_hash(p)["sha256"] != rec["sha256"]:
            out.append(f"{name}: {rec['path']} has changed or is gone")
    return out


def card_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:24]


def register(path: Path) -> dict:
    card = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("id", "title", "hypothesis", "mechanism", "targets"):
        if not card.get(k):
            raise SystemExit(f"the card needs {k!r}")
    for t in card["targets"]:
        if "metric" not in t or "by" not in t or t["by"] <= 0:
            raise SystemExit("every target needs a metric and the amount it has to get better by")
    rec = {"id": card["id"], "sha256": card_hash(path), "when": clock.strftime("%Y-%m-%dT%H:%M:%S"), "file": str(path), "code": SC.tree_hash(REPO / "src", "*.py")}
    REGISTER.parent.mkdir(exist_ok=True)
    with open(REGISTER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def registered(card_file: Path, card: dict) -> dict | None:
    """The last registration of the card with its present content."""
    if not REGISTER.exists():
        return None
    recs = [json.loads(line) for line in REGISTER.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in recs if r["id"] == card["id"] and r["sha256"] == card_hash(card_file)]
    return recs[-1] if recs else None


def judge(cand_run: Path, base_run: Path, rules: dict, card_file: Path | None = None, check_files: bool = True) -> dict:
    cand, cand_boot = load(cand_run)
    base, base_boot = load(base_run)
    errors, reasons = [], []
    if cand["schema"] != base["schema"]:
        errors.append("the scorecards have different schemas")
    if cand.get("quick", 1) != 1 or base.get("quick", 1) != 1:
        errors.append("a quick scorecard cannot be judged")
    missing = sorted(set(k for k in base["metrics"] if not base["suites"].get(k.split(".")[0], {}).get("sealed")) - set(cand["metrics"]))
    if missing:
        errors.append(f"the candidate lacks {len(missing)} metrics of the baseline, the first: {missing[0]}")
    if check_files:
        errors += ["baseline: " + e for e in verify(base_run)]
    rows = compare(cand, cand_boot, base, base_boot)
    differ = sorted({k.rsplit(".", 1)[0] for k, m in cand["metrics"].items() if k in base["metrics"] and m.get("observations") != base["metrics"][k].get("observations")})
    card = json.loads(Path(card_file).read_text(encoding="utf-8")) if card_file else None
    if differ and not (card or {}).get("observations_change"):
        errors.append("evaluated on other observations than the baseline: " + ", ".join(differ[:4]) + (" ..." if len(differ) > 4 else ""))

    failed = cand["metrics"].get("tests.failed", {}).get("value")
    if failed is None:
        errors.append("the candidate did not run the unit tests")
    elif failed > 0:
        reasons.append(f"{failed:.0f} unit tests fail")
    guarded = lambda k: any(fnmatch(k, p) for p in rules["guards"]) and not any(fnmatch(k, p) for p in rules.get("not_guarded", []))  # noqa: E731
    target_keys = {t["metric"] for t in (card or {}).get("targets", [])}
    # a stated error that is too small (the pull of the baseline above the upper limit) may grow without counting as worse
    hi = (rules.get("error_guarded_while_pull") or [None, None])[1]
    pull = lambda k: base["metrics"].get(k[:-len("error")] + "pull", {}).get("value")  # noqa: E731
    grows_to_truth = lambda k, r: hi is not None and k.endswith(".error") and pull(k) is not None and pull(k) > hi and r["candidate"] > r["baseline"]  # noqa: E731
    worse = [k for k, r in rows.items() if guarded(k) and k not in target_keys and is_worse(r, rules) and not grows_to_truth(k, r)]
    better = [k for k, r in rows.items() if is_better(r, rules, slack(r, rules))]
    if worse:
        reasons.append(f"{len(worse)} guarded metrics are worse: " + ", ".join(worse[:5]) + (" ..." if len(worse) > 5 else ""))

    targets, controls = [], []
    if card is None:
        reasons.append("no experiment card: nothing was registered to be expected")
    else:
        rec = registered(card_file, card)
        if rec is None:
            reasons.append("the card is not registered with its present content (edited after registration, or never registered)")
        elif rec["when"] >= cand["created"]:
            reasons.append("the card was registered after the candidate was computed")
        for t in card["targets"]:
            r = rows.get(t["metric"])
            met = r is not None and is_better(r, rules, t["by"])
            targets.append({"metric": t["metric"], "by": t["by"], "met": bool(met), "change": None if r is None else -r["worse_by"],
                            "z": None if r is None or r["z"] is None else -r["z"], "share_better": None if r is None else r["share_better"]})
            if not met:                                                # say which of the two conditions failed
                share = "" if r is None or r["share_better"] is None else f" in {100 * r['share_better']:.1f}% of the resamples (asked {100 * rules['share_better']:.1f}%)"
                reasons.append(f"target not met: {t['metric']} " + ("is not in both scorecards" if r is None else f"better by {-r['worse_by']:.3g} (asked {t['by']:.3g})" + share))
        for c in card.get("controls", []):
            r = rows.get(c["metric"])
            moved = None if r is None else abs(r["candidate"] - r["baseline"])
            ok = moved is not None and moved <= c["within"]
            controls.append({"metric": c["metric"], "within": c["within"], "moved": moved, "ok": bool(ok)})
            if not ok:
                reasons.append(f"control moved: {c['metric']} " + ("is not in both scorecards" if r is None else f"by {moved:.3g}, allowed {c['within']:.3g}"))

    absolute = []
    for key, (lo, hi) in rules.get("absolute", {}).items():
        v = cand["metrics"].get(key, {}).get("value")
        absolute.append({"metric": key, "low": lo, "high": hi, "value": v, "ok": v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)})
    verdict = "cannot judge" if errors else ("accept" if not reasons else "reject")
    return {"verdict": verdict, "when": clock.strftime("%Y-%m-%dT%H:%M:%S"), "candidate": str(cand_run), "baseline": str(base_run),
            "card": None if card is None else {"id": card["id"], "title": card["title"], "file": str(card_file)},
            "errors": errors, "reasons": reasons, "targets": targets, "controls": controls, "worse": worse, "better": better,
            "absolute": absolute, "rules": {k: rules[k] for k in ("share_worse", "share_better", "z_worse", "z_better", "slack", "slack_relative")}, "metrics": rows}


def ledger_line(v: dict) -> str:
    card = v["card"] or {"id": "-", "title": "(no card)"}
    t = "; ".join(f"{x['metric']} {'met' if x['met'] else 'NOT met'} ({x['change']:+.3g})" if x["change"] is not None else f"{x['metric']} missing" for x in v["targets"]) or "-"
    why = "; ".join(v["errors"] + v["reasons"]) or "-"
    return f"| {card['id']} | {v['when'][:10]} | {card['title']} | **{v['verdict']}** | {t} | {why} | `{v['candidate']}` |"


def report(v: dict) -> str:
    lines = [f"verdict: {v['verdict'].upper()}"] + [f"  cannot judge: {e}" for e in v["errors"]] + [f"  {r}" for r in v["reasons"]]
    rows = v["metrics"]
    show = lambda k: (f"    {k:44s} {rows[k]['baseline']:9.4g} -> {rows[k]['candidate']:9.4g} {rows[k]['unit']:6s}"  # noqa: E731
                      + ("" if rows[k]["share_worse"] is None else f"  worse in {100 * rows[k]['share_worse']:.0f}% of the resamples")
                      + ("" if rows[k]["z"] is None else f"  ({rows[k]['z']:+.1f} sigma)"))
    for title, keys in (("worse (guarded)", v["worse"]), ("better", v["better"])):
        if keys:
            lines += [f"  {title}: {len(keys)}"] + [show(k) for k in keys[:40]]
    if v["absolute"]:
        ok = sum(a["ok"] for a in v["absolute"])
        lines.append(f"  standards met by the candidate: {ok} of {len(v['absolute'])}")
        lines += [f"    {'ok ' if a['ok'] else 'NOT'} {a['metric']:44s} {'missing' if a['value'] is None else format(a['value'], '.4g')}  [{a['low']}, {a['high']}]" for a in v["absolute"]]
    return "\n".join(lines)


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("register")
    r.add_argument("card", type=Path)
    j = sub.add_parser("judge")
    j.add_argument("candidate", type=Path)
    j.add_argument("baseline", type=Path)
    j.add_argument("--card", type=Path)
    j.add_argument("--rules", type=Path, default=RULES)
    j.add_argument("--ledger", type=Path)
    v = sub.add_parser("verify")
    v.add_argument("run", type=Path)
    args = ap.parse_args(argv)
    if args.command == "register":
        rec = register(args.card)
        print(f"registered {rec['id']} at {rec['when']} ({rec['sha256']})")
    elif args.command == "verify":
        diff = verify(args.run)
        print("\n".join(diff) or "unchanged")
        raise SystemExit(1 if diff else 0)
    else:
        verdict = judge(args.candidate, args.baseline, json.loads(args.rules.read_text(encoding="utf-8")), args.card)
        (args.candidate / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
        if args.ledger:
            with open(args.ledger, "a", encoding="utf-8") as f:
                f.write(ledger_line(verdict) + "\n")
        print(report(verdict))
        raise SystemExit({"accept": 0, "reject": 1}.get(verdict["verdict"], 2))


if __name__ == "__main__":
    main()
