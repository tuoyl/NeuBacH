"""docs/state.md from the scorecard of the baseline: where things stand, in numbers written by code.

    python -I scripts/harness/state.py <baseline run directory> [--rules harness/rules.json]
"""

import argparse
import json
import sys
from pathlib import Path

CRITERIA = (("level", "水平"), ("shape", "谱形"), ("errors", "误差真实"), ("sources", "在源上成立"), ("time", "可用时间"))
HEAD = {"blank.trees": "空天区，只用树（官方好时间）", "blank.product": "空天区，默认产品（可用时间＋遮挡监测＋联动）",
        "blank.product_level": "空天区，联动定水平", "crab_tested.trees": "Crab，适用期内，只用树", "crab_tested.product": "Crab，适用期内，默认产品",
        "crab_after.trees": "Crab，训练期之后（冻结检验），只用树", "crab_after.product": "Crab，训练期之后（冻结检验），默认产品"}
SHOW = ("sigma_26-100", "sigma_64-73", "bias_26-100", "shape_line", "shape_tilt", "lc_sigma_good", "lc_sigma_added", "lc_beyond_3", "chi2_dof", "lc_z_good",
        "lc_z_added", "lc_z_after", "inject_10.pull", "inject_10.bias", "inject_10.error", "index_scatter", "flux_scatter", "pair_chi2", "line_scatter",
        "lc_chi2_bin", "time_ratio", "occulted", "outside")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--rules", type=Path, default=Path("harness/rules.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/state.md"))
    args = ap.parse_args()
    card = json.loads((args.run / "scorecard.json").read_text(encoding="utf-8"))
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    m, p = card["metrics"], card["provenance"]
    fmt = lambda q: f"{q['value']:.3g}{q['unit'] if q['unit'] in ('%', 'x') else (' ' + q['unit'] if q['unit'] else '')}" + (  # noqa: E731
        "" if not q["se"] else f" ± {q['se']:.2g}")
    lines = ["# 现状（由基线评分卡生成，不要手改）", "",
             f"- 基线：{card['name']}", f"- 运行目录：`{args.run.as_posix()}`，生成于 {card['created']}",
             f"- 代码 `{p['code']}`，模型 `{p['models']}`，提交 `{p['commit']}`（另有 {p['uncommitted_files']} 个未提交的文件）",
             f"- 单元测试：{card['suites'].get('tests', {}).get('summary', '未运行')}",
             f"- 一页图：`{(args.run / 'scorecard.png').as_posix()}`", "", "± 后面是对观测自举的 1σ。指标的含义见 `docs/harness.md` 第 2 节。", ""]
    std = rules.get("absolute", {})
    ok = lambda k: (v := m.get(k)) is not None and (std[k][0] is None or v["value"] >= std[k][0]) and (std[k][1] is None or v["value"] <= std[k][1])  # noqa: E731
    lines += [f"## 绝对标准：{sum(ok(k) for k in std)} / {len(std)} 项达标", ""]
    for k, (lo, hi) in std.items():
        bound = f"≤ {hi:g}" if lo is None else (f"≥ {lo:g}" if hi is None else f"{lo:g} – {hi:g}")
        lines.append(f"- {'达标' if ok(k) else '**未达标**'}　`{k}` = {fmt(m[k]) if k in m else '缺'}（要求 {bound}）")
    for prefix, title in HEAD.items():
        keys = [f"{prefix}.{s}" for s in SHOW if f"{prefix}.{s}" in m]
        if not keys:
            continue
        lines += ["", f"## {title}（{m[keys[0]]['n']} 次观测）", ""]
        for crit, name in CRITERIA:
            part = [k for k in keys if m[k]["criterion"] == crit]
            if part:
                lines.append(f"- {name}：" + "；".join(f"`{k.split('.', 2)[2]}` {fmt(m[k])}" for k in part))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(args.out)


if __name__ == "__main__":
    main()
