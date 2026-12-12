"""python build.py <template.pptx> <out.pptx> <figures dir> : the stage report of the AI background model in the deck's form."""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck import CYAN, DARK, INK, MUTED, NAVY, ORANGE, PALE, PILL, WHITE, Deck  # noqa: E402

src, out, figs = sys.argv[1], sys.argv[2], sys.argv[3]
RUN = "D:/NeuBacH/runs/v1.1-baseline"          # the development scorecard of v1.1 (harness/baseline.json)
FACTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "docs", "delivery", "facts.json")
SEALED_CARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "docs", "experiments", "sealed-0004-card.txt")
work = os.path.splitext(out)[0] + ".work.pptx"
shutil.copyfile(src, work)
d = Deck(work)
T = d.text
CR = chr(13)


def numbers(name):
    p = os.path.join(figs, name + ".json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


SUMMARY = [("HE新本底模型：", "可用时间约为官方好时间的2倍；空天区单次观测的本底水平偏差由约1.9%降到0.7%；v1.1已发布，封存的前向检验里73 keV以上的偏差回到±0.5%以内；"),
           ("方法：", "AI智能体在“登记假设—独立评分—质疑复核”闭环中自我迭代，两周55个实验。")]


def fig(name):
    p = os.path.join(figs, name + ".png")
    return p if os.path.exists(p) else None


try:
    lay = d.layout(15)
    # keep the outline of section 3 (slide 14), the problem slide (15) and the summary (17)
    for i in range(d.pres.Slides.Count, 0, -1):
        if i not in (14, 15, 17):
            d.pres.Slides(i).Delete()
    at = 3                                                # new slides go before the summary

    def new(title):
        global at
        s = d.slide(at, title, lay)
        at += 1
        return s

    card = json.load(open(os.path.join(RUN, "scorecard.json"), encoding="utf-8"))["metrics"]
    facts = json.load(open(FACTS, encoding="utf-8")) if os.path.exists(FACTS) else None       # scripts/deliver/facts.py
    so = (facts or {}).get("single_observation", {})
    pulls = [so[k]["stated_level_error"]["unflagged"]["pull_rms"] for k in ("blank", "blank_new") if k in so]
    stated = [so[k]["stated_level_error"]["unflagged"]["stated_median"] for k in ("blank", "blank_new") if k in so]
    M = lambda k: card[k]["value"]  # noqa: E731
    XF = os.path.join(os.path.dirname(os.path.abspath(figs)), "..", "harness", "xspec_form", "fit_period", "readings.json")      # scripts/harness/xspec_form.py
    xf = json.load(open(XF, encoding="utf-8"))["suites"] if os.path.exists(XF) else None
    diag = [r["flux"]["pull"] for v in (xf or {}).values() for k, r in v["readings"].items() if k.endswith("/ none")]      # actual deviation / stated error, SYS_ERR only
    sp, cu, tm, asx = numbers("spectra"), numbers("curves"), numbers("time"), numbers("assess")
    recomputed = bool(sp) and sp.get("source_of_official") != "server"
    src_note = "官方模型的数字：" + ("本机按 hebkgmap 源码复算（待换成服务器上 hxmtsoft v2.07 的真实输出）" if recomputed else "服务器上 hxmtsoft v2.07 的 hpipeline 的真实输出")
    years = "–".join(str(y) for y in sp["years"]) + " 年" if sp and sp.get("years") else ""
    left = list((sp or {}).get("left_out", {}).get("observations", []))
    product = bool(sp) and str(sp.get("ours", "")).startswith("the default product")
    ours_note = "本模型：交付的默认产品（高能段约束随时间的变化、地球遮挡时段校正水平），在官方好时间内生成，每次观测由没见过它的拟合来预测" if product else "本模型：统一模型（基线 0050）的直接输出，三折交叉预测"
    delchi_note = "中栏：实测/模型 − 1；下栏同 XSPEC 的 delchi：残差除以误差。误差 = 实测的计数误差与模型文件自带误差的平方和开方。"

    def stat(s, x, y, w, h, label, big, sub, small=None, big_size=40):
        d.card(s, x, y, w, h, fill=WHITE)
        T(s, x + 10, y + 8, w - 20, 22, label, size=13, color=MUTED, bold=True)
        T(s, x + 10, y + 34, w - 20, 62, big, size=big_size, color=NAVY, bold=True, anchor=3)
        T(s, x + 10, y + 102, w - 20, h - 108, sub, size=12, color=INK, spacing=1.12, after=3)

    # ---------------------------------------------------------------- is it better
    if sp and cu and tm:
        s = new("比官方模型好吗：更准，但单次观测还不够")
        T(s, 24, 66, 912, 28, [[("空天区的真值已知（观测到的就是本底）：", {}), ("把两个模型放在同样的时间段上，和实测直接比", {"color": ORANGE, "bold": True})]], size=16)
        w, g, y, h = 219, 12, 104, 172
        arrow = lambda a, b: [[(f"{a:.1f}%", {"color": ORANGE}), (" → ", {"color": MUTED, "size": 26}), (f"{b:.1f}%", {"color": NAVY})]]  # noqa: E731
        stat(s, 24, y, w, h, "可用时间", [[("×", {"size": 28}), (f"{tm['ratio_of_sums']:.1f}", {})]],
             ["官方好时间 → 本模型可用时间", f"{tm['observations']} 次空天区观测，2017–2025 年每年都在 2 倍左右"], big_size=48)
        stat(s, 24 + (w + g), y, w, h, "本底水平（26–100 keV）", arrow(sp["level_official"]["sd"], sp["level_ours"]["sd"]),
             ["每次观测整体偏差的弥散", f"官方 → 本模型；{sp['observations']} 次观测" + (f"（{years}）" if years else "")], big_size=30)
        stat(s, 24 + 2 * (w + g), y, w, h, "光变（64 s 一点）", arrow(cu["pooled"]["beyond_noise_official"], cu["pooled"]["beyond_noise_ours"]),
             ["残差里超出计数涨落的部分", f"官方 → 本模型；{cu['pooled']['blocks']} 个时间点"], big_size=30)
        stat(s, 24 + 3 * (w + g), y, w, h, "误差是否真实", [[("χ²/dof ", {"size": 20, "color": MUTED}), (f"{M('blank.product.chi2_dof'):.2f}", {})]],
             ["误差与实际残差相符", f"注入 10 mCrab 假源：偏差 {M('blank.product.inject_10.bias'):.2f}σ"], big_size=34)
        d.card(s, 24, 290, 566, 234, fill=PALE, shadow=False)
        T(s, 36, 298, 540, 26, "交付形态（默认产品）在全部检验观测上的成绩", size=15, bold=True, color=NAVY)
        T(s, 36, 330, 544, 190, [
            [("本底水平弥散 ", {}), (f"{M('blank.product.sigma_26-100'):.2f}%", {"bold": True, "color": NAVY}), (f"（2017–2020，291 次）、", {}), (f"{M('blank_new.product.sigma_26-100'):.2f}%", {"bold": True, "color": NAVY}), ("（2020–2025，403 次）", {})],
            [("64–73 keV 线区的弥散 ", {}), (f"{M('blank.product.sigma_64-73'):.2f}%", {"bold": True, "color": NAVY}), ("；整体偏差 ", {}), (f"{M('blank.product.bias_26-100'):+.2f}%", {"bold": True, "color": NAVY})],
            [("新增时段的光变误差同样真实：z = ", {}), (f"{M('blank.product.lc_z_added'):.2f}", {"bold": True, "color": NAVY}), ("（好时间内 ", {}), (f"{M('blank.product.lc_z_good'):.2f}", {}), ("）", {})],
            [("不单靠盲探测器定水平：", {"bold": True, "color": NAVY}), ("它只是 27 个监测量之一；官方模型的水平锚在它上面", {})],
            [("每次观测都由没见过它的拟合来预测（三折交叉）；", {}), ("评价只看空天区", {"bold": True, "color": NAVY}), ("，Crab 与标定耦合，不用来评价", {})]], size=14, color=INK, bullet=True, after=9)
        T(s, 36, 498, 544, 20, "上排第 2、3 个数字里" + src_note, size=10, color=MUTED)
        d.card(s, 602, 290, 334, 234, fill=DARK)
        T(s, 616, 298, 306, 26, "还不够好的地方", size=15, bold=True, color=CYAN)
        ol, ul = (asx or {}).get("official_low", {}), (asx or {}).get("ours_low", {})
        nleft = len((asx or {}).get("left_out", {}).get("observations", []))
        T(s, 616, 328, 310, 194, [
            (f"单次观测仍有整条谱一起偏的水平误差：{asx['observations']} 次观测里 {100 * ul['share_beyond_1']:.0f}% 偏差超过 1%（官方 {100 * ol['share_beyond_1']:.0f}%），最差 {ul['largest']:.1f}%（官方 {ol['largest']:.1f}%）；新定的逐次观测验收未通过" if asx else "单次观测仍有整条谱一起偏的水平误差"),
            ("原因未明，已有的不依赖源的信息都试过，这条线已停。" + (f"产品给出的水平误差是真的（1σ {min(stated):.2f}–{max(stated):.2f}%，实际/给出 {min(pulls):.2f}–{max(pulls):.2f}），写成系统误差" if pulls else "写成系统误差")),
            (f"2017–2020 谱形参数的误差偏小（实际/给出 {M('blank.product.inject_fit.shape_pull'):.2f}、{M('blank_new.product.inject_fit.shape_pull'):.2f}，标准 0.85–1.15），原因未查明"),
            ("XSPEC 里要用产品带的表模型和先验拟合" + (f"；只用对角误差时流量偏差是给出误差的 {min(diag):.1f}–{max(diag):.1f} 倍" if diag else "")),
            (f"{nleft} 次观测未进比较；" if nleft else "") + "拟合期之后（2025-09 起）73 keV 以上回到 ±0.5% 内，但 50–73 keV 给低 0.7–0.8%，给出的误差未经验证；比较里本模型一侧是 v1.0 的产品"], size=10.5, color=WHITE, bullet=True, after=4)
        d.notes(s, src_note + "。" + ours_note + "；下排默认产品的数字来自基线评分卡 " + RUN + "。"
                + (f" 有 {len(left)} 次观测（{', '.join(left)}）在官方好时间里有超过 1% 的时间被本模型的产品标记为不可用或没有预言，两个模型都不计入。" if left else ""))

        # ------------------------------------------------------------ spectra
        s = new("能谱直接对比：官方好时间内，同样的时间")
        d.picture(s, fig("spectra"), 24, 100, 912, 372)
        T(s, 24, 66, 912, 28, [[((f"各能道残差的均方根 {sp['bins_official']['rms_all']:.1f}% → {sp['bins_ours']['rms_all']:.1f}%（含计数涨落）；" if "bins_official" in sp else ""), {}), (f"每次观测整体水平偏差的弥散 {sp['level_official']['sd']:.1f}% → {sp['level_ours']['sd']:.1f}%", {"color": ORANGE, "bold": True})]], size=16)
        chi = (f"模型自带误差（每道，中位数）：官方 {sp['bins_official']['stated_error_median']:.1f}%，本模型 {sp['bins_ours']['stated_error_median']:.1f}%；χ²/道（中位数）：{sp['bins_official']['chi2_median']:.1f}，{sp['bins_ours']['chi2_median']:.1f}；{sp['observations']} 次观测里 {sp['rms_smaller_with_ours']} 次本模型的残差更小。" if "rms_smaller_with_ours" in sp else "")
        T(s, 24, 480, 912, 44, [[("三次观测按事先定的规则取：本模型水平居中的一次、本模型最差的一次、官方模型最差的一次。橙：官方模型；蓝：本模型；黑：实测。", {}), (delchi_note, {}), (chi, {"bold": True, "color": NAVY}), (src_note, {"color": MUTED})]], size=11.5, color=INK)
        d.notes(s, src_note + "。" + ours_note + "。误差的取法：官方本底谱用 hebkgmap 写出的 STAT_ERR（含盲探测器的统计和它自己的系统误差项），合并能道时平方相加，与 XSPEC 分组时相同；本模型用产品的 SYS_ERR。官方模型的残差与它自己给的误差基本相符；本模型的残差和给出的误差都更小。")

        # ------------------------------------------------------------ light curves
        # the user, 2026-12-11: real time axis, 1 s a point, the good times not joined, so that their difference shows
        ct = numbers("curves_time")
        s = new("光变直接对比：26–100 keV，1 s 一点，真实时间轴")
        d.picture(s, fig("curves_time"), 24, 98, 912, 380)
        p = cu["pooled"]
        ex = list(ct["examples"].values())
        T(s, 24, 66, 912, 28, [[("好时间不拼接：", {}), ("三次观测里官方好时间 " + "、".join(f"{e['official_good_s'] / 1e3:.1f}" for e in ex) + " ks，本模型可用时间 "
                                 + "、".join(f"{e['usable_s'] / 1e3:.1f}" for e in ex) + " ks", {"color": ORANGE, "bold": True})]], size=16)
        T(s, 24, 482, 912, 44, [[("灰点：实测，1 s 一点；橙线：官方模型，只在官方好时间内有；蓝线：本模型，覆盖它自己的可用时间（含官方判据剔除的、本底升高的两端）。图下两条色带是各自给出本底的时间。", {}),
                                 (f"在官方好时间内合计（{p['observations']} 次观测，64 s 一点）：残差 {p['rms_official']:.1f}% → {p['rms_ours']:.1f}%，计数涨落本身 {p['poisson']:.1f}%。", {"bold": True, "color": NAVY}),
                                 (src_note, {"color": MUTED})]], size=11.5, color=INK)
        d.notes(s, src_note + "。" + ours_note + "。这一页的本模型曲线是默认产品在它自己的可用时间内的 1 s 光变（不是限制在官方好时间内的那一份）；官方一侧是 helcgen 的 1 s 光变和 hebkgmap 的本底光变。"
                "三次观测按事先定的规则取：本模型水平居中的一次、本模型最差的一次、官方模型最差的一次。64 s 残差的合计数字在官方好时间内算，两边用同样的秒。")

        # ------------------------------------------------------------ usable time
        sv = tm.get("server")
        s = new("好时间：可用时间是官方好时间的 2 倍")
        d.picture(s, fig("time"), 24, 104, 560, 300)
        T(s, 24, 66, 912, 28, [[("模型对整条轨道都给出本底，", {}), ("不必只留低本底的地理区域", {"color": ORANGE, "bold": True})]], size=16)
        T(s, 24, 416, 560, 108, [
            [("放宽的条件：", {"bold": True, "color": NAVY}), ("截止刚度 COR > 8 → > 3.5 GV；过 SAA 后 1000 s 起可用", {})],
            [("新增时段的误差略大，", {}), ("已写进产品的误差", {"bold": True, "color": NAVY}), (f"（光变 z = {M('blank.product.lc_z_added'):.2f}）", {})],
            [("地球遮挡的时段不丢：", {"bold": True, "color": NAVY}), (f"{M('blank.product.occulted'):.0f}% 的观测用它实测校正本底水平", {})]], size=13, color=INK, bullet=True, after=5)
        d.card(s, 600, 104, 336, 420, fill=DARK)
        T(s, 616, 118, 306, 24, "可用于能谱分析的时间占比（HE）", size=13.5, color="C9D6EA")
        T(s, 616, 150, 306, 52, [[("~17%", {"size": 34, "color": "C9D6EA", "bold": True}), ("  →", {"size": 30, "color": WHITE})]], size=34, color=WHITE, anchor=3)
        T(s, 616, 200, 306, 84, "~35%", size=66, color=CYAN, bold=True, anchor=3)
        ln = s.Shapes.AddLine(616, 296, 920, 296)
        ln.Line.ForeColor.RGB = int("5A4A33", 16)
        ln.Line.Weight = 0.75
        T(s, 616, 308, 306, 96, f"按上一页的 ~17% 乘以实测的 {min(tm['metrics'].values()):.1f}–{max(tm['metrics'].values()):.1f} 倍折算；{tm['observations']} 次空天区观测合计 {tm['good_ks'] / 1e3:.1f} Ms → {tm['usable_ks'] / 1e3:.1f} Ms。" + (f"服务器 hpipeline 实跑的 {sv['observations']} 次观测上为 {sv['ratio']:.1f} 倍。" if sv else ""), size=13, color=WHITE, spacing=1.15)
        T(s, 616, 412, 306, 100, [[("同样的观测时间，得到约两倍的有效曝光：", {"bold": True}), ("对暗源和短时标变化，相当于信噪比提高约 1.4 倍", {})]], size=13, color=WHITE, spacing=1.15)
        d.notes(s, f"倍数来自基线评分卡的 time_ratio（blank {tm['metrics']['blank.product.time_ratio']:.2f}，blank_new {tm['metrics']['blank_new.product.time_ratio']:.2f}），分母是按官方判据在我们的约化数据上算出的好时间。"
                + (f"核对：服务器上 hpipeline 实跑的 {sv['observations']} 次观测（{sv['years'][0]}–{sv['years'][1]} 年），这个分母与官方能谱的曝光合计相差 {sv['criteria_difference_percent']:+.2f}%（单次观测最大 {sv['criteria_difference_worst_percent']:.1f}%）；以官方曝光为分母，这些观测上的倍数是 {sv['ratio']:.2f}。" if sv else "官方好时间尚未与服务器输出核对。")
                + "~35% 是按模板上一页的 ~17% 折算的估计，不是直接测得的占比。信噪比 1.4 倍 = sqrt(2)，是本底为主时的估算。")

    # ---------------------------------------------------------------- after the fit, against the official model
    ar = numbers("assess_raise")
    if ar and fig("assess_raise"):
        s = new("v1.0 在抬轨后对官方模型的比较：半年更新的理由")
        d.picture(s, fig("assess_raise"), 24, 100, 640, 386)
        o, u, oh, uh = ar["official_low"], ar["ours_low"], ar["official_high"], ar["ours_high"]
        near = ar["observations_where_ours_is_nearer"]
        T(s, 24, 66, 912, 28, [[("单次观测本模型更近；", {}), ("100 keV 以上本模型给高约 1.2%，官方模型没有测到偏差", {"color": ORANGE, "bold": True})]], size=16)
        T(s, 680, 100, 256, 386, [
            [(f"{ar['observations']} 次空天区观测，v1.0 没有见过", {"bold": True, "color": NAVY}), ("（拟合到 2025-02）；官方一侧是服务器 hpipeline 的输出", {})],
            [("26–100 keV 单次水平：", {"bold": True, "color": NAVY}), (f"弥散 {o['sd']:.1f}% → {u['sd']:.1f}%，{near['low']}/{ar['observations']} 次本模型更近", {})],
            [("100 keV 以上单次水平：", {"bold": True, "color": NAVY}), (f"均方根 {oh['rms']:.1f}% → {uh['rms']:.1f}%，{near['high']}/{ar['observations']} 次本模型更近", {})],
            [("官方模型更好的地方：", {"bold": True, "color": ORANGE}), (f"100 keV 以上的平均，官方 {oh['mean']:+.1f}%，本模型 {uh['mean']:+.1f}%（给高），给出的误差不覆盖；合并约 4 次以上观测时官方的平均更准", {})],
            [("用法：", {"bold": True, "color": NAVY}), ("抬轨后的单次观测用本模型；合并多次、看 100 keV 以上时用官方本底或与它对照", {})]], size=12, color=INK, bullet=True, after=6)
        T(s, 24, 492, 912, 30, "要报的量在读到任何服务器输出之前写下；61 次里 52 次进比较（1 次没有官方好时间，4 次官方好时间不足 300 s 没有产品，4 次按同一规则对两个模型都排除）。残差 = 实测/模型 − 1。", size=10.5, color=MUTED)
        d.notes(s, "数字来自 docs/delivery/forward_official.json（scripts/report/stage_figures.py assess，官方一侧是服务器 hxmtsoft v2.07 的 hpipeline 输出）。26–100 keV 平均：官方 "
                f"{o['mean']:+.2f}%，本模型 {u['mean']:+.2f}%；按 15 个批次间的弥散，平均值的误差约 0.41% 和 0.13%。52 次合并后的能谱在 26–100 keV 两者相当，100 keV 以上的差别来自本模型的水平。")

    # ---------------------------------------------------------------- the half-yearly update
    if fig("v11_forward"):
        rows = {}
        for ln in open(SEALED_CARD, encoding="utf-8"):
            q = ln.split()
            if len(q) >= 9 and q[0].startswith("sealed_forward_2.product."):
                rows[q[0].split("product.")[1]] = (float(q[1]), float(q[6]))            # v1.0, v1.1 (summary rows of sealed run 4)
        s = new("半年更新 v1.1：封存的前向检验")
        T(s, 24, 66, 912, 28, [[("把抬轨后的半年放进拟合，在模型没见过的 2025-09 至 12 上检验：", {}), ("73 keV 以上回到 ±0.5% 以内，有代价", {"color": ORANGE, "bold": True})]], size=16)
        d.picture(s, fig("v11_forward"), 24, 100, 912, 300)
        pc = lambda v: "0.00%" if abs(v) < 0.005 else f"{v:+.2f}%".replace("-", "−")  # noqa: E731
        b = lambda k: f"{pc(rows['bias_' + k][0])} → {pc(rows['bias_' + k][1])}"  # noqa: E731
        T(s, 24, 408, 448, 112, [
            [("得到的：", {"bold": True, "color": NAVY}), (f"73–102、102–154、154–258 keV 的平均偏差 {b('73-102')}、{b('102-154')}、{b('154-258')}；能谱 χ²/自由度 {rows['chi2_dof'][0]:.2f} → {rows['chi2_dof'][1]:.2f}", {})],
            [("怎么检验的：", {"bold": True, "color": NAVY}), ("42 次空天区观测事先封存，判据先于读数写定，候选模型只读一次；拟合后 9 到 120 天，一个时期、一次变轨", {})]], size=12, color=INK, bullet=True, after=5)
        T(s, 488, 408, 448, 112, [
            [("付出的：", {"bold": True, "color": ORANGE}), (f"2025-03 之前的观测给出的流量误差大 {100 * (M('blank.product.inject_0.error') / 1.311 - 1):.1f}%，几项光变弥散大 3–7%；26–100 keV 平均 {b('26-100')}", {})],
            [("没有治好的：", {"bold": True, "color": ORANGE}), (f"50–73 keV 两个版本都给低（v1.1：{rows['bias_50-64'][1]:+.2f}%、{rows['bias_64-73'][1]:+.2f}%），27–35 keV 给高；拟合期之后给出的误差仍未经验证", {})]], size=12, color=INK, bullet=True, after=5)
        d.notes(s, "数字来自 docs/experiments/sealed-0004-card.txt（封存运行的汇总行；封存的评分卡不打开）和两个开发评分卡。闸门按规则给的是不通过；用户事先定的取舍规则 A（73 keV 以上成对的改善至少是其误差的三倍）满足，为 4.95 倍；用户 2026-12-12 决定发布。不作的声明：抬轨后的局限已经消除；拟合后 120 天以外；对源；机制。")
    if fig("line_region_by_month"):
        s = new("还不对的地方：64–73 keV 的线区在抬轨后逐月漂移")
        T(s, 24, 66, 912, 28, [[("半年平均看不出来，按月看从给高 1.6% 变到给低 0.3–0.6%：", {}), ("两个版本都有，原因不明", {"color": ORANGE, "bold": True})]], size=16)
        d.picture(s, fig("line_region_by_month"), 24, 100, 912, 300)
        T(s, 24, 408, 448, 112, [
            [("是什么：", {"bold": True, "color": NAVY}), ("64–73 keV（活化线区）的平均残差在 2025-03 抬轨后逐月上升，6 月前后变号", {})],
            [("更新治不了它：", {"bold": True, "color": ORANGE}), ("放进拟合后交叉预言仍是同样的走势；2025-09 之后两个版本都给低 0.7–0.8%", {})]], size=12, color=INK, bullet=True, after=5)
        T(s, 488, 408, 448, 112, [
            [("查过的：", {"bold": True, "color": NAVY}), ("增益离群的测量（不带这个趋势）；一个滞后的剂量量（分辨不了）；2024-05 的一次剂量台阶（前向数据里没有重现）", {})],
            [("怎么处理：", {"bold": True, "color": NAVY}), ("写明为已知局限，不给机制；线区的谱线分析按这个量级的系统误差读", {})]], size=12, color=INK, bullet=True, after=5)
        d.notes(s, "读数和事先的登记在 docs/readings/2026-12-12-shared-structure*.json、-h31-line-lag*.json、-h32-line-step-2024*.json。抬轨后已释放的 61 次空天区观测，默认产品。")


    # ---------------------------------------------------------------- how the model is built
    s = new("现阶段怎么做的：一个统一的数据驱动模型")
    T(s, 24, 66, 912, 28, [[("不再按经纬度网格查表、用盲探测器定标，而是", {}), ("让探测器自己的监测量逐秒告诉模型此刻的粒子环境", {"color": ORANGE, "bold": True})]], size=16, color=INK)
    y0, h = 104, 112
    rows = [("轨道与指向", "10 个量", "截止刚度、经纬度、升降轨、\r地球与太阳夹角、距 SAA 的时间"),
            ("探测器自身的监测量", "27 个", "反符合屏蔽、大事例、粒子监测器、\rCsI 与盲探测器各能段的计数率"),
            ("实测剂量历史", "8 个状态", "粒子监测器的剂量按 0.6 小时到 1 年\r的寿命累积，描述活化本底")]
    for i, (a, b, c) in enumerate(rows):
        y = y0 + i * (h + 12)
        d.card(s, 24, y, 262, h, fill=WHITE)
        T(s, 34, y + 8, 242, 26, [[(a, {"bold": True, "color": NAVY}), ("　" + b, {"color": ORANGE, "bold": True, "size": 13})]], size=15)
        T(s, 34, y + 38, 244, 68, c, size=12.5, color=MUTED, spacing=1.15)
        d.arrow(s, 290, y + h / 2, 322, y + h / 2)
    d.card(s, 326, y0, 318, 3 * h + 24, fill=DARK)
    T(s, 342, y0 + 12, 290, 24, "每秒、每个能道（39 道）的本底计数", size=14, color="C9D6EA")
    T(s, 342, y0 + 40, 290, 34, [[("活时间 × ", {}), ("[ 瞬时 + 活化 + 常数 ]", {"color": CYAN})]], size=20, color=WHITE, bold=True)
    items = [("瞬时项", "exp( f(轨道) + Σ γ·ln 监测量 )", "小网络描述轨道依赖；监测量以幂律进入，\r轨道衰减或抬升时预测跟着实测走"),
             ("活化项", "Σ w·剂量状态，w ≥ 0", "过 SAA 后的衰减、逐年累积的长寿命成分"),
             ("常数项", "c ≥ 0", "视场内的天空、本征放射性")]
    yy = y0 + 86
    for a, b, c in items:
        T(s, 342, yy, 290, 22, [[(a + "　", {"color": CYAN, "bold": True}), (b, {"color": WHITE})]], size=13.5)
        T(s, 342, yy + 22, 290, 40, c, size=11.5, color="AFC0DA", spacing=1.1)
        yy += 86 if a == "瞬时项" else 66
    d.arrow(s, 648, y0 + (3 * h + 24) / 2, 680, y0 + (3 * h + 24) / 2)
    d.card(s, 684, y0, 252, 3 * h + 24, fill=WHITE)
    T(s, 696, y0 + 10, 232, 26, "交付的产品", size=15, bold=True, color=NAVY)
    prod = ["可用时间内的本底能谱与光变（约为官方好时间的 2 倍）", "地球遮挡时段实测校正水平", "高能段联动定水平（可选）", "带协方差的误差模型", "超出训练范围时给出标记"]
    T(s, 696, y0 + 40, 232, 3 * h - 30, prod, size=13, color=INK, bullet=True, after=7, spacing=1.1)
    T(s, 24, 484, 912, 40, [[("训练与检验：", {"bold": True, "color": NAVY}), ("2017–2025 年 731 次空天区观测训练；每次观测都由没见过它的拟合来预测（三折交叉），另留封存集只在用户同意时打开", {})]], size=13, color=INK)
    d.notes(s, "模型：src/neubach/models/structured.py；基线 0050（E:/NeuBacH/m2_allm1）。10 个几何量、27 个监测量、8 个剂量状态、39 个能道。")

    # ---------------------------------------------------------------- how AI was used
    s = new("AI 怎么用的：带闸门的自我迭代闭环")
    T(s, 24, 66, 600, 28, [[("AI 不只是写代码：", {}), ("提出假设、做实验、被独立地评判、再决定下一步", {"color": ORANGE, "bold": True})]], size=16)
    # the loop: five steps in a row, a return arrow below
    steps = [("实验卡", "先写假设、机制、要变好和不许变的指标，登记后才能跑"),
             ("执行", "执行 agent 实现改动，只写新目录，基线不动"),
             ("独立评分", f"评估 agent 跑评分卡（{len(card)} 个指标）和闸门，按规则判"),
             ("质疑复核", "质疑 agent 专找“这个提升是假的”的理由"),
             ("记账", "通过或否决都进账本，更新待办，进入下一轮")]
    x0, w, g, y = 24, 110, 13, 108
    for i, (a, b) in enumerate(steps):
        x = x0 + i * (w + g)
        d.pill(s, x, y, w, 30, a, size=14)
        d.card(s, x, y + 38, w, 86, fill=WHITE)
        T(s, x + 4, y + 40, w - 8, 82, b, size=11, color=INK, spacing=1.1, anchor=3)
        if i < len(steps) - 1:
            d.arrow(s, x + w + 1, y + 15, x + w + g - 1, y + 15)
    xr = x0 + 5 * w + 4 * g
    yb = y + 140                                           # the way back: down from the last step, along, up into the first
    for xa, ya, xb, yb_, head in ((xr - w / 2, y + 126, xr - w / 2, yb, False), (xr - w / 2, yb, x0 + w / 2, yb, False), (x0 + w / 2, yb, x0 + w / 2, y + 127, True)):
        ln = s.Shapes.AddLine(xa, ya, xb, yb_)
        ln.Line.ForeColor.RGB = int("317DED", 16)
        ln.Line.Weight = 1.5
        ln.Line.DashStyle = 4
        if head:
            ln.Line.EndArrowheadStyle = 2
    T(s, x0 + 150, yb + 3, 300, 20, "每一轮的结论成为下一轮的起点（递归迭代）", size=11.5, color=ORANGE, align=2, bold=True)
    # the two roles above the loop
    d.card(s, 24, 300, 296, 92, fill=PALE, shadow=False)
    T(s, 34, 306, 280, 24, [[("导师 agent　", {"bold": True, "color": NAVY}), ("管方向", {"color": ORANGE, "bold": True})]], size=14)
    T(s, 34, 330, 280, 60, "每 3 张卡或一条线的预算用完就复核：\r这条线还值不值得做、离里程碑多远；\r它的“停”和“暂停”有约束力", size=11.5, color=INK, spacing=1.1)
    d.card(s, 332, 300, 290, 92, fill=PALE, shadow=False)
    T(s, 342, 306, 274, 24, [[("人　", {"bold": True, "color": NAVY}), ("管边界和取舍", {"color": ORANGE, "bold": True})]], size=14)
    T(s, 342, 330, 274, 60, "里程碑和验收标准、封存集何时打开、\r此长彼消时怎么选；\r其余由 AI 自己推进并记录在案", size=11.5, color=INK, spacing=1.1)
    T(s, 24, 404, 600, 120, [
        [("规则先于结果：", {"bold": True, "color": NAVY}), ("指标阈值在实验前写死并提交，不能事后改规则翻案", {})],
        [("角色互不共享上下文：", {"bold": True, "color": NAVY}), ("执行者不给自己打分，评估者不解释，质疑者只挑毛病", {})],
        [("物理优先：", {"bold": True, "color": NAVY}), ("先说出机制和检验方法才允许尝试；只在一个源上出现的提升不算", {})],
        [("全程留痕：", {"bold": True, "color": NAVY}), ("实验卡、评估报告、复核意见、决定全部进仓库", {})]], size=12.5, color=INK, bullet=True, after=4)
    # the numbers
    d.card(s, 640, 100, 296, 424, fill=DARK)
    T(s, 656, 112, 270, 22, "两周内（2026-11-27 至 12-11）", size=13, color="C9D6EA")
    T(s, 656, 134, 270, 76, [[("55", {"size": 66, "color": CYAN, "bold": True}), (" 个", {"size": 20, "color": WHITE, "bold": True})]], size=20, color=WHITE)
    T(s, 656, 214, 270, 22, "预先登记的实验", size=14, color=WHITE, bold=True)
    T(s, 656, 240, 270, 44, [[("15", {"color": CYAN, "bold": True, "size": 20}), (" 个通过闸门　", {}), ("37", {"color": ORANGE, "bold": True, "size": 20}), (" 个被否决", {})]], size=13, color=WHITE)
    ln = s.Shapes.AddLine(656, 292, 920, 292)
    ln.Line.ForeColor.RGB = int("5A4A33", 16)
    ln.Line.Weight = 0.75
    stats = [("4", "个角色：执行、评估、质疑、导师"), ("48", "份独立评估报告"), ("14", "次质疑复核　19 次导师复核"), ("3", "次打开封存集（均经用户同意）"), ("305", "次代码提交　197 个单元测试")]
    yy = 302
    for a, b in stats:
        T(s, 656, yy, 62, 30, a, size=19, color=CYAN, bold=True, align=3, anchor=3)
        T(s, 722, yy, 206, 30, b, size=12, color=WHITE, anchor=3)
        yy += 36
    T(s, 656, 488, 270, 30, "否决率约七成：闸门在替人把关，而不是替 AI 报喜", size=11.5, color="C9D6EA")
    d.notes(s, "数字来源：docs/experiments/LEDGER.md（55 个编号：15 accept、37 reject、另有基线、撤回、未评分各项）；docs/reviews（19 份导师复核）；*.skeptic.md 14 份、*.evaluator.md 48 份；git 自 2026-11-15 起 305 次提交；评分卡 286 个指标；单元测试 197 个。")

    # ---------------------------------------------------------------- limits and next stage
    s = new("现状与下阶段：v1.1 已发布")
    T(s, 24, 66, 912, 28, [[("目标是任何新观测都能直接用的本底：", {}), ("水平对、谱形对、误差真实、在源上成立", {"color": ORANGE, "bold": True})]], size=16)
    level = f"（1σ {min(stated):.1f}–{max(stated):.1f}%）" if stated else ""
    stages = [("已完成", "12 月 10–12 日", "v1.0 冻结，v1.1 发布", ["统一模型：一个模型覆盖 2017–2025 年；一条命令从约化数据到本底产品", "半年更新 v1.1：空天区拟合到 2025-08，对所有观测取代 v1.0", "封存的前向检验（2025-09 至 12，42 次，只读一次）：73 keV 以上回到 ±0.5% 以内", "与官方模型的比较全部用服务器 hpipeline 的真实输出"]),
              ("带着发布的", "写明在交付说明里", "已知局限", ["单次观测的水平写成系统误差" + level + "；逐次观测的验收照实报未达到", "拟合期之后给出的误差未经验证（封存集上能谱 χ²/自由度 1.35）", "50–73 keV 给低 0.7–0.8%，27–35 keV 给高 0.6%，线区逐月漂移，原因不明", "更新的代价：2025-03 之前的观测给出的流量误差大 4.4%"]),
              ("之后", "依赖外部条件", "下一次更新与扩展", ["每半年、或变轨后有了新的空天区时重拟合；这个封存集还剩一次读取", "单次观测水平的原因：有新的不依赖源的信息（如粒子监测器流量）才重开", "服务器上从 1L 数据的全流程、Crab 以外的硬源：未验证"])]
    x, w, g, y, h = 24, 296, 12, 104, 296
    for i, (tag, when, head, items) in enumerate(stages):
        xx = x + i * (w + g)
        d.card(s, xx, y, w, h, fill=WHITE if i != 1 else PALE)
        d.pill(s, xx + 12, y + 12, 84, 28, tag, fill=PILL if i < 2 else "7A8699", size=13)
        T(s, xx + 104, y + 12, w - 112, 28, when, size=12.5, color=MUTED, anchor=3)
        T(s, xx + 12, y + 50, w - 24, 30, head, size=17, bold=True, color=NAVY)
        T(s, xx + 12, y + 88, w - 24, h - 96, items, size=12, color=INK, bullet=True, after=6, spacing=1.08)
        if i < 2:
            d.arrow(s, xx + w + 1, y + 26, xx + w + g - 1, y + 26)
    d.card(s, 24, 414, 912, 110, fill=DARK)
    T(s, 40, 420, 880, 98, [[("需要团队支持的事项　", {"bold": True, "color": CYAN}), ("① 之后每半年释放的空天区数据（做下一次更新和前向检验）；② 2017–2018 年连续工程数据（1T/1K）的读权限，用来补全早期剂量历史；③ 官方软件侧的对接方式：以独立工具发布，还是并入 hxmtsoft。", {})]], size=14, color=WHITE, spacing=1.2, anchor=3)
    d.notes(s, "里程碑见 docs/roadmap.md。v1.1：实验卡 0057 和第 4 次封存运行（docs/experiments/sealed-0004-result.md），闸门不通过、用户事先定的取舍规则 A 满足，用户 2026-12-12 决定发布。单次观测水平这条线（L9）已停止。交付说明：docs/delivery/README.md。")

    # ---------------------------------------------------------------- the summary slide of the deck: its empty line
    last = d.pres.Slides(d.pres.Slides.Count)
    for sh in last.Shapes:
        if sh.HasTextFrame and "AI本底建模" in sh.TextFrame.TextRange.Text:
            tr = sh.TextFrame.TextRange
            for i in range(1, tr.Paragraphs().Count + 1):
                para = tr.Paragraphs(i)
                if para.Text.strip().startswith("AI本底建模"):
                    before = tr.Paragraphs(i - 1)
                    para.Text = "AI本底建模：" + CR + CR.join(a + b for a, b in SUMMARY)
                    n = tr.Paragraphs().Count
                    for j, (a, b) in zip((n - 1, n), SUMMARY):
                        q = tr.Paragraphs(j)
                        q.IndentLevel = before.IndentLevel
                        q.Font.Size, q.Font.Bold = before.Font.Size, False
                        q.Font.Color.RGB = before.Characters(before.Text.rstrip().__len__(), 1).Font.Color.RGB
                        lab = q.Characters(1, len(a))
                        lab.Font.Bold = True
                        lab.Font.Color.RGB = before.Characters(1, 1).Font.Color.RGB
                    break
            break

    d.close(save_as=out)
finally:
    for call in (lambda: d.pres.Close(), lambda: d.app.Quit()):
        try:
            call()
        except Exception:
            pass
    if os.path.exists(work):
        os.remove(work)
print("written", out)
