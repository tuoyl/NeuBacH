"""python stage_v9.py <template.pptx> <out.pptx> <figures dir> : the stage report in six slides (the user, 2026-12-14).

The outline and the problem slide of the deck stay as they are; then: the model and its physical components, the
comparison with the official model (level and usable time), spectra, light curves, how AI was used, the issued version
and what the next iteration has to solve; the deck's summary slide last. Every comparison is with the official model
(server hpipeline output); ours is the issued model (harness/baseline.json), cross-predicted.
Figures and numbers: scripts/report/stage_figures.py with --typical into <figures dir> (assess, spectra, curves,
curves_time, time), docs/delivery/facts.json and docs/experiments/sealed-0004-card.txt.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck import CYAN, DARK, INK, MUTED, NAVY, ORANGE, PALE, PILL, WHITE, Deck  # noqa: E402

src, out, figs = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__))
FACTS = os.path.join(HERE, "..", "..", "..", "docs", "delivery", "facts.json")
SEALED_CARD = os.path.join(HERE, "..", "..", "..", "docs", "experiments", "sealed-0004-card.txt")
work = os.path.splitext(out)[0] + ".work.pptx"
shutil.copyfile(src, work)
d = Deck(work)
T = d.text
CR = chr(13)
num = lambda name: json.load(open(os.path.join(figs, name + ".json"), encoding="utf-8"))  # noqa: E731
fig = lambda name: os.path.join(figs, name + ".png")  # noqa: E731

SUMMARY = [("HE新本底模型：", "单次观测本底水平偏差1.9%（官方）→0.7%，可用时间2倍，v1.1已发布；"),
           ("方法：", "AI智能体在“登记假设—独立评分—质疑复核”闭环中自我迭代，两周56个实验。")]

try:
    lay = d.layout(15)
    for i in range(d.pres.Slides.Count, 0, -1):          # keep the outline of section 3 (14), the problem slide (15) and the summary (17)
        if i not in (14, 15, 17):
            d.pres.Slides(i).Delete()
    at = 3

    def new(title):
        global at
        s = d.slide(at, title, lay)
        at += 1
        return s

    asx, sp, cu, tm, ct = num("assess"), num("spectra"), num("curves"), num("time"), num("curves_time")
    facts = json.load(open(FACTS, encoding="utf-8"))
    ol, ul = asx["official_low"], asx["ours_low"]
    po = cu["pooled"]
    srv = tm["server"]
    n = asx["observations"]
    sealed = {}
    for ln in open(SEALED_CARD, encoding="utf-8"):
        q = ln.split()
        if len(q) >= 9 and q[0].startswith("sealed_forward_2.product."):
            sealed[q[0].split("product.")[1]] = float(q[6])            # the issued model on the sealed forward set (summary rows)
    so = facts["single_observation"]
    stated = [so[k]["stated_level_error"]["unflagged"]["stated_median"] for k in ("blank", "blank_new")]

    # ---------------------------------------------------------------- 1 the model
    s = new("现阶段怎么做的：一个由物理成分组成的数据驱动模型")
    T(s, 24, 66, 912, 28, [[("不按经纬度网格查表、不靠盲探测器定标：", {}), ("探测器自己的监测量逐秒告诉模型此刻的粒子环境", {"color": ORANGE, "bold": True})]], size=16, color=INK)
    y0, h = 104, 112
    rows = [("轨道与指向", "10 个量", "截止刚度、经纬度、升降轨、\r地球与太阳夹角、距 SAA 的时间"),
            ("探测器自身的监测量", "27 个", "反符合屏蔽、大事例、粒子监测器、\rCsI 与盲探测器各能段的计数率"),
            ("实测剂量历史", "8 个状态", "粒子监测器的剂量按 0.6 小时到 1 年的寿命累积")]
    for i, (a, b, c) in enumerate(rows):
        y = y0 + i * (h + 12)
        d.card(s, 24, y, 232, h, fill=WHITE)
        T(s, 34, y + 8, 214, 26, [[(a, {"bold": True, "color": NAVY}), ("　" + b, {"color": ORANGE, "bold": True, "size": 12.5})]], size=14.5)
        T(s, 34, y + 40, 214, 68, c, size=13.5, color=MUTED, spacing=1.15)
    H = 3 * h + 24
    d.card(s, 290, y0, 486, H, fill=DARK)
    T(s, 306, y0 + 10, 456, 22, "每秒、每个能道（39 道，26–258 keV）的本底计数", size=13.5, color="C9D6EA")
    T(s, 306, y0 + 34, 456, 32, [[("活时间 × ", {}), ("[ 瞬时成分 + 活化成分 + 常数成分 ]", {"color": CYAN})]], size=19, color=WHITE, bold=True)
    comps = [("瞬时成分", "exp( f(轨道) + Σ γ·ln 监测量 )",
              "宇宙线和俘获粒子打在卫星上当场产生的本底。随地磁截止刚度和轨道位置变化；监测量以幂律进入，粒子环境变了（磁暴、轨道衰减或抬升），预言跟着实测走"),
             ("活化成分", "Σ w·剂量状态，w ≥ 0",
              "穿过 SAA 时探测器和卫星材料被质子活化，之后按各自寿命衰变（含 60–75 keV 的活化线）。用实测剂量的 8 个累积状态描述，从过 SAA 后几十分钟的衰减到逐年累积的长寿命成分"),
             ("常数成分", "c ≥ 0，不用任何输入", "不随轨道变的部分：视场内的宇宙 X 射线背景、探测器本征放射性")]
    yy = y0 + 76
    for (a, b, c), hh in zip(comps, (104, 104, 62)):
        d.card(s, 302, yy, 462, hh - 6, fill="13294F", shadow=False)
        T(s, 312, yy + 5, 442, 22, [[(a + "　", {"color": CYAN, "bold": True}), (b, {"color": WHITE})]], size=13.5)
        T(s, 312, yy + 28, 442, hh - 36, c, size=12.5, color="C9D6EA", spacing=1.1)
        yy += hh
    for i in range(3):                             # orbit and monitors feed the prompt part, the dose history the activation; the constant has no input
        d.arrow(s, 258, y0 + i * (h + 12) + h / 2, 302, (y0 + 110, y0 + 140, y0 + 232)[i], color="3D8BFF", weight=2.25)
    d.arrow(s, 780, y0 + H / 2, 806, y0 + H / 2)
    d.card(s, 810, y0, 126, H, fill=WHITE)
    T(s, 818, y0 + 10, 112, 24, "输出", size=15, bold=True, color=NAVY)
    T(s, 818, y0 + 40, 112, H - 50, ["本底能谱和光变", "各能道相关的误差（协方差）", "地球遮挡目标的时段实测校正水平", "超出训练范围时给标记"], size=12, color=INK, bullet=True, after=8, spacing=1.1)
    T(s, 24, 484, 912, 40, [[("训练与检验：", {"bold": True, "color": NAVY}), ("只用空天区（观测到的就是本底）训练；每次观测都由没见过它的拟合来预测（三折交叉），另留封存的观测只做一次性的前向检验", {})]], size=13, color=INK)
    d.notes(s, "模型：src/neubach/models/structured.py；发布的模型根见 harness/baseline.json。10 个几何量、27 个监测量、8 个剂量状态、39 个能道。")

    # ---------------------------------------------------------------- 2 better than the official model
    s = new("比官方模型好吗：单次观测更准，可用时间 2 倍")
    T(s, 24, 66, 912, 28, [[("空天区的真值已知（观测到的就是本底）：", {}), ("两个模型放在同样的观测上，和实测直接比", {"color": ORANGE, "bold": True})]], size=16)
    oh, uh = asx["official_high"], asx["ours_high"]
    near = asx["observations_where_ours_is_nearer"]
    pair = lambda a, b: [[(f"{a:.1f}%", {"color": ORANGE}), (" → ", {"color": MUTED, "size": 18}), (f"{b:.1f}%", {"color": NAVY})]]  # noqa: E731
    d.card(s, 24, 104, 572, 384, fill=WHITE)
    T(s, 38, 112, 544, 24, "改进一　单次观测的本底水平：弥散，官方 → 本模型", size=14.5, bold=True, color=NAVY)
    for x, band, o_, u_, nn in ((38, "26–100 keV", ol, ul, near["low"]), (318, "100–250 keV", oh, uh, near["high"])):
        T(s, x, 138, 100, 40, band, size=11.5, color=MUTED, bold=True, anchor=3)
        T(s, x + 92, 138, 180, 40, pair(o_["sd"], u_["sd"]), size=26, color=NAVY, bold=True, anchor=3)
        T(s, x, 178, 272, 18, f"超过 1% 的观测 {100 * o_['share_beyond_1']:.0f}% → {100 * u_['share_beyond_1']:.0f}%；{n} 次里 {nn} 次本模型更近", size=10, color=INK)
    d.picture(s, fig("level_bands"), 34, 200, w=552)
    T(s, 38, 426, 544, 56, [[("官方模型本身不差：", {"bold": True, "color": NAVY}), (f"全体平均接近无偏（26–100 keV {abs(ol['mean']):.1f}%，100–250 keV {oh['mean']:+.1f} ± {oh['error_of_mean']:.1f}%），自带的误差若看作各道共有，与实际偏差相符。差别在单次观测：它的水平弥散约 2%，本模型不到 1%；100 keV 以上本模型的弥散略大于低能段。", {})]], size=11, color=INK, spacing=1.08)
    d.card(s, 608, 104, 328, 384, fill=WHITE)
    T(s, 622, 112, 300, 24, "改进二　可用时间", size=14.5, bold=True, color=NAVY)
    T(s, 622, 138, 110, 50, [[("×", {"size": 22}), (f"{srv['ratio']:.1f}", {"color": NAVY})]], size=30, color=NAVY, bold=True, anchor=3)
    T(s, 726, 138, 200, 50, f"官方好时间 {srv['official_live_ks']:.0f} ks → 本模型可用时间 {srv['usable_ks']:.0f} ks（{srv['observations']} 次观测）", size=11, color=INK, spacing=1.1, anchor=3)
    d.picture(s, fig("time"), 618, 206, w=308)
    T(s, 622, 404, 300, 78, "2017–2025 年每年都在 2 倍左右；多出的时间里光变的误差同样真实", size=11.5, color=INK, spacing=1.1)
    T(s, 24, 494, 912, 30, [[("官方模型的数字全部是服务器上 hxmtsoft v2.07 的 hpipeline 的真实输出，比较在官方好时间内做；本模型每次观测由没见过它的拟合预测。", {"color": MUTED})]], size=11.5, color=INK)
    d.notes(s, f"{n} 次空天区观测，{asx['years'][0]}–{asx['years'][-1]} 年，在官方好时间内：out/report/stage_v11/assess.json、curves.json、time.json（scripts/report/stage_figures.py）。"
               f"26–100 keV 官方模型平均 {ol['mean']:+.2f}%，本模型平均 {ul['mean']:+.2f}%；100–250 keV 官方 {oh['mean']:+.2f} ± {oh['error_of_mean']:.2f}%，本模型 {uh['mean']:+.2f} ± {uh['error_of_mean']:.2f}%（正号是模型给低）。102–154 和 154–258 keV 分开看：官方弥散 {asx['official_h1']['sd']:.1f}% 和 {asx['official_h2']['sd']:.1f}%，本模型 {asx['ours_h1']['sd']:.1f}% 和 {asx['ours_h2']['sd']:.1f}%。可用时间：有服务器输出的 {srv['observations']} 次观测；全部 {tm['observations']} 次空天区按本模型自己的好时间判据是 {tm['ratio_of_sums']:.2f} 倍。")

    # ---------------------------------------------------------------- 3 spectra
    s = new("能谱直接对比：三次典型观测，官方好时间内")
    T(s, 24, 66, 912, 28, [[("上：实测谱与两个本底模型；下：del =（实测 − 模型）/ 误差。", {}), ("官方的点上下散开，本模型贴近零线", {"color": ORANGE, "bold": True})]], size=16)
    d.picture(s, fig("spectra"), 62, 98, h=380)
    ex = sp["examples"]
    T(s, 24, 488, 912, 36, [[("怎么选的：", {"bold": True, "color": NAVY}), (f"官方好时间不少于 2 ks 的观测，按“官方的水平偏差 − 本模型的水平偏差”排序，取下四分位、中位、上四分位三次，不挑结果。", {}),
                             ("误差 = 实测的计数误差与各模型文件自带的误差平方和开方；官方自带的误差大（每道约 2–3%），所以它的 del 并不大，差别在水平和各道的散布上。", {"color": MUTED})]], size=11, color=INK, spacing=1.08)
    d.notes(s, "三次观测及其数字见 out/report/stage_v11/spectra.json：" + "；".join(f"{o}：水平偏差 官方 {v['level_official']:+.1f}% 本模型 {v['level_ours']:+.1f}%，各道残差均方根 {v['rms_official']:.1f}% 和 {v['rms_ours']:.1f}%" for o, v in ex.items())
               + f"。全部 {n} 次观测里 {sp['rms_smaller_with_ours']} 次本模型各道残差的均方根更小。")

    # ---------------------------------------------------------------- 4 light curves
    s = new("光变直接对比：同样三次观测，真实时间轴")
    T(s, 24, 66, 912, 28, [[("26–100 keV；色带是各自给出本底的时间。", {}), ("本模型覆盖的时间约 2 倍，残差更小", {"color": ORANGE, "bold": True})]], size=16)
    d.picture(s, fig("curves_time"), 40, 96, h=400)
    ce = ct["examples"]
    T(s, 24, 498, 912, 28, [[("好时间不拼接，1 s 一点；残差栏是实测/模型 − 1，64 s 一点。三次观测的 64 s 残差均方根：", {}),
                             ("；".join(f"官方 {v['rms_64s_official']:.1f}% 对本模型 {v['rms_64s_ours']:.1f}%" for v in ce.values()), {"bold": True, "color": NAVY}),
                             ("（各自在自己给出本底的时间内）。", {})]], size=11, color=INK)
    d.notes(s, "out/report/stage_v11/curves_time.json。官方：helcgen 的 1 s 光变和 hebkgmap 的本底光变，在 hpipeline 的好时间内；本模型：默认产品，在它自己的可用时间内。"
               + "；".join(f"{o}：官方好时间 {v['official_good_s'] / 1e3:.1f} ks，本模型可用时间 {v['usable_s'] / 1e3:.1f} ks" for o, v in ce.items()))

    # ---------------------------------------------------------------- 4b light curves of all observations, both bands
    hb = num("high_band_curves")
    s = new("光变对比：全部观测，100 keV 以上也一样")
    T(s, 24, 66, 912, 28, [[(f"{hb['observations']} 次空天区观测、官方好时间内的全部时间点（64 s 一点）：", {}), ("两个能段本模型的残差都窄一半以上", {"color": ORANGE, "bold": True})]], size=16)
    d.picture(s, fig("high_band_curves"), 60, 100, w=840)
    hi, lw = hb["high"], hb["check_26-100"]
    T(s, 24, 440, 912, 86, [
        [("超出计数涨落的残差：", {"bold": True, "color": NAVY}), (f"26–100 keV 官方 {lw['official']['beyond_counting']:.1f}% → 本模型 {lw['ours']['beyond_counting']:.1f}%；100–250 keV 官方 {hi['official']['beyond_counting']:.1f}% → 本模型 {hi['ours']['beyond_counting']:.1f}%。扣掉每次观测自己的平均后（只看观测内的变化）：100–250 keV {hi['official']['beyond_counting_inside']:.1f}% → {hi['ours']['beyond_counting_inside']:.1f}%", {})],
        [("比较是怎么做的：", {"bold": True, "color": NAVY}), ("官方的 100–250 keV 是 hpipeline 两个能段光变之差；本模型在这一段关掉了“高能段联动”（默认产品用观测自身 154–258 keV 的计数跟随观测内的变化，拿它和同一段计数比不公平）。不关联动、只看 102–154 keV，本模型是 " + f"{hb['high_default_102-154']['ours']['beyond_counting']:.1f}%", {})]], size=11.5, color=INK, bullet=True, after=5, spacing=1.08)
    d.notes(s, "out/report/stage_v11/high_band_curves.json（scripts/report/high_band_curves.py）。26–100 keV 一栏与 curves.json 的数字一致（核对）。本模型在 102–258 keV 的光变不给误差，所以这里只比残差和计数涨落，不比残差/误差。")

    # ---------------------------------------------------------------- 5 how AI was used
    s = new("AI 怎么用的：带闸门的自我迭代闭环")
    T(s, 24, 66, 912, 28, [[("AI 不只是写代码：", {}), ("提出假设、做实验、被独立地评判、再决定下一步", {"color": ORANGE, "bold": True}), ("　下面是一个真实的例子：地球遮挡监测量", {"color": MUTED, "size": 13})]], size=16)
    steps = [("提出机制", "先说机制和检验，再动手",
              [[("现象：", {"bold": True}), ("拟合期之后，64–73 keV 的本底偏 1–2%，像一条假谱线", {})],
               [("想法：", {"bold": True}), ("目标被地球挡住时，同一批探测器只看到本底。这时的“实测 / 预言”就是模型此刻错了多少，而且任何源都读不到它", {})]]),
             ("先量关联", "不改模型，先看信号在不在",
              [[("79 次空天区观测：看得见目标时的残差，与被遮挡时的残差", {})],
               [("相关 0.80", {"bold": True, "color": NAVY, "size": 17})],
               [("两者的固定差也有解释：对着地球时少了宇宙 X 射线背景，多了大气反照", {})]]),
             ("实现", "只写新模块，原模型不动",
              [[("逐能道用遮挡时的残差修正预言，按计数误差收缩", {})],
               [("遮挡数据不足 600 s 不修；高压降低的时段认出来并剔除", {})]]),
             ("验证", "在模型没见过的观测上",
              [[("51 次空天区，逐观测误差（26–100 keV）", {"bold": True})],
               [("0.88% → 0.62%", {"bold": True, "color": NAVY, "size": 17})],
               [("线区的偏差 +1.2% → 0.0%", {})],
               [("Crab 上不经响应的比较同向改善（修正从未用过 Crab）", {})]]),
             ("记账，下一轮", "结论和没解决的都记下",
              [[("进入默认产品，沿用至今", {})],
               [("没解决的：没有遮挡数据的观测不修正，带标记", {})],
               [("这类检验后来固定成流程：另一个 agent 评分、再一个专门质疑", {"color": ORANGE})]])]
    x0, w, g, y = 24, 172, 13, 102
    for i_, (a, b, c) in enumerate(steps):
        x = x0 + i_ * (w + g)
        d.pill(s, x, y, w, 30, a, size=14.5)
        T(s, x, y + 33, w, 18, b, size=10.5, color=MUTED, align=2)
        d.card(s, x, y + 56, w, 232, fill=WHITE)
        T(s, x + 8, y + 62, w - 16, 222, c, size=12.5, color=INK, after=7, spacing=1.1)
        if i_ < len(steps) - 1:
            d.arrow(s, x + w + 1, y + 15, x + w + g - 1, y + 15)
    xr, yb = x0 + 5 * w + 4 * g, y + 300
    for xa, ya, xb, yb_, head in ((xr - w / 2, y + 290, xr - w / 2, yb, False), (xr - w / 2, yb, x0 + w / 2, yb, False), (x0 + w / 2, yb, x0 + w / 2, y + 291, True)):
        ln = s.Shapes.AddLine(xa, ya, xb, yb_)
        ln.Line.ForeColor.RGB = int("317DED", 16)
        ln.Line.Weight = 1.5
        ln.Line.DashStyle = 4
        if head:
            ln.Line.EndArrowheadStyle = 2
    T(s, x0 + 306, yb + 3, 300, 18, "每一轮的结论是下一轮的起点", size=11.5, color=ORANGE, align=2, bold=True)
    keys = [("规则先于结果", "判据在实验前写定，不能事后改规则翻案"), ("角色分开", "执行者不给自己打分；导师 agent 管方向，它的“停”有约束力"), ("人管边界", "验收标准、封存数据何时打开、此长彼消时怎么选")]
    for i_, (a, b) in enumerate(keys):
        x = 24 + i_ * 308
        d.card(s, x, 428, 296, 46, fill=PALE, shadow=False)
        T(s, x + 10, 430, 92, 42, a, size=12.5, bold=True, color=NAVY, anchor=3)
        T(s, x + 102, 430, 188, 42, b, size=10.5, color=INK, anchor=3, spacing=1.05)
    d.card(s, 24, 482, 912, 42, fill=DARK, shadow=False)
    T(s, 40, 484, 880, 38, [[("两周多：", {"color": "C9D6EA"}), ("56", {"color": CYAN, "bold": True, "size": 20}), (" 个预先登记的实验，约三分之二被闸门否决　", {}), ("31", {"color": CYAN, "bold": True, "size": 20}), (" 次导师复核　", {}),
                             ("4", {"color": CYAN, "bold": True, "size": 20}), (" 次打开封存数据（均经人同意）　", {}), ("闸门在替人把关，而不是替 AI 报喜", {"color": ORANGE, "bold": True})]], size=12, color=WHITE, anchor=3)
    d.notes(s, "例子：地球遮挡监测量，docs/plan.md 8.20 节（2026-11-24），模块 neubach.products.occultation。79 次空天区上 r_view = −1.23% + 0.77 r_occ，相关 0.80。51 次拟合期之后的空天区（当时的树模型没见过），可用时间："
               "26–100 keV 平均 / 逐观测误差 +0.09 / 0.88% → −0.07 / 0.62%，64–73 keV +1.24 / 1.11% → 0.00 / 0.61%。修正的截距和斜率是在这同一批观测上定的，所以独立的检验是 Crab：12 次观测两两净谱之比的 χ²（不经响应）平均 166 → 95。"
               "这个例子早于“登记—独立评分—质疑复核”的流程（12 月初建立），没有经过闸门；数字来自当时的记录，不是 v1.1 评分卡上的数。下面三条和统计数字说的是此后的流程：docs/experiments/LEDGER.md、docs/reviews、harness/sealed_log.jsonl。")

    # ---------------------------------------------------------------- 6 the issued version and what comes next
    s = new("现阶段：v1.1 已发布；下一轮要解决的不足")
    T(s, 24, 66, 912, 28, [[("目标是任何新观测都能直接用的本底：", {}), ("水平对、谱形对、误差真实、在源上成立", {"color": ORANGE, "bold": True})]], size=16)
    d.card(s, 24, 104, 400, 420, fill=WHITE)
    d.pill(s, 36, 116, 110, 28, "已发布 v1.1", size=13)
    T(s, 154, 116, 262, 28, "2026-12-12", size=12.5, color=MUTED, anchor=3)
    T(s, 36, 152, 376, 26, "发布的内容", size=15, bold=True, color=NAVY)
    T(s, 36, 180, 376, 96, ["一个统一模型覆盖 2017–2025 年（空天区拟合到 2025-08）", "一条命令从约化数据到本底能谱、光变和它们的误差", "误差可直接在 XSPEC 里使用（表模型加先验）", "使用说明写明适用范围和已知局限"], size=12, color=INK, bullet=True, after=4, spacing=1.08)
    T(s, 36, 282, 376, 26, "系统误差，与官方模型比", size=15, bold=True, color=NAVY)
    T(s, 36, 310, 376, 206, [
        [("单次观测的本底水平（26–100 keV）：", {"bold": True}), (f"1σ 约 {min(stated):.1f}–{max(stated):.1f}%（没有地球遮挡时段时约 1%），官方模型 {ol['sd']:.1f}%；产品文件自己写明这一项，实际偏差与给出的误差相符", {})],
        [("各能段的平均：", {"bold": True}), (f"拟合期内 ±0.2% 以内；模型没见过的 2025-09 至 12（42 次封存观测）73 keV 以上在 ±0.25% 以内，50–73 keV 偏低 {sealed['bias_50-64']:.1f}–{sealed['bias_64-73']:.1f}%", {})],
        [("可用时间：", {"bold": True}), (f"官方好时间的约 {srv['ratio']:.0f} 倍", {})],
        [("代价：", {"bold": True, "color": ORANGE}), ("变轨后要等新的空天区进入拟合（每半年更新一次），73 keV 以上的平均水平才回到位", {})]], size=12, color=INK, bullet=True, after=5, spacing=1.08)
    d.arrow(s, 428, 314, 446, 314)
    d.card(s, 450, 104, 486, 420, fill=PALE)
    d.pill(s, 462, 116, 110, 28, "下一轮", fill="7A8699", size=13)
    T(s, 580, 116, 344, 28, "递归改进要解决的不足", size=15, bold=True, color=NAVY, anchor=3)
    cols = [("不足", 462, 150), ("怀疑的方向", 616, 150), ("需要引入的数据", 780, 144)]
    for a, x, w_ in cols:
        T(s, x, 150, w_, 20, a, size=12, bold=True, color=MUTED)
    todo = [("单次观测还不够", f"整条谱一起偏 {min(stated):.1f}–{max(stated):.1f}%，逐次观测的验收标准未达到",
             "18 个探测器按比例一起动：是全体共有的粒子环境状态，现有监测量没有带上。已排除空间天气指数、卫星朝向、少数探测器、模型的各个输入",
             "粒子监测器的分能道流量；HE 上注参数（阈值、高压）的变更记录"),
            ("线区随变轨漂移", "64–73 keV 在 2025-03 抬轨后逐月漂移，从给高 1.6% 逐月变到给低 0.3–0.6%，放进拟合也没有消除",
             "活化线与连续谱对轨道高度的依赖不同，现在的剂量状态没有分开；原因未确认",
             "每半年释放的空天区；2017–2018 年连续工程数据（1T/1K），补全早期剂量历史"),
            ("拟合期之后的误差", "新数据上给出的误差未经验证（能谱 χ²/自由度 1.35）",
             "同一时期各次观测共有的偏移没有进误差模型",
             "更多拟合期之后的空天区；第二个硬源上验证源的修正")]
    yy = 174
    for a, b, c, e in todo:
        d.card(s, 458, yy, 470, 108, fill=WHITE, shadow=False)
        T(s, 466, yy + 6, 144, 22, a, size=13, bold=True, color=ORANGE)
        T(s, 466, yy + 30, 144, 74, b, size=10.5, color=INK, spacing=1.06)
        T(s, 616, yy + 8, 158, 96, c, size=10.5, color=INK, spacing=1.06)
        T(s, 780, yy + 8, 142, 96, e, size=10.5, color=NAVY, spacing=1.06, bold=True)
        yy += 114
    d.notes(s, "发布：docs/delivery/README.md，标签 v1.1。封存的前向检验：docs/experiments/sealed-0004-result.md（42 次观测，只读一次）。“怀疑的方向”是推测，没有一条被确认；排除过的见 docs/decisions.md。"
               "单次观测水平和线区两条线已由导师停止，等这里列的数据才重开。需要团队支持：粒子监测器流量和上注参数记录、2017–2018 年工程数据的读权限、官方软件侧的对接方式。")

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
                    m = tr.Paragraphs().Count
                    for j, (a, b) in zip((m - 1, m), SUMMARY):
                        q = tr.Paragraphs(j)
                        q.IndentLevel = before.IndentLevel
                        q.Font.Size, q.Font.Bold = before.Font.Size, False
                        q.Font.Color.RGB = before.Characters(before.Text.rstrip().__len__(), 1).Font.Color.RGB
                        lab = q.Characters(1, len(a))
                        lab.Font.Bold = True
                        lab.Font.Color.RGB = before.Characters(1, 1).Font.Color.RGB
                    break
            break

    # ---------------------------------------------------------------- backup: errors, loss, inputs of the components
    tr = num("training")["fits"]
    s = d.slide(d.pres.Slides.Count + 1, "备份：误差、损失函数、三个成分的输入", lay)
    cols = [(24, 300), (334, 300), (644, 292)]
    for (x, w_), head in zip(cols, ("每个能道的误差怎么给", "损失函数与收敛", "三个成分各依赖什么输入")):
        d.card(s, x, 70, w_, 454, fill=WHITE)
        T(s, x + 12, 78, w_ - 24, 24, head, size=15, bold=True, color=NAVY)
    x, w_ = cols[0]
    T(s, x + 12, 108, w_ - 24, 410, [
        [("只给系统误差：", {"bold": True}), ("本底文件的 STAT_ERR 为 0，SYS_ERR 是每道的相对误差（1σ）。观测计数的统计误差在源谱里，拟合时两者一起用", {})],
        [("来源是实测：", {"bold": True}), ("每次空天区观测由没见过它的拟合预言，残差里超出计数涨落的部分就是模型的误差", {})],
        [("形式是协方差：", {"bold": True}), ("大部分误差是很多道共有的，写成 11 个形状（水平、斜率、增益、各条线、联动）加每道独立的一部分。只用对角的 SYS_ERR 不够：流量的实际偏差会是给出误差的 2.6 倍", {})],
        [("验证：", {"bold": True}), ("拟合期内能谱 χ²/自由度 0.98 和 0.97；拟合期之后 1.35，未经验证", {"color": ORANGE})],
        [("光变：", {"bold": True}), ("每个能段一个相对系统误差（空天区实测），与计数误差平方相加", {})]], size=11.5, color=INK, bullet=True, after=6, spacing=1.08)
    x, w_ = cols[1]
    T(s, x + 12, 108, w_ - 24, 112, [
        [("损失：", {"bold": True}), ("泊松似然。每秒每道的期望计数 λ =（这一秒的活时间）×（模型预言的计数率）；损失 = λ − 实测计数 × ln λ，39 道、所有秒求和；没有正则项", {})],
        [("优化：", {"bold": True}), ("Adam，学习率先升后降到零；固定 120 轮，取最后一轮，不是损失最低的一轮", {})],
        [("四个种子：", {"bold": True}), ("同样的数据和设置，只换随机数（网络初值、分批顺序）拟合四次，预言取四次的平均", {})]], size=11, color=INK, bullet=True, after=4, spacing=1.06)
    d.picture(s, fig("training"), x + 34, 236, w=w_ - 68)
    worst, bestl = max(v["last_minus_lowest"] for v in tr.values()), min(v["last_minus_lowest"] for v in tr.values())
    T(s, x + 12, 400, w_ - 24, 120, [[("收敛：", {"bold": True, "color": ORANGE}), (f"验证损失在第 {min(v['lowest_epoch'] for v in tr.values())}–{max(v['lowest_epoch'] for v in tr.values())} 轮最低，之后回升，到最后一轮比最低值高 {bestl:.1f}–{worst:.1f}"
                                         f"（第一轮高 {tr['all']['first_minus_lowest']:.1f}）：有过拟合，种子之间差别大，一个种子最后比第一轮还差。不取最低一轮是因为它由噪声决定（实验 24），改用固定轮数加种子平均。尚未进一步处理", {})]], size=11, color=INK, spacing=1.08)
    x, w_ = cols[2]
    T(s, x + 12, 108, w_ - 24, 410, [
        [("瞬时成分", {"bold": True, "color": NAVY})],
        "轨道与指向 10 个量：截止刚度、经纬度、升降轨、指向对地球边缘的仰角、太阳角、是否日照、距上次和下次 SAA 的时间",
        "监测量 27 个：反符合屏蔽、大事例、粒子监测器、CsI 各能段、盲探测器各能段；其中 15 个自己带活化，先用剂量状态扣掉活化部分再进入",
        [("活化成分", {"bold": True, "color": NAVY})],
        "只依赖 8 个剂量状态：粒子监测器的剂量按 0.6 小时到 1 年的寿命累积；权重非负",
        [("常数成分", {"bold": True, "color": NAVY})],
        "不依赖任何输入：每个能道一个非负常数"], size=11.5, color=INK, after=6, spacing=1.08)
    d.notes(s, "模型：src/neubach/models/structured.py；拟合：scripts/m2/fit.py（--epochs 120 --last）；验证损失：模型根 fits/all*/log.json（scripts/report/training_curve.py）；误差：src/neubach/products/background.py 和 docs/delivery/README.md 第 3 节。")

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
