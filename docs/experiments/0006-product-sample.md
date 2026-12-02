# 0006　定标定在产品自己代表的样本上（树是 0005 的，不重训）

**判定：不通过（reject），不例外采纳。** 基线不变（`D:/NeuBacH/runs/0002-lightcurve-error-cut`）。
两处改动各自做到了卡里说的事（误差标定和偏差回到基线附近），0005 变差的 18 项里有 10 项恢复；但还有 10 项变差，其中 7 项卡里没有料到，一个对照量超出容差。

- 实验卡登记于 2026-12-02 11:41:30（哈希 `9e010af4e4c894c1586f8f7b`）；定标 11:43–12:14；候选评分卡 12:15–12:37，`D:/NeuBacH/runs/0006-product-sample`
- 候选模型目录 `D:/NeuBacH/y17_25r_c`（只有 `models_live`；树、`features.json`、`reference.json`、`exposure_loss.json` 与 `D:/NeuBacH/y17_25r` 逐字节相同，验收者核对过）
- 图：`out/harness/scorecard_0006_product_sample.png`；验收者的报告原文：`0006-product-sample.evaluator.md`

## 做了什么

1. `neubach.products.background.blind_flagged`：列出产品会标记“盲探测器偏离预言”的观测（规则就是产品里的那条，3σ，没有改）。单元测试一项。
2. `scripts/cross_year/calibration_sample.py`（新）：把这些观测写进 `<models>/calibration_sample.json`，并用其余观测重建好时间的误差模型。700 次里列出 9 次：P0501293093（2023）、P0601293107、117–122（2024-07/08）、P0701293021（2024-11）。
3. `tie_fit.py`、`occult_fit.py`：模型目录里有这个清单时，清单里的观测不参与联动斜率、光变误差、遮挡拟合和各误差模型。`occult_fit.py --product-seconds`：视场内的计数取可用时间、预言按“变化联动”处理（默认产品保留的秒），不再取官方好时间。没有清单、不带选项时两个脚本的行为不变。
4. 在新目录里依次跑 `calibration_sample.py`、`tie_fit.py`、`occult_fit.py --product-seconds`、`aperture_fit.py`、`tie_fit.py --product-lightcurve`。`retrain_all.sh` 没有改，判不通过后也无须撤回。

## 判定（`verdict.json`）

两条原因：10 个受保护的指标变差；对照量 `blank.product.inject_10.error` 移动 0.113 mCrab（允许 0.08）。

三个目标都达到：`crab_after.trees.chi2_dof` 17.51 → 2.49（要求改善 8.0，100% 的重抽样），`crab_after.product.chi2_dof` 3.18 → 2.27（要求 0.8，98.3%），`blank.product.sigma_27-35` 0.979% → 0.887%（要求 0.05，100%）。
其余三个对照量在容差内：`blank.product.time_ratio` 移动 0.002，`blank.product.chi2_dof` 0.003（0.953 → 0.950），`blank.product.bias_26-100` 0.030（−0.068% → −0.098%）。
绝对标准：候选 11 / 16，基线 12 / 16。得到 `blank.product.sigma_26-100`（0.715% → 0.700%）；失去 `crab_tested.product.chi2_dof`（1.11 → 1.27，要求 ≤ 1.2）和 `crab_tested.product.index_scatter`（0.0033 → 0.0041）。

## 卡里的预言，逐条对照

| 预言 | 基线 | 0005 | 0006 | 结果 |
|---|---|---|---|---|
| `blank.product.chi2_dof` 回到基线 ±0.05 | 0.953 | 0.896 | 0.950 | 成立 |
| `blank.product.bias_26-100` 在 −0.10% 到 0 之间 | −0.068% | −0.165% | −0.098% | 成立（勉强） |
| `crab_tested.product.lc_chi2_bin` 从 0.743 回升到 0.80 附近 | 0.799 | 0.743 | 0.797 | 成立 |
| `blank.product.inject_10.error` 回到 1.52 ± 0.08 mCrab | 1.518 | 1.765 | 1.631 | **不成立**（只回来一半） |
| `crab_after.trees.chi2_dof` “保持 2.30 不变” | 17.51 | 2.297 | 2.490 | **卡里写错了**：树没变，但 χ² 用的误差模型变小了，χ² 随之变大 |
| 事先点名会留下的三项（`crab_tested.product.lc_beyond_3`、`product_level` 的两个弥散） | | | | 都留下了 |

没料到的七项：三个注入误差（1.51 → 1.62、1.52 → 1.63、1.58 → 1.70 mCrab）；`blank.product_level.bias_26-100`（−0.061% → −0.124%）和 `bias_50-64`（−0.065% → −0.193%）；`crab_tested.trees.lc_chi2_bin`（0.767 → 0.735）；`crab_tested.product.chi2_dof`（1.11 → 1.27，0005 是 1.16）。

## 读法

1. **两处改动是对的，留着。** 不用被标记的 9 次之后，前三年空天区的 χ²/道、光变的 z（`lc_z_good` 1.009 → 0.895 → 0.976）、Crab 的光变误差都回到基线附近；偏置定在产品的秒上之后，偏差回到容差之内。
2. **剩下的问题指向同一件事：前后两个时期的定标量不一样，一套定标两头都不贴。**
   - 误差：0006 里 2020-10 之后的空天区 `blank_new.product.chi2_dof` 是 1.09、`lc_z_good` 1.18（误差偏小），前三年的注入拟合的拉偏量是 0.97（误差偏大）。同一套误差模型，前面嫌大，后面嫌小。
   - 遮挡偏置的谱形：训练期内的 Crab，两次观测之间的净谱之比（不经过响应、不经过误差模型）`pair_chi2` 是变好的（136 → 128），而对“幂律 × 响应”的 χ²/dof 变差（1.11 → 1.27，误差模型反而略大）。各次观测共有的一个谱形偏移才会这样：全时期定出的偏置谱与前三年定出的逐道相差 0.1%–0.2%，66–70 keV 那一道相差 0.6%（+0.8% 对 +0.2%；两份 `occult_fit.log` 的逐道偏置），折到 Crab 的净谱上是 0.1%–0.4%，与 Crab 每道的统计误差同量级。这是推断，0007 用训练期内的 Crab 直接检验。
   - `product_level` 的偏差和弥散、`crab_tested.trees.lc_chi2_bin` 同理：联动斜率和光变误差也是全时期合起来定的。
3. **所以下一步不是再调样本，而是定标分时期**（实验 0007）：2020-06 的数据空档之前和之后各定一套（联动、遮挡、误差模型、光变误差），产品按观测的时间取用，新观测用最近的一套。树仍是全时期训练的一套。这也是滚动重训在实际使用中自然的做法。独立的检验是定标没有用到的 Crab：`crab_tested.product.chi2_dof` 应回到基线的 1.11 附近，`crab_after.*` 不应变差。

## 对验收者所列疑点的回答

1. `crab_after.trees.chi2_dof` 没有保持 2.30：卡里的话错了，见上表。预言逐字节相同（验收者第 3 项核对），变的是 `error_model.npz`（少了 9 次被标记的观测，逐道 1σ 中位数 1.45% → 1.38%）。
2. 0005 与 0006 之间只用树的指标有差别：同一原因，凡是用到误差模型或光变误差的指标（χ²、`lc_z`、`lc_chi2_bin`、带误差加权的拟合量）都会变；不用误差的量（水平、形状、`lc_sigma_good`、`lc_beyond_3`、`flagged`）逐位相同，与此一致。
3. 没点名而变差的七项：见上，卡的预言不完整。
4. 代码哈希与登记时相同：`src/` 里的函数 `blind_flagged` 和它的测试是登记前几分钟写的，脚本（`scripts/` 不在哈希范围内）是登记后写的；没有提交记录，无法由第三方核实。
5. `tie.json` 在评分卡开始前一分钟写完：定标脚本结束后才启动的验收，期间没有进程在写。

## 不例外采纳的理由

例外要求对照量不动、没有受保护的指标变差，两条都不满足。候选目录 `D:/NeuBacH/y17_25r_c` 保留，0007 在它的做法上继续。
