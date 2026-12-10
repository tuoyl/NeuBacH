# 现状（由基线评分卡生成，不要手改）

- 基线：0007: the trees of 0005 with calibrations by era (before and after the gap of 2020)
- 运行目录：`D:/NeuBacH/runs/0007-calibration-by-era`，生成于 2026-12-02T13:23:07
- 代码 `c6acb6bebf435587abf1b82f`，模型 `494dc73a3fd9511e63465cc1`，提交 `5b7c395`（另有 0 个未提交的文件）
- 单元测试：139 passed in 105.99s (0:01:45)
- 一页图：`D:/NeuBacH/runs/0007-calibration-by-era/scorecard.png`

± 后面是对观测自举的 1σ。指标的含义见 `docs/harness.md` 第 2 节。

## 绝对标准：12 / 16 项达标

- 达标　`tests.failed` = 0（要求 0 – 0）
- 达标　`blank.product.sigma_26-100` = 0.681% ± 0.038（要求 ≤ 0.7）
- 达标　`blank.product.sigma_64-73` = 0.881% ± 0.053（要求 ≤ 1）
- 达标　`blank.product.bias_26-100` = -0.054% ± 0.042（要求 -0.2 – 0.2）
- 达标　`blank.product.chi2_dof` = 0.971 ± 0.021（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_good` = 1.01 ± 0.027（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_added` = 1.01 ± 0.042（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_after` = 1.02 ± 0.055（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.pull` = 1.03 ± 0.039（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.bias` = -0.0189 sigma ± 0.059（要求 -0.2 – 0.2）
- 达标　`blank.product.time_ratio` = 2.13x ± 0.05（要求 ≥ 2）
- **未达标**　`crab_tested.product.chi2_dof` = 1.29 ± 0.068（要求 ≤ 1.2）
- 达标　`crab_tested.product.index_scatter` = 0.00326 ± 0.001（要求 ≤ 0.004）
- **未达标**　`crab_tested.product.lc_chi2_bin` = 0.821 ± 0.029（要求 0.85 – 1.15）
- **未达标**　`crab_after.product.chi2_dof` = 2.13 ± 0.48（要求 ≤ 1.5）
- **未达标**　`crab_after.product.index_scatter` = 0.00516 ± 0.0016（要求 ≤ 0.004）

## 空天区 2017-11 至 2020-06，只用树（官方好时间）（289 次观测）

- 水平：`sigma_26-100` 1% ± 0.041；`bias_26-100` 0.0612% ± 0.061；`lc_sigma_good` 1.13% ± 0.037；`lc_beyond_3` 1.6% ± 0.25
- 谱形：`sigma_64-73` 1.32% ± 0.11；`shape_line` 1.14% ± 0.083；`shape_tilt` 0.765% ± 0.036
- 误差真实：`chi2_dof` 0.963 ± 0.02；`lc_z_good` 0.993 ± 0.026

## 空天区 2017-11 至 2020-06，默认产品（可用时间＋遮挡监测＋联动）（297 次观测）

- 水平：`sigma_26-100` 0.681% ± 0.038；`bias_26-100` -0.054% ± 0.042；`lc_sigma_good` 0.851% ± 0.039；`lc_sigma_added` 0.919% ± 0.047；`lc_beyond_3` 0.672% ± 0.17；`outside` 0%
- 谱形：`sigma_64-73` 0.881% ± 0.053；`shape_line` 0.801% ± 0.045；`shape_tilt` 0.57% ± 0.025
- 误差真实：`chi2_dof` 0.971 ± 0.021；`lc_z_good` 1.01 ± 0.027；`lc_z_added` 1.01 ± 0.042；`lc_z_after` 1.02 ± 0.055；`inject_10.pull` 1.03 ± 0.039
- 在源上成立：`inject_10.bias` -0.0189 sigma ± 0.059；`inject_10.error` 1.51 mCrab ± 0.011
- 可用时间：`time_ratio` 2.13x ± 0.05；`occulted` 76.1% ± 2.5

## 空天区 2017-11 至 2020-06，联动定水平（297 次观测）

- 水平：`sigma_26-100` 0.464% ± 0.023；`bias_26-100` -0.0756% ± 0.031；`lc_sigma_good` 0.709% ± 0.038；`lc_sigma_added` 0.771% ± 0.047；`lc_beyond_3` 0.35% ± 0.1；`outside` 0%
- 谱形：`sigma_64-73` 0.878% ± 0.053；`shape_line` 0.72% ± 0.034；`shape_tilt` 0.565% ± 0.025
- 误差真实：`chi2_dof` 0.955 ± 0.022；`lc_z_good` 1.02 ± 0.03；`lc_z_added` 1 ± 0.046；`lc_z_after` 1.03 ± 0.054
- 可用时间：`time_ratio` 2.13x ± 0.05；`occulted` 76.1% ± 2.5

## 空天区 2020-10 至 2025-02，只用树（官方好时间）（396 次观测）

- 水平：`sigma_26-100` 1.2% ± 0.094；`bias_26-100` 0.124% ± 0.059；`lc_sigma_good` 1.35% ± 0.091；`lc_beyond_3` 2.65% ± 0.54
- 谱形：`sigma_64-73` 1.39% ± 0.17；`shape_line` 1.05% ± 0.12；`shape_tilt` 0.884% ± 0.054
- 误差真实：`chi2_dof` 1.11 ± 0.052；`lc_z_good` 1.11 ± 0.064

## 空天区 2020-10 至 2025-02，默认产品（403 次观测）

- 水平：`sigma_26-100` 0.92% ± 0.081；`bias_26-100` -0.0788% ± 0.044；`lc_sigma_good` 1.15% ± 0.1；`lc_sigma_added` 1.12% ± 0.065；`lc_beyond_3` 1.96% ± 0.47；`outside` 0.744% ± 0.43
- 谱形：`sigma_64-73` 1.13% ± 0.15；`shape_line` 0.974% ± 0.13；`shape_tilt` 0.738% ± 0.05
- 误差真实：`chi2_dof` 1.05 ± 0.042；`lc_z_good` 1.16 ± 0.074；`lc_z_added` 1.11 ± 0.048；`lc_z_after` 1.01 ± 0.04
- 可用时间：`time_ratio` 2x ± 0.041；`occulted` 72% ± 2.1

## 空天区 2020-10 至 2025-02，联动定水平（403 次观测）

- 水平：`sigma_26-100` 0.725% ± 0.1；`bias_26-100` -0.0691% ± 0.033；`lc_sigma_good` 0.936% ± 0.13；`lc_sigma_added` 0.942% ± 0.069；`lc_beyond_3` 1.18% ± 0.32；`outside` 0.744% ± 0.43
- 谱形：`sigma_64-73` 1.12% ± 0.17；`shape_line` 0.873% ± 0.1；`shape_tilt` 0.727% ± 0.049
- 误差真实：`chi2_dof` 1.02 ± 0.039；`lc_z_good` 1.2 ± 0.13；`lc_z_added` 1.17 ± 0.068；`lc_z_after` 1.03 ± 0.045
- 可用时间：`time_ratio` 2x ± 0.041；`occulted` 72% ± 2.1

## Crab 2017-11 至 2021-03（crab_tested），只用树（18 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 118 ± 17；`line_scatter` 1.38% ± 0.38
- 误差真实：`lc_chi2_bin` 0.746 ± 0.051
- 在源上成立：`chi2_dof` 1.48 ± 0.09；`index_scatter` 0.00404 ± 0.00083；`flux_scatter` 0.621% ± 0.095

## Crab 2017-11 至 2021-03（crab_tested），默认产品（18 次观测）

- 水平：`lc_beyond_3` 0.0807% ± 0.056
- 谱形：`pair_chi2` 126 ± 18；`line_scatter` 1.34% ± 0.48
- 误差真实：`lc_chi2_bin` 0.821 ± 0.029
- 在源上成立：`chi2_dof` 1.29 ± 0.068；`index_scatter` 0.00326 ± 0.001；`flux_scatter` 0.638% ± 0.092
- 可用时间：`time_ratio` 2.15x ± 0.053

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），只用树（9 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 148 ± 35；`line_scatter` 1.19% ± 0.22
- 误差真实：`lc_chi2_bin` 0.761 ± 0.08
- 在源上成立：`chi2_dof` 2.44 ± 0.4；`index_scatter` 0.00733 ± 0.0023；`flux_scatter` 1.03% ± 0.2

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），默认产品（9 次观测）

- 水平：`lc_beyond_3` 0.0411% ± 0.037
- 谱形：`pair_chi2` 160 ± 35；`line_scatter` 0.748% ± 0.17
- 误差真实：`lc_chi2_bin` 0.895 ± 0.071
- 在源上成立：`chi2_dof` 2.13 ± 0.48；`index_scatter` 0.00516 ± 0.0016；`flux_scatter` 1.04% ± 0.21
- 可用时间：`time_ratio` 2.13x ± 0.061
