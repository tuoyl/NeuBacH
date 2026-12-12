# 现状（由基线评分卡生成，不要手改）

- 基线：v1.1: the unified model refitted with blank sky to 2025-08 (E:/NeuBacH/m2_allr1_p08, fits all, four seeds), baseline since 2026-12-12 by the user's decision after sealed run 4 (card 0057: rule A met, gate reject, trade-off accepted by the user); v1.0 was E:/NeuBacH/m2_allm1
- 运行目录：`D:/NeuBacH/runs/v1.1-baseline`，生成于 2026-12-12T22:43:14
- 代码 `9b2c0a48643abda67f78305a`，模型 `2593002c53bf94695625217b`，提交 `5f6f717`（另有 6 个未提交的文件）
- 单元测试：197 passed, 72 warnings in 155.16s (0:02:35)
- 一页图：`D:/NeuBacH/runs/v1.1-baseline/scorecard.png`

± 后面是对观测自举的 1σ。指标的含义见 `docs/harness.md` 第 2 节。

## 绝对标准：25 / 33 项达标

- 达标　`tests.failed` = 0（要求 0 – 0）
- 达标　`blank.product.sigma_26-100` = 0.627% ± 0.028（要求 ≤ 0.7）
- **未达标**　`blank.product.obs_p90_26-100` = 0.93% ± 0.045（要求 ≤ 0.7）
- **未达标**　`blank.product.obs_beyond1_26-100` = 6.6% ± 1.6（要求 ≤ 5）
- 达标　`blank.product.obs_worst_26-100` = 1.48% ± 0.068（要求 ≤ 1.5）
- **未达标**　`blank_new.product.obs_p90_26-100` = 1.01% ± 0.11（要求 ≤ 0.7）
- **未达标**　`blank_new.product.obs_beyond1_26-100` = 10.2% ± 1.9（要求 ≤ 5）
- **未达标**　`blank_new.product.obs_worst_26-100` = 2.76% ± 0.56（要求 ≤ 1.5）
- 达标　`blank.product.sigma_64-73` = 0.513% ± 0.025（要求 ≤ 1）
- 达标　`blank.product.bias_26-100` = -0.0939% ± 0.04（要求 -0.2 – 0.2）
- 达标　`blank.product.obs_pull_26-100` = 0.967 ± 0.039（要求 0.85 – 1.15）
- **未达标**　`blank.product.obs_pull_flagged_26-100` = 0.82 ± 0.064（要求 0.85 – 1.15）
- 达标　`blank_new.product.obs_pull_26-100` = 0.899 ± 0.052（要求 0.85 – 1.15）
- 达标　`blank_new.product.obs_pull_flagged_26-100` = 0.875 ± 0.068（要求 0.85 – 1.15）
- 达标　`blank.product.inject_fit.flux_pull` = 1.05 ± 0.07（要求 0.85 – 1.15）
- **未达标**　`blank.product.inject_fit.shape_pull` = 1.16 ± 0.073（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_fit.flux_pull` = 1.07 ± 0.084（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_fit.shape_pull` = 1.09 ± 0.09（要求 0.85 – 1.15）
- 达标　`blank.product.inject_xspec.flux_pull` = 1.05 ± 0.07（要求 0.85 – 1.15）
- **未达标**　`blank.product.inject_xspec.shape_pull` = 1.16 ± 0.073（要求 0.85 – 1.15）
- 达标　`blank.product.inject_xspec.pull_off` = 0.00142 ± 0.00033（要求 0 – 0.05）
- 达标　`blank.product.inject_xspec.error_off` = 0.000959 ± 8.2e-05（要求 0 – 0.05）
- 达标　`blank_new.product.inject_xspec.flux_pull` = 1.07 ± 0.084（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_xspec.shape_pull` = 1.09 ± 0.09（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_xspec.pull_off` = 0.00144 ± 0.00046（要求 0 – 0.05）
- 达标　`blank_new.product.inject_xspec.error_off` = 0.000927 ± 0.00011（要求 0 – 0.05）
- 达标　`blank.product.chi2_dof` = 0.976 ± 0.016（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_good` = 1 ± 0.024（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_added` = 0.995 ± 0.023（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_after` = 0.977 ± 0.038（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.pull` = 1.05 ± 0.047（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.bias` = 0.0247 sigma ± 0.064（要求 -0.2 – 0.2）
- 达标　`blank.product.time_ratio` = 2.14x ± 0.055（要求 ≥ 2）

## 空天区 2017-11 至 2020-06，只用树（官方好时间）（283 次观测）

- 水平：`sigma_26-100` 0.891% ± 0.03；`bias_26-100` -0.134% ± 0.062；`lc_sigma_good` 1.07% ± 0.031；`lc_beyond_3` 0.884% ± 0.21
- 谱形：`sigma_64-73` 0.667% ± 0.032；`shape_line` 0.636% ± 0.032；`shape_tilt` 0.644% ± 0.034
- 误差真实：`chi2_dof` 0.977 ± 0.019；`lc_z_good` 1 ± 0.025

## 空天区 2017-11 至 2020-06，默认产品（可用时间＋遮挡监测＋联动）（291 次观测）

- 水平：`sigma_26-100` 0.627% ± 0.028；`bias_26-100` -0.0939% ± 0.04；`lc_sigma_good` 0.815% ± 0.031；`lc_sigma_added` 0.945% ± 0.031；`lc_beyond_3` 0.534% ± 0.11；`outside` 0%
- 谱形：`sigma_64-73` 0.513% ± 0.025；`shape_line` 0.531% ± 0.025；`shape_tilt` 0.422% ± 0.021
- 误差真实：`chi2_dof` 0.976 ± 0.016；`lc_z_good` 1 ± 0.024；`lc_z_added` 0.995 ± 0.023；`lc_z_after` 0.977 ± 0.038；`inject_10.pull` 1.05 ± 0.047
- 在源上成立：`inject_10.bias` 0.0247 sigma ± 0.064；`inject_10.error` 1.38 mCrab ± 0.011
- 可用时间：`time_ratio` 2.14x ± 0.055；`occulted` 75.9% ± 2.4

## 空天区 2017-11 至 2020-06，联动定水平（291 次观测）

- 水平：`sigma_26-100` 0.398% ± 0.015；`bias_26-100` -0.0598% ± 0.022；`lc_sigma_good` 0.622% ± 0.015；`lc_sigma_added` 0.817% ± 0.028；`lc_beyond_3` 0.325% ± 0.062；`outside` 0%
- 谱形：`sigma_64-73` 0.449% ± 0.021；`shape_line` 0.449% ± 0.022；`shape_tilt` 0.423% ± 0.021
- 误差真实：`chi2_dof` 0.964 ± 0.018；`lc_z_good` 0.996 ± 0.013；`lc_z_added` 0.997 ± 0.025；`lc_z_after` 0.984 ± 0.036
- 可用时间：`time_ratio` 2.14x ± 0.055；`occulted` 75.9% ± 2.4

## 空天区 2020-10 至 2025-02，只用树（官方好时间）（396 次观测）

- 水平：`sigma_26-100` 0.864% ± 0.047；`bias_26-100` 0.173% ± 0.046；`lc_sigma_good` 1.02% ± 0.035；`lc_beyond_3` 1.22% ± 0.25
- 谱形：`sigma_64-73` 0.727% ± 0.031；`shape_line` 0.865% ± 0.041；`shape_tilt` 0.647% ± 0.027
- 误差真实：`chi2_dof` 0.977 ± 0.015；`lc_z_good` 0.988 ± 0.025

## 空天区 2020-10 至 2025-02，默认产品（403 次观测）

- 水平：`sigma_26-100` 0.667% ± 0.031；`bias_26-100` -0.00925% ± 0.039；`lc_sigma_good` 0.856% ± 0.031；`lc_sigma_added` 1.1% ± 0.037；`lc_beyond_3` 1.17% ± 0.17；`outside` 0.248% ± 0.24
- 谱形：`sigma_64-73` 0.543% ± 0.024；`shape_line` 0.633% ± 0.027；`shape_tilt` 0.496% ± 0.019
- 误差真实：`chi2_dof` 0.968 ± 0.017；`lc_z_good` 1.01 ± 0.023；`lc_z_added` 0.978 ± 0.026；`lc_z_after` 0.851 ± 0.037
- 可用时间：`time_ratio` 2.01x ± 0.041；`occulted` 72% ± 2.1

## 空天区 2020-10 至 2025-02，联动定水平（403 次观测）

- 水平：`sigma_26-100` 0.463% ± 0.026；`bias_26-100` -0.0702% ± 0.025；`lc_sigma_good` 0.68% ± 0.017；`lc_sigma_added` 0.987% ± 0.04；`lc_beyond_3` 0.843% ± 0.15；`outside` 0.248% ± 0.24
- 谱形：`sigma_64-73` 0.475% ± 0.025；`shape_line` 0.587% ± 0.026；`shape_tilt` 0.496% ± 0.019
- 误差真实：`chi2_dof` 0.93 ± 0.02；`lc_z_good` 1.02 ± 0.016；`lc_z_added` 0.994 ± 0.034；`lc_z_after` 0.826 ± 0.045
- 可用时间：`time_ratio` 2.01x ± 0.041；`occulted` 72% ± 2.1

## Crab 2017-11 至 2021-03（crab_tested），只用树（18 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 67.5 ± 9.4；`line_scatter` 0.614% ± 0.1
- 误差真实：`lc_chi2_bin` 0.715 ± 0.037
- 在源上成立：`chi2_dof` 1.29 ± 0.051；`index_scatter` 0.00348 ± 0.0012；`flux_scatter` 0.665% ± 0.1

## Crab 2017-11 至 2021-03（crab_tested），默认产品（18 次观测）

- 水平：`lc_beyond_3` 0.188% ± 0.064
- 谱形：`pair_chi2` 74.1 ± 11；`line_scatter` 0.441% ± 0.13
- 误差真实：`lc_chi2_bin` 0.875 ± 0.042
- 在源上成立：`chi2_dof` 1.22 ± 0.067；`index_scatter` 0.00327 ± 0.0011；`flux_scatter` 0.701% ± 0.11
- 可用时间：`time_ratio` 2.15x ± 0.051

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），只用树（9 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 95.8 ± 12；`line_scatter` 0.984% ± 0.18
- 误差真实：`lc_chi2_bin` 0.774 ± 0.087
- 在源上成立：`chi2_dof` 2.4 ± 0.5；`index_scatter` 0.00638 ± 0.0013；`flux_scatter` 0.996% ± 0.19

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），默认产品（9 次观测）

- 水平：`lc_beyond_3` 0.206% ± 0.081
- 谱形：`pair_chi2` 101 ± 11；`line_scatter` 0.386% ± 0.12
- 误差真实：`lc_chi2_bin` 0.978 ± 0.13
- 在源上成立：`chi2_dof` 2.18 ± 0.55；`index_scatter` 0.00607 ± 0.0014；`flux_scatter` 1.02% ± 0.21
- 可用时间：`time_ratio` 2.13x ± 0.061
