# 现状（由基线评分卡生成，不要手改）

- 基线：0050: the unified model (E:/NeuBacH/m2_allm1, fits all, four seeds), baseline since 2026-12-10 by the user's decision after sealed run 3 (scored as 0052)
- 运行目录：`D:/NeuBacH/runs/0056-xspec-form-reread`，生成于 2026-12-11T05:16:56
- 代码 `c2e8e97ff2f9d8870f2aa274`，模型 `8ae78090e2f76e36a9573764`，提交 `4e0b9c1`（另有 0 个未提交的文件）
- 单元测试：197 passed, 72 warnings in 112.28s (0:01:52)
- 一页图：`D:/NeuBacH/runs/0056-xspec-form-reread/scorecard.png`

± 后面是对观测自举的 1σ。指标的含义见 `docs/harness.md` 第 2 节。

## 绝对标准：23 / 33 项达标

- 达标　`tests.failed` = 0（要求 0 – 0）
- 达标　`blank.product.sigma_26-100` = 0.637% ± 0.028（要求 ≤ 0.7）
- **未达标**　`blank.product.obs_p90_26-100` = 0.916% ± 0.046（要求 ≤ 0.7）
- **未达标**　`blank.product.obs_beyond1_26-100` = 7.11% ± 1.7（要求 ≤ 5）
- **未达标**　`blank.product.obs_worst_26-100` = 1.54% ± 0.11（要求 ≤ 1.5）
- **未达标**　`blank_new.product.obs_p90_26-100` = 0.997% ± 0.073（要求 ≤ 0.7）
- **未达标**　`blank_new.product.obs_beyond1_26-100` = 10.2% ± 2（要求 ≤ 5）
- **未达标**　`blank_new.product.obs_worst_26-100` = 2.31% ± 0.31（要求 ≤ 1.5）
- 达标　`blank.product.sigma_64-73` = 0.507% ± 0.024（要求 ≤ 1）
- 达标　`blank.product.bias_26-100` = -0.103% ± 0.042（要求 -0.2 – 0.2）
- 达标　`blank.product.obs_pull_26-100` = 0.962 ± 0.037（要求 0.85 – 1.15）
- 达标　`blank.product.obs_pull_flagged_26-100` = 0.907 ± 0.11（要求 0.85 – 1.15）
- 达标　`blank_new.product.obs_pull_26-100` = 0.883 ± 0.044（要求 0.85 – 1.15）
- 达标　`blank_new.product.obs_pull_flagged_26-100` = 0.911 ± 0.09（要求 0.85 – 1.15）
- 达标　`blank.product.inject_fit.flux_pull` = 1.05 ± 0.069（要求 0.85 – 1.15）
- **未达标**　`blank.product.inject_fit.shape_pull` = 1.19 ± 0.094（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_fit.flux_pull` = 1.11 ± 0.084（要求 0.85 – 1.15）
- **未达标**　`blank_new.product.inject_fit.shape_pull` = 1.15 ± 0.072（要求 0.85 – 1.15）
- 达标　`blank.product.inject_xspec.flux_pull` = 1.05 ± 0.069（要求 0.85 – 1.15）
- **未达标**　`blank.product.inject_xspec.shape_pull` = 1.2 ± 0.095（要求 0.85 – 1.15）
- 达标　`blank.product.inject_xspec.pull_off` = 0.00158 ± 0.00031（要求 0 – 0.05）
- 达标　`blank.product.inject_xspec.error_off` = 0.00103 ± 9.4e-05（要求 0 – 0.05）
- 达标　`blank_new.product.inject_xspec.flux_pull` = 1.11 ± 0.084（要求 0.85 – 1.15）
- **未达标**　`blank_new.product.inject_xspec.shape_pull` = 1.15 ± 0.071（要求 0.85 – 1.15）
- 达标　`blank_new.product.inject_xspec.pull_off` = 0.000979 ± 0.00033（要求 0 – 0.05）
- 达标　`blank_new.product.inject_xspec.error_off` = 0.00102 ± 8e-05（要求 0 – 0.05）
- 达标　`blank.product.chi2_dof` = 0.981 ± 0.016（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_good` = 1 ± 0.024（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_added` = 1.02 ± 0.04（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_after` = 0.982 ± 0.034（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.pull` = 1.07 ± 0.05（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.bias` = 0.0173 sigma ± 0.065（要求 -0.2 – 0.2）
- 达标　`blank.product.time_ratio` = 2.14x ± 0.055（要求 ≥ 2）

## 空天区 2017-11 至 2020-06，只用树（官方好时间）（283 次观测）

- 水平：`sigma_26-100` 0.872% ± 0.029；`bias_26-100` -0.158% ± 0.064；`lc_sigma_good` 1.06% ± 0.033；`lc_beyond_3` 1.02% ± 0.28
- 谱形：`sigma_64-73` 0.639% ± 0.032；`shape_line` 0.698% ± 0.032；`shape_tilt` 0.593% ± 0.03
- 误差真实：`chi2_dof` 0.978 ± 0.018；`lc_z_good` 1.01 ± 0.028

## 空天区 2017-11 至 2020-06，默认产品（可用时间＋遮挡监测＋联动）（291 次观测）

- 水平：`sigma_26-100` 0.637% ± 0.028；`bias_26-100` -0.103% ± 0.042；`lc_sigma_good` 0.809% ± 0.031；`lc_sigma_added` 0.967% ± 0.056；`lc_beyond_3` 0.577% ± 0.15；`outside` 0.344% ± 0.32
- 谱形：`sigma_64-73` 0.507% ± 0.024；`shape_line` 0.559% ± 0.024；`shape_tilt` 0.409% ± 0.019
- 误差真实：`chi2_dof` 0.981 ± 0.016；`lc_z_good` 1 ± 0.024；`lc_z_added` 1.02 ± 0.04；`lc_z_after` 0.982 ± 0.034；`inject_10.pull` 1.07 ± 0.05
- 在源上成立：`inject_10.bias` 0.0173 sigma ± 0.065；`inject_10.error` 1.32 mCrab ± 0.01
- 可用时间：`time_ratio` 2.14x ± 0.055；`occulted` 75.9% ± 2.4

## 空天区 2017-11 至 2020-06，联动定水平（291 次观测）

- 水平：`sigma_26-100` 0.394% ± 0.024；`bias_26-100` -0.0555% ± 0.023；`lc_sigma_good` 0.59% ± 0.017；`lc_sigma_added` 0.835% ± 0.058；`lc_beyond_3` 0.375% ± 0.12；`outside` 0.344% ± 0.32
- 谱形：`sigma_64-73` 0.452% ± 0.022；`shape_line` 0.457% ± 0.023；`shape_tilt` 0.409% ± 0.019
- 误差真实：`chi2_dof` 0.971 ± 0.019；`lc_z_good` 1.01 ± 0.016；`lc_z_added` 1.05 ± 0.052；`lc_z_after` 0.998 ± 0.034
- 可用时间：`time_ratio` 2.14x ± 0.055；`occulted` 75.9% ± 2.4

## 空天区 2020-10 至 2025-02，只用树（官方好时间）（396 次观测）

- 水平：`sigma_26-100` 0.871% ± 0.061；`bias_26-100` 0.151% ± 0.047；`lc_sigma_good` 0.986% ± 0.041；`lc_beyond_3` 1.08% ± 0.24
- 谱形：`sigma_64-73` 0.757% ± 0.032；`shape_line` 0.879% ± 0.042；`shape_tilt` 0.712% ± 0.031
- 误差真实：`chi2_dof` 0.975 ± 0.016；`lc_z_good` 0.981 ± 0.03

## 空天区 2020-10 至 2025-02，默认产品（403 次观测）

- 水平：`sigma_26-100` 0.672% ± 0.033；`bias_26-100` -0.0155% ± 0.039；`lc_sigma_good` 0.825% ± 0.032；`lc_sigma_added` 1.11% ± 0.065；`lc_beyond_3` 1.08% ± 0.23；`outside` 0.248% ± 0.24
- 谱形：`sigma_64-73` 0.567% ± 0.024；`shape_line` 0.625% ± 0.026；`shape_tilt` 0.546% ± 0.022
- 误差真实：`chi2_dof` 0.972 ± 0.018；`lc_z_good` 1.02 ± 0.023；`lc_z_added` 0.993 ± 0.043；`lc_z_after` 0.834 ± 0.039
- 可用时间：`time_ratio` 2.01x ± 0.041；`occulted` 72% ± 2.1

## 空天区 2020-10 至 2025-02，联动定水平（403 次观测）

- 水平：`sigma_26-100` 0.473% ± 0.035；`bias_26-100` -0.0589% ± 0.026；`lc_sigma_good` 0.659% ± 0.023；`lc_sigma_added` 0.996% ± 0.072；`lc_beyond_3` 0.821% ± 0.23；`outside` 0.248% ± 0.24
- 谱形：`sigma_64-73` 0.489% ± 0.024；`shape_line` 0.593% ± 0.026；`shape_tilt` 0.546% ± 0.022
- 误差真实：`chi2_dof` 0.928 ± 0.025；`lc_z_good` 1.03 ± 0.021；`lc_z_added` 1.02 ± 0.061；`lc_z_after` 0.797 ± 0.047
- 可用时间：`time_ratio` 2.01x ± 0.041；`occulted` 72% ± 2.1

## Crab 2017-11 至 2021-03（crab_tested），只用树（18 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 65 ± 9.3；`line_scatter` 0.622% ± 0.11
- 误差真实：`lc_chi2_bin` 0.736 ± 0.04
- 在源上成立：`chi2_dof` 1.31 ± 0.059；`index_scatter` 0.00394 ± 0.001；`flux_scatter` 0.655% ± 0.099

## Crab 2017-11 至 2021-03（crab_tested），默认产品（18 次观测）

- 水平：`lc_beyond_3` 0.0537% ± 0.052
- 谱形：`pair_chi2` 73.9 ± 9.5；`line_scatter` 0.492% ± 0.15
- 误差真实：`lc_chi2_bin` 0.846 ± 0.04
- 在源上成立：`chi2_dof` 1.21 ± 0.066；`index_scatter` 0.00363 ± 0.0009；`flux_scatter` 0.697% ± 0.11
- 可用时间：`time_ratio` 2.15x ± 0.051

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），只用树（9 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 99.2 ± 14；`line_scatter` 0.991% ± 0.17
- 误差真实：`lc_chi2_bin` 0.801 ± 0.1
- 在源上成立：`chi2_dof` 2.32 ± 0.45；`index_scatter` 0.00667 ± 0.0015；`flux_scatter` 1.01% ± 0.19

## Crab 2020-08 至 2025-02（crab_after，原冻结检验的 9 次），默认产品（9 次观测）

- 水平：`lc_beyond_3` 0.123% ± 0.078
- 谱形：`pair_chi2` 102 ± 13；`line_scatter` 0.328% ± 0.1
- 误差真实：`lc_chi2_bin` 0.953 ± 0.11
- 在源上成立：`chi2_dof` 2.18 ± 0.54；`index_scatter` 0.00586 ± 0.0014；`flux_scatter` 1.03% ± 0.21
- 可用时间：`time_ratio` 2.13x ± 0.061
