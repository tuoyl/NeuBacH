# 现状（由基线评分卡生成，不要手改）

- 基线：0002: light-curve BKG_SYS on the seconds the products keep
- 运行目录：`D:/NeuBacH/runs/0002-lightcurve-error-cut`，生成于 2026-11-27T17:22:08
- 代码 `86611444e54f8962d26d1d2e`，模型 `1432d3a1b179043d8d9934cc`，提交 `4b87a0c`（另有 37 个未提交的文件）
- 单元测试：117 passed in 90.35s (0:01:30)
- 一页图：`D:/NeuBacH/runs/0002-lightcurve-error-cut/scorecard.png`

± 后面是对观测自举的 1σ。指标的含义见 `docs/harness.md` 第 2 节。

## 绝对标准：12 / 16 项达标

- 达标　`tests.failed` = 0（要求 0 – 0）
- **未达标**　`blank.product.sigma_26-100` = 0.715% ± 0.037（要求 ≤ 0.7）
- 达标　`blank.product.sigma_64-73` = 0.927% ± 0.05（要求 ≤ 1）
- 达标　`blank.product.bias_26-100` = -0.0681% ± 0.045（要求 -0.2 – 0.2）
- 达标　`blank.product.chi2_dof` = 0.953 ± 0.021（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_good` = 1.01 ± 0.025（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_added` = 0.997 ± 0.081（要求 0.85 – 1.15）
- 达标　`blank.product.lc_z_after` = 1.02 ± 0.051（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.pull` = 1.03 ± 0.041（要求 0.85 – 1.15）
- 达标　`blank.product.inject_10.bias` = -0.0492 sigma ± 0.058（要求 -0.2 – 0.2）
- 达标　`blank.product.time_ratio` = 2.13x ± 0.05（要求 ≥ 2）
- 达标　`crab_tested.product.chi2_dof` = 1.11 ± 0.079（要求 ≤ 1.2）
- 达标　`crab_tested.product.index_scatter` = 0.00328 ± 0.0011（要求 ≤ 0.004）
- **未达标**　`crab_tested.product.lc_chi2_bin` = 0.799 ± 0.03（要求 0.85 – 1.15）
- **未达标**　`crab_after.product.chi2_dof` = 3.18 ± 0.85（要求 ≤ 1.5）
- **未达标**　`crab_after.product.index_scatter` = 0.00715 ± 0.002（要求 ≤ 0.004）

## 空天区，只用树（官方好时间）（289 次观测）

- 水平：`sigma_26-100` 1.04% ± 0.041；`bias_26-100` 0.0701% ± 0.062；`lc_sigma_good` 1.15% ± 0.036；`lc_beyond_3` 1.66% ± 0.24
- 谱形：`sigma_64-73` 1.41% ± 0.13；`shape_line` 1.3% ± 0.1；`shape_tilt` 0.829% ± 0.039
- 误差真实：`chi2_dof` 0.969 ± 0.022；`lc_z_good` 0.994 ± 0.025

## 空天区，默认产品（可用时间＋遮挡监测＋联动）（297 次观测）

- 水平：`sigma_26-100` 0.715% ± 0.037；`bias_26-100` -0.0681% ± 0.045；`lc_sigma_good` 0.887% ± 0.035；`lc_sigma_added` 1.04% ± 0.091；`lc_beyond_3` 0.889% ± 0.18；`outside` 0%
- 谱形：`sigma_64-73` 0.927% ± 0.05；`shape_line` 0.895% ± 0.053；`shape_tilt` 0.614% ± 0.027
- 误差真实：`chi2_dof` 0.953 ± 0.021；`lc_z_good` 1.01 ± 0.025；`lc_z_added` 0.997 ± 0.081；`lc_z_after` 1.02 ± 0.051；`inject_10.pull` 1.03 ± 0.041
- 在源上成立：`inject_10.bias` -0.0492 sigma ± 0.058；`inject_10.error` 1.52 mCrab ± 0.0098
- 可用时间：`time_ratio` 2.13x ± 0.05；`occulted` 76.1% ± 2.5

## 空天区，联动定水平（297 次观测）

- 水平：`sigma_26-100` 0.462% ± 0.021；`bias_26-100` -0.061% ± 0.03；`lc_sigma_good` 0.716% ± 0.03；`lc_sigma_added` 0.87% ± 0.1；`lc_beyond_3` 0.413% ± 0.11；`outside` 0%
- 谱形：`sigma_64-73` 0.919% ± 0.051；`shape_line` 0.801% ± 0.039；`shape_tilt` 0.615% ± 0.027
- 误差真实：`chi2_dof` 0.944 ± 0.02；`lc_z_good` 1.01 ± 0.026；`lc_z_added` 0.982 ± 0.09；`lc_z_after` 1.02 ± 0.052
- 可用时间：`time_ratio` 2.13x ± 0.05；`occulted` 76.1% ± 2.5

## Crab，适用期内，只用树（18 次观测）

- 水平：`lc_beyond_3` 0%
- 谱形：`pair_chi2` 143 ± 16；`line_scatter` 1.73% ± 0.47
- 误差真实：`lc_chi2_bin` 0.767 ± 0.05
- 在源上成立：`chi2_dof` 1.48 ± 0.11；`index_scatter` 0.00401 ± 0.001；`flux_scatter` 0.638% ± 0.098

## Crab，适用期内，默认产品（18 次观测）

- 水平：`lc_beyond_3` 0.0269% ± 0.026
- 谱形：`pair_chi2` 136 ± 20；`line_scatter` 1.47% ± 0.52
- 误差真实：`lc_chi2_bin` 0.799 ± 0.03
- 在源上成立：`chi2_dof` 1.11 ± 0.079；`index_scatter` 0.00328 ± 0.0011；`flux_scatter` 0.627% ± 0.089
- 可用时间：`time_ratio` 2.15x ± 0.053

## Crab，训练期之后（冻结检验），只用树（9 次观测）

- 水平：`lc_beyond_3` 0.382% ± 0.34
- 谱形：`pair_chi2` 2.42e+03 ± 1.4e+03；`line_scatter` 5.48% ± 2.3
- 误差真实：`lc_chi2_bin` 1.23 ± 0.42
- 在源上成立：`chi2_dof` 17.5 ± 8.5；`index_scatter` 0.0218 ± 0.0043；`flux_scatter` 1.04% ± 0.21

## Crab，训练期之后（冻结检验），默认产品（9 次观测）

- 水平：`lc_beyond_3` 0.494% ± 0.41
- 谱形：`pair_chi2` 320 ± 1e+02；`line_scatter` 0.52% ± 0.1
- 误差真实：`lc_chi2_bin` 1.72 ± 0.74
- 在源上成立：`chi2_dof` 3.18 ± 0.85；`index_scatter` 0.00715 ± 0.002；`flux_scatter` 1.14% ± 0.23
- 可用时间：`time_ratio` 2.13x ± 0.061
