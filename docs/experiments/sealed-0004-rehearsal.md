# 封存集第 4 次运行的演练（开发数据；导师第二十五次复核第 4 节）

没有任何一步读封存数据。演练时的提交：`207fece`（封存那一步之前 `git diff 207fece HEAD -- src scripts/m2 scripts/cross_year scripts/harness` 必须为空）。

清单的规则（事先写下）：划分里 `released_forward` 且开始于 2025-06-01 或之后的观测，26 次（`0057-rehearsal-ids.txt`）。

## (a) 输入流程：通过

命令与封存运行相同，只换路径：

```
PEAKS=E:/NeuBacH/peaks_2025_08/csi_peaks.parquet STATES=D:/NeuBacH/m2_forward/states_launch_2025.npz \
  sh scripts/m2/recipes/new_observations.sh D:/NeuBacH/reduced_fwd25 docs/experiments/0057-rehearsal-ids.txt trees:D:/NeuBacH/y17_25r E:/NeuBacH/dry57/work E:/NeuBacH/m2_allm1/fits/all/model.pt
python -I scripts/m2/predict.py E:/NeuBacH/dry57/work/trees.parquet E:/NeuBacH/dry57/work/cache E:/NeuBacH/dry57/work/r1/predictions.parquet --model E:/NeuBacH/m2_allr1/fits/all/model.pt
```

（`logs/choices.txt` 的 rows 选项为空，所以 R 的命令没有 `--rows`。）

| 比对 | 结果 | 容差（第 3 次运行事先定的） |
|---|---|---|
| 增益表，对 `E:/NeuBacH/fwd25/work/root/csi_gain.parquet`（同样 26 次曝光、468 行） | 增益和趋势的最大相对差 0 | 相同 |
| V 的预言，对 `E:/NeuBacH/fwd25/work/predictions.parquet` 的同样的秒（450432 s） | 每次观测 26–100、64–73 keV、逐道、逐秒的差都是 0；列名、类型、其他列相同 | 0.10% / 0.20% / 1% |
| R 的预言，对 `E:/NeuBacH/m2_allr1/new/predictions.parquet` | 同上，差都是 0 | 同上 |

趋势用了“清单之外的 764 次曝光”（790 − 26）；封存运行上应当是 790。

## (b) 评分卡阶段：通过

两张评分卡用封存运行的形式（套件 `sealed_dry_forward_2`，没有 sealed 标记；开始时间的下限用 2025-06-01 代替 2025-09-01，这是唯一的非路径差别），然后 `gate judge`、`sealed_read.py pair --prefix sealed_dry_`、`sealed_read.py batch`：

- 闸门给出判定（reject：没有卡；1 个受保护的量变差），不是“cannot judge”；
- 两臂是同样的 26 次观测，各 111 个量；
- `batch` 打出它的数：26 次观测、6 批，重建的各行与存下的量最大相差 0.0。

这 26 次观测在 R 的拟合之内，所以这里的 G 不是前向的数，不作任何引用。

## (c) 计数：通过

`sealed_counts.py <work> --also <R 的预言>` 的 `floor`：

| 目录 | 有可用时间的观测 | 99% 可用秒有预言的 | 其中的批 | R 的文件 |
|---|---|---|---|---|
| `E:/NeuBacH/dry57/work` | 26 | 26 | 6 | 相同（26、26、6） |
| `E:/NeuBacH/fwd25/work` | 61 | 61 | 14 | 相同（61、61、14） |

## (d) 冻结

见开头的提交。结果文档里引用这条 diff 为空。

一次修复都没有用到。
