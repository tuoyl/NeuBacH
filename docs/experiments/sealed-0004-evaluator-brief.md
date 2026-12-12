# 封存集第 4 次运行：给评估代理的说明（运行之前写下；用户同意之前不执行）

卡：`docs/experiments/0057-half-yearly-update.json`。计划：`sealed-0004-plan.md`（第二版一节）。

开始之前核对：`docs/decisions.md` 的最后一条记有用户当次的同意（输入流程和两次 `--sealed`）；`out/harness/sealed-0004/counts.json` 存在，且其中 99% 可用秒有预言的观测不少于 20 次、不少于 6 批；`git diff 207fece HEAD -- src scripts/m2 scripts/cross_year scripts/harness` 为空。任何一条不成立：不运行，报告哪一条。

读的规矩：不列、不打开 `D:/NeuBacH/sealed` 下的任何东西（两个配置里的路径只交给评分卡）；不打开封存的 `scorecard.json`；不运行 `page.py`；评分卡的日志只读最后一行；不画图。

步骤（每一步的退出码和最后一行都记下；一步失败就停，不重跑）：

1. `D:/NeuBacH/runs/sealed-0004-v10` 和 `sealed-0004-r1` 不存在。
2. `python -I -m neubach.eval.scorecard docs/experiments/sealed-0004-v10.config.json D:/NeuBacH/runs/sealed-0004-v10 --sealed`
3. `python -I -m neubach.eval.scorecard docs/experiments/sealed-0004-r1.config.json D:/NeuBacH/runs/sealed-0004-r1 --sealed`
4. `python -I -m neubach.eval.gate judge D:/NeuBacH/runs/sealed-0004-r1 D:/NeuBacH/runs/sealed-0004-v10 --card docs/experiments/0057-half-yearly-update.json --ledger docs/experiments/LEDGER.md`；判定立刻抄到 `out/harness/sealed-0004/verdict.json`。“cannot judge”：只抄错误那一行，停。
5. `python -I scripts/harness/sealed_read.py card D:/NeuBacH/runs/sealed-0004-v10 D:/NeuBacH/runs/sealed-0004-r1 > out/harness/sealed-0004/card.txt`
6. `python -I scripts/harness/sealed_read.py pair D:/NeuBacH/runs/sealed-0004-r1/verdict.json --out out/harness/sealed-0004/pair.json > out/harness/sealed-0004/pair.txt`
7. `python -I scripts/harness/sealed_read.py batch D:/NeuBacH/runs/sealed-0004-r1 D:/NeuBacH/runs/sealed-0004-v10 sealed_forward_2 --out out/harness/sealed-0004/batch.json`（不带 `--rows`）

报告：各步的退出码；闸门的判定和理由；`pair.txt` 和 `batch.json` 的全文；`harness/sealed_log.jsonl` 新增的两行。不解释结果，不评第三个配置。
